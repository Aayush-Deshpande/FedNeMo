"""CPU-runnable unit tests for FedNeMo core modules (no 8.4 GB checkpoint required)."""
from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

V1_DIR = Path(__file__).resolve().parents[1]
if str(V1_DIR) not in sys.path:
    sys.path.insert(0, str(V1_DIR))

from fednemo import config as cfg
from fednemo.data.partition import iid_partition, stratified_holdout
from fednemo.data.record import ClinicalRecord
from fednemo.data.symptom_loader import load_symptom_records
from fednemo.eval.comm_accounting import account_from_adapter
from fednemo.eval.gia import run_gia
from fednemo.eval.metrics import compute_metrics
from fednemo.federated.aggregator import aggregate
from fednemo.federated.dp import clip_and_add_laplace
from fednemo.federated.fedrand import LORA_A_SUFFIX, LORA_B_SUFFIX, split_and_protect
from fednemo.federated.privacy_accounting import PrivacyAccountant, epsilon_total
from fednemo.federated.quantization import dequantize, quantize
from fednemo.federated.trust_agent import _heuristic_score, _parse_score, build_summary
from fednemo.inference import infer as infer_mod
from fednemo.model.serialization import build_prompt, parse_model_output, set_label_space


class ConfigAndDataTests(unittest.TestCase):
    def test_defaults_match_audited_gpu_run(self):
        self.assertEqual(cfg.CONFIG.num_rounds, 4)
        self.assertEqual(cfg.CONFIG.quant_bits, 8)
        self.assertEqual(cfg.CONFIG.max_seq_len, 160)
        self.assertEqual(cfg.CONFIG.lm_head_device, "cuda")

    def test_resolve_adapter_path_supports_zip_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapters = Path(tmp) / "adapters"
            artifacts = Path(tmp) / "artifacts"
            adapters.mkdir()
            artifacts.mkdir()
            pt_payload = {"layer.lora_A.default.weight": torch.ones(2, 4)}
            raw_pt = Path(tmp) / "global_adapter_zipped.pt"
            torch.save(pt_payload, raw_pt)
            with zipfile.ZipFile(adapters / "global_adapter_zipped.zip", "w") as zf:
                zf.write(raw_pt, "global_adapter_zipped.pt")

            with patch.object(cfg, "ADAPTERS_DIR", adapters), patch.object(cfg, "ARTIFACTS_DIR", artifacts):
                resolved = cfg.resolve_adapter_path("zipped")
                self.assertTrue(resolved.exists())
                loaded = torch.load(resolved, map_location="cpu", weights_only=True)
                self.assertTrue(torch.equal(loaded["layer.lora_A.default.weight"], pt_payload["layer.lora_A.default.weight"]))

    def test_symptom_holdout_and_iid_partition_are_disjoint(self):
        records = load_symptom_records()
        self.assertEqual(len(records), 1200)
        labels = [r.label for r in records]
        self.assertEqual(len(set(labels)), 24)

        train_idx, holdout_idx = stratified_holdout(records, labels, holdout_frac=0.15, seed=42)
        self.assertEqual(len(holdout_idx), 192)
        self.assertEqual(len(train_idx), 1008)
        self.assertFalse(set(train_idx) & set(holdout_idx))

        train_labels = [records[i].label for i in train_idx]
        parts = iid_partition(train_labels, num_clients=5, seed=42, stratified=True)
        covered = [idx for shard in parts for idx in shard]
        self.assertEqual(len(covered), 1008)
        self.assertEqual(len(set(covered)), 1008)
        self.assertEqual(sorted(len(s) for s in parts), [192, 192, 192, 216, 216])


class PrivacyAndCompressionTests(unittest.TestCase):
    def test_quantize_roundtrip_and_constant_tensor(self):
        x = torch.linspace(-1.0, 1.0, steps=64).reshape(8, 8)
        for bits in (2, 8):
            qt = quantize(x, bits=bits)
            self.assertGreaterEqual(int(qt.q.min()), 0)
            self.assertLessEqual(int(qt.q.max()), 2 ** bits - 1)
            xh = dequantize(qt)
            self.assertEqual(xh.shape, x.shape)
            self.assertLess(float((x - xh).abs().max()), qt.scale + 1e-6)

        c = torch.full((4, 4), 3.25)
        qtc = quantize(c, bits=8)
        self.assertEqual(qtc.scale, 0.0)
        self.assertTrue(torch.allclose(dequantize(qtc), c))

    def test_laplace_dp_relative_and_absolute_modes(self):
        torch.manual_seed(0)
        u = torch.randn(64, 16) * 0.05
        rms = float(torch.sqrt(torch.mean(u ** 2)).item())
        res_rel = clip_and_add_laplace(u, clip_norm=1.0, epsilon=4.0, mode="relative", noise_ratio=0.25, clip_mult=4.0)
        self.assertAlmostEqual(res_rel.noise_scale, 0.25 * rms, places=6)
        self.assertEqual(res_rel.tensor.shape, u.shape)

        res_abs = clip_and_add_laplace(u, clip_norm=1.0, epsilon=4.0, clip_type="l1", mode="absolute")
        self.assertAlmostEqual(res_abs.noise_scale, 0.25, places=6)
        self.assertLessEqual(res_abs.clipped_norm, 1.0 + 1e-6)

        with self.assertRaises(ValueError):
            clip_and_add_laplace(u, clip_norm=1.0, epsilon=0.0, mode="absolute")

    def test_rdp_privacy_accountant(self):
        r100 = epsilon_total(eps_round=1.0, rounds=100, delta=1e-5)
        self.assertLess(r100.eps_total_rdp, r100.eps_total_naive)
        self.assertAlmostEqual(r100.eps_total_rdp, 72.4038593, places=4)
        self.assertAlmostEqual(r100.eps_total_naive, 100.0)

        acc = PrivacyAccountant(eps_round=4.0, delta=1e-5, eps_max=10.0)
        p1 = acc.step()
        self.assertFalse(acc.budget_exhausted())
        self.assertAlmostEqual(p1.eps_total_rdp, 4.04243817, places=5)
        acc.step()
        acc.step()
        self.assertTrue(acc.budget_exhausted())


class FedRandTrustAggregationTests(unittest.TestCase):
    def _dummy_state(self, val_a: float, val_b: float):
        return {
            f"layer0{LORA_A_SUFFIX}": torch.full((4, 8), val_a),
            f"layer0{LORA_B_SUFFIX}": torch.full((8, 4), val_b),
            f"layer1{LORA_A_SUFFIX}": torch.full((4, 8), val_a * 2),
            f"layer1{LORA_B_SUFFIX}": torch.full((8, 4), val_b * 2),
        }

    def test_fedrand_split_keeps_opposite_matrix_private_and_aggregates(self):
        rng = torch.Generator().manual_seed(42)
        s0 = self._dummy_state(0.1, 0.2)
        s1 = self._dummy_state(0.3, 0.4)
        p0, priv0 = split_and_protect(0, s0, share_prob=0.5, clip_norm=1.0, epsilon=4.0, quant_bits=8, rng=rng)
        p1, priv1 = split_and_protect(1, s1, share_prob=0.5, clip_norm=1.0, epsilon=4.0, quant_bits=8, rng=rng)

        self.assertEqual(len(p0.shared), 2)
        self.assertEqual(len(priv0), 2)
        for sm in p0.shared:
            opp = LORA_B_SUFFIX if sm.which == "A" else LORA_A_SUFFIX
            self.assertIn(sm.layer + opp, priv0)

        sum0 = build_summary(0, 100, {"a": 50, "b": 50}, [2.0, 0.5], p0.update_l2_norm, num_classes=2)
        sum1 = build_summary(1, 100, {"a": 50, "b": 50}, [2.0, 0.6], p1.update_l2_norm, num_classes=2)
        trust = {
            0: SimpleNamespace(client_id=0, score=0.9, rationale="ok", source="heuristic"),
            1: SimpleNamespace(client_id=1, score=0.8, rationale="ok", source="heuristic"),
        }
        global_init = self._dummy_state(0.0, 0.0)
        new_global, contrib = aggregate(global_init, [p0, p1], [sum0, sum1], trust)
        self.assertGreaterEqual(len(contrib), 2)
        self.assertEqual(set(new_global.keys()), set(global_init.keys()))

    def test_trust_parser_and_exploding_norm_penalty(self):
        self.assertAlmostEqual(_parse_score("Score: 0.85\nReason: good."), 0.85)
        self.assertAlmostEqual(_parse_score("Trust: 90"), 0.90)
        self.assertIsNone(_parse_score("Class 0 has 9 samples."))

        clean = build_summary(0, 200, {"a": 100, "b": 100}, [2.0, 0.2], 23.0, num_classes=2)
        exploding = build_summary(1, 200, {"a": 100, "b": 100}, [2.0, 0.2], 1200.0, num_classes=2)
        self.assertGreater(_heuristic_score(clean), _heuristic_score(exploding))


class EvalAndInferenceTests(unittest.TestCase):
    def test_metrics_comm_and_gia(self):
        m = compute_metrics([("Acne", "Acne"), ("Malaria", "Dengue"), ("Acne", None)], ["Acne", "Malaria", "Dengue"])
        self.assertEqual(m.n, 3)
        self.assertAlmostEqual(m.accuracy, 1 / 3)
        self.assertEqual(m.unparseable, 1)

        with tempfile.TemporaryDirectory() as tmp:
            ap = Path(tmp) / "adapter.pt"
            state = {
                f"l{i}{LORA_A_SUFFIX}": torch.randn(16, 64)
                for i in range(4)
            }
            for i in range(4):
                state[f"l{i}{LORA_B_SUFFIX}"] = torch.randn(64, 16)
            torch.save(state, ap)
            rep8 = account_from_adapter(ap, bits=8)
            rep2 = account_from_adapter(ap, bits=2)
            self.assertGreater(rep8.savings_pct, 85.0)
            self.assertGreater(rep2.savings_pct, 95.0)

            gia = run_gia(state, seed=0, max_layers=4)
            self.assertAlmostEqual(gia.unprotected_cos, 1.0, places=3)
            self.assertLess(abs(gia.fednemo_cos), 0.3)

    def test_serialization_and_mocked_inference_preserve_label_space(self):
        set_label_space([])
        labels = infer_mod._ensure_label_space()
        self.assertEqual(len(labels), 24)

        rec = ClinicalRecord(record_id="t0", label="Malaria", free_text="High fever and chills")
        prompt = build_prompt(rec, labels)
        self.assertIn("Malaria", prompt)
        self.assertIn("High fever and chills", prompt)

        parsed = parse_model_output("Diagnosis: Malaria. Fever and chills match.", labels)
        self.assertEqual(parsed["predicted_label"], "Malaria")

        fake_lm = object()
        with patch.object(infer_mod, "parse_document_image") as mock_parse, patch.object(
            infer_mod, "generate", return_value="Diagnosis: Jaundice."
        ):
            mock_parse.return_value = SimpleNamespace(
                status="ok", raw_content="Yellowish skin and dark urine.", error=None
            )
            res = infer_mod.run_inference("dummy.png", lm=fake_lm)
            self.assertEqual(res.parse_status, "ok")
            self.assertEqual(res.predicted_label, "Jaundice")


if __name__ == "__main__":
    unittest.main()

