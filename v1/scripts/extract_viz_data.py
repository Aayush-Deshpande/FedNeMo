"""Extract real per-client training data from the FedNeMo audit trail for
visualization (LinkedIn gradient-descent plot).

Reads: v1/artifacts/audit_final/{node_X}/{round_Y}/report.json
Writes (to v1/docs/evidence/viz/):
  - per_client_loss_steps.csv   : per-step loss, one row per (client, round, step)
  - per_client_loss_rounds.csv  : per-round loss_start / loss_end summary
  - loss_surface_points.csv     : 20 real points (client, round, pca1, pca2, loss_end)
  - viz_data.json               : everything bundled for JS/matplotlib

Everything here is measured from the logged run (5 clients x 4 rounds).
The 2 PCA axes are computed from the end-of-round LoRA adapter weight
statistics (per-layer l2_norm/mean/std/abs_mean of trained A and B), so the
(pca1, pca2, loss) points are real; they are NOT synthetic.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

V1 = Path(__file__).resolve().parent.parent
AUDIT = V1 / "artifacts" / "audit_final"
OUT = V1 / "docs" / "evidence" / "viz"
OUT.mkdir(parents=True, exist_ok=True)

NUM_CLIENTS = 5
NUM_ROUNDS = 4


def load_report(client: int, rnd: int) -> dict:
    p = AUDIT / f"node_{client}" / f"round_{rnd}" / "report.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def feature_vector(report: dict) -> np.ndarray:
    """Fixed-length weight-geometry feature for a (client, round) snapshot.

    Uses per-layer stats of the trained A and B matrices (always present,
    independent of which one was shared). 4 stats x 2 matrices per layer.
    """
    feats = []
    for layer in report["per_layer"]:
        for mkey in ("trained_A", "trained_B"):
            m = layer[mkey]
            feats.extend([m["l2_norm"], m["mean"], m["std"], m["abs_mean"]])
    return np.asarray(feats, dtype=np.float64)


def main() -> None:
    step_rows = []          # client, round, step, loss
    round_rows = []         # client, round, loss_start, loss_end, steps, num_samples
    feat_matrix = []        # (client, round) feature vectors
    point_meta = []         # (client, round, loss_end)

    for c in range(NUM_CLIENTS):
        for r in range(1, NUM_ROUNDS + 1):
            rep = load_report(c, r)
            lt = rep["local_training"]
            traj = lt.get("loss_trajectory", [])
            for step, loss in enumerate(traj):
                step_rows.append((c, r, step, loss))
            round_rows.append((
                c, r, lt["loss_start"], lt["loss_end"],
                lt.get("steps"), lt.get("num_samples"),
            ))
            feat_matrix.append(feature_vector(rep))
            point_meta.append((c, r, lt["loss_end"]))

    # ---- PCA (manual, via SVD) to 2 components over the 20 snapshots -------- #
    X = np.vstack(feat_matrix)                    # (20, D)
    Xc = X - X.mean(axis=0, keepdims=True)
    # standardize columns (features have wildly different scales)
    std = Xc.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    Xs = Xc / std
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    pcs = U[:, :2] * S[:2]                         # (20, 2) projected coords
    explained = (S ** 2) / (S ** 2).sum()

    # ---- write per-step loss ---------------------------------------------- #
    with open(OUT / "per_client_loss_steps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["client", "round", "step", "loss"])
        w.writerows(step_rows)

    # ---- write per-round loss --------------------------------------------- #
    with open(OUT / "per_client_loss_rounds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["client", "round", "loss_start", "loss_end", "steps", "num_samples"])
        w.writerows(round_rows)

    # ---- write 3D surface points ------------------------------------------ #
    surface = []
    with open(OUT / "loss_surface_points.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["client", "round", "pca1", "pca2", "loss_end"])
        for (c, r, loss_end), (p1, p2) in zip(point_meta, pcs):
            w.writerow([c, r, float(p1), float(p2), loss_end])
            surface.append({
                "client": c, "round": r,
                "pca1": float(p1), "pca2": float(p2),
                "loss_end": loss_end,
            })

    # ---- bundle JSON ------------------------------------------------------- #
    bundle = {
        "meta": {
            "num_clients": NUM_CLIENTS,
            "num_rounds": NUM_ROUNDS,
            "logging_granularity": "loss=per-step, params=per-round(end)",
            "pca_explained_variance_ratio": [float(explained[0]), float(explained[1])],
            "note": "loss_surface points are real (20 = 5 clients x 4 rounds). "
                    "PCA axes come from end-of-round LoRA weight stats.",
        },
        "loss_rounds": [
            {"client": c, "round": r, "loss_start": ls, "loss_end": le,
             "steps": st, "num_samples": ns}
            for (c, r, ls, le, st, ns) in round_rows
        ],
        "loss_steps": [
            {"client": c, "round": r, "step": s, "loss": l}
            for (c, r, s, l) in step_rows
        ],
        "loss_surface_points": surface,
    }
    with open(OUT / "viz_data.json", "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    print(f"clients={NUM_CLIENTS} rounds={NUM_ROUNDS}")
    print(f"per-step loss rows : {len(step_rows)}")
    print(f"per-round rows     : {len(round_rows)}")
    print(f"surface points     : {len(surface)}")
    print(f"PCA explained var  : {explained[0]:.3f}, {explained[1]:.3f}")
    print(f"output dir         : {OUT}")


if __name__ == "__main__":
    main()
