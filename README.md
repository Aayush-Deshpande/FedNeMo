# FedNeMo

Local, in-process **federated fine-tuning of NVIDIA Nemotron-Mini-4B-Instruct**
for medical text classification (symptom description → disease), with a layered
privacy-preserving federation stack: **FedRand** split-adapter, **Laplace
differential privacy**, **quantized** transmission, and **entropy + trust-weighted
aggregation**.

Everything runs as local Python in a single process on your **CUDA GPU** — **no
federation servers, no cloud orchestration**. The only optional outbound network
call is a single request to NVIDIA's hosted **nemotron-parse** API when
transcribing a scanned report image. Training and text inference are 100% local.

## Result (held-out, Symptom2Disease — 1,200 total · 192 held-out · 24 classes)

| Metric | Value |
|---|---|
| **Accuracy** | **87.5%** (168 / 192) |
| **Macro-F1** | **0.862** |
| **Unparseable outputs** | **0.0%** |
| **Comm. savings (8-bit + FedRand)** | **87.5%** (~8×: 92.27 MB → 11.54 MB / node / round) |
| **Setup** | 5 nodes · 4 rounds · DP on (`relative`) · 8-bit quant · LoRA r=16 · RTX 4050 6 GB |

Full breakdown: [`v1/docs/RESULTS.md`](v1/docs/RESULTS.md) · detailed run report:
[`v1/docs/REPORT_final.md`](v1/docs/REPORT_final.md) · compressed full audit bundle:
[`v1/docs/evidence/audit_final_bundle.zip`](v1/docs/evidence/audit_final_bundle.zip).

---

## ⚠️ Model setup (required — the 8.4 GB base checkpoint is NOT in Git)

The base checkpoint **`nvidia/Nemotron-Mini-4B-Instruct` (~8.4 GB safetensors)**
exceeds GitHub's file-size limit and is intentionally gitignored. Download it
directly from Hugging Face into `v1/models/Nemotron-Mini-4B-Instruct/`:

```bash
cd v1
pip install -r requirements.txt
python -m fednemo.scripts.download_model
```

This creates:

```text
v1/models/Nemotron-Mini-4B-Instruct/
├── config.json
├── model.safetensors
└── tokenizer.json, tokenizer.model, ...
```

To point to an existing local checkpoint anywhere else, set `FEDNEMO_MODEL_PATH`:

```powershell
set FEDNEMO_MODEL_PATH=E:\path\to\Nemotron-Mini-4B-Instruct   # Windows CMD
$env:FEDNEMO_MODEL_PATH="D:\Code\models\Nemotron-Mini-4B-Instruct"  # PowerShell
```

`model.safetensors` is preferred (PyTorch 2.5.x blocks legacy `pytorch_model.bin`
under CVE-2025-32434).

---

## Project structure

```text
v1/
├── README.md · requirements.txt · .env.example
├── fednemo/                 # source package
│   ├── config.py            # ALL tunables + model/adapter path helpers
│   ├── audit.py             # per-node/round/run audit trail
│   ├── data/                # loaders, ClinicalRecord, stratified holdout & IID partition
│   ├── model/               # VRAM-bounded GPU/CPU Nemotron loader + prompt serialization
│   ├── federated/           # client, orchestrator, fedrand, dp, quantization,
│   │                        #   aggregator, trust_agent, privacy_accounting
│   ├── inference/           # nemotron-parse client, field mapping, infer, sample report
│   ├── eval/                # held-out metrics, comm accounting, GIA sanity check
│   └── scripts/             # CLI entry points (train, eval, infer, report, comm, download_model)
├── tests/                   # CPU unit test suite (runs without 8.4 GB model)
├── data/                    # Symptom2Disease.csv (1,200 records, 24 classes)
├── models/                  # Nemotron-Mini-4B-Instruct/ (gitignored, downloaded via HF)
├── adapters/                # trained global adapter (global_adapter_final.pt, 92.4 MB)
├── artifacts/               # local run outputs (also archived in docs/evidence/audit_final_bundle.zip)
├── docs/                    # RESULTS.md, REPORT_final.md, VIDEO_GUIDE.md, evidence/
└── frontend/                # React 19 + Vite showcase & offline protocol simulator
```

---

## GPU Execution Model

Training runs on **CUDA GPU by default** (`torch.cuda.is_available()` is required):
- **GPU (CUDA 0, 4-bit NF4, `bfloat16` compute):** All 32 transformer decoder
  layers, trainable LoRA adapters (`q/k/v/o/up/down_proj`), `model.norm`, and
  `lm_head` (default `LM_HEAD_DEVICE = "cuda"`, ~4.4 GB peak VRAM).
- **CPU (`float32`):** Only the frozen 256k-vocab `embed_tokens` lookup table
  stays on CPU (no weights trained there), plus lightweight post-round DP,
  quantization, and aggregation on LoRA matrices. Setting `--lm-head-device cpu`
  is optional if you need peak VRAM under ~2.4 GB.

---

## Commands (run from `v1/`)

```bash
# 0) Run CPU unit tests (no 8.4 GB checkpoint required)
python -m unittest discover -s tests -v

# 1) Federated training on GPU -> writes adapters/global_adapter_<tag>.pt + audit trail
python -m fednemo.scripts.run_training --tag run

# 2) Held-out evaluation -> accuracy + macro-F1 + eval_<tag>.json
python -m fednemo.scripts.run_eval --tag final

# 3) Detailed report -> docs/REPORT_<tag>.md
python -m fednemo.scripts.generate_report --tag final

# 4) Communication-savings accounting
python -m fednemo.scripts.run_comm_report --tag final

# 5) Local symptom-text inference (100% offline, no API key needed)
python -m fednemo.scripts.run_inference --text "High fever with severe chills and headache." --tag final

# 6) Scanned report image inference (uses NVIDIA_API_KEY for nemotron-parse)
python -m fednemo.scripts.run_inference --image artifacts/sample_report.png --tag final
```

## Key config defaults (`v1/fednemo/config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `NUM_CLIENTS` | 5 | sequential federated nodes |
| `NUM_ROUNDS` | 4 | federation rounds |
| `MAX_SEQ_LEN` | 160 | max sequence length |
| `GRAD_ACCUM_STEPS` | 4 | effective batch size |
| `LORA_RANK` / `LORA_ALPHA` | 16 / 32 | adapter capacity (0.55% trainable) |
| `FEDRAND_SHARE_PROB` | 0.5 | P(share A) per layer per round |
| `DP_MODE` / `DP_NOISE_RATIO` | relative / 0.25 | Laplace DP calibration |
| `QUANT_BITS` | 8 | transmission quantization (2 or 8) |
| `LM_HEAD_DEVICE` | cuda | `lm_head` placement (`cuda` or `cpu`) |

## Honest engineering notes

- **DP calibration:** Default `relative` mode scales Laplace noise to 25% of each
  matrix's own RMS to preserve SNR; it is a **signal-relative heuristic**, not pure
  `(ε,0)`-DP (strict `(ε,0)`-DP is available via `--dp-mode absolute`). Reported
  `ε_total(RDP) ≈ 16.0` (`δ=1e-5`, 4 rounds) reflects the configured `DP_EPSILON=4.0`
  budget schedule.
- **Trust scoring:** In all 4 rounds of the `final` audited run, base-model score
  parsing fell back cleanly to the deterministic update-health heuristic
  (`"trust_source": "heuristic"` in `audit_final/global/round_*.json`).
- **Inference API:** `nemotron-parse` image transcription is implemented against
  NVIDIA's documented endpoint, while live image-to-diagnosis accuracy remains
  unverified without a live `NVIDIA_API_KEY` and matched clinical scans.
- **Browser showcase (`v1/frontend/`):** Runs as a static offline simulator seeded
  from the audited run logs; it does not connect to a live 4B model server.
