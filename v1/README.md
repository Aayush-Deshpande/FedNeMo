# FedNeMo (`v1/`)

Single-process, GPU-accelerated federated QLoRA fine-tuning of **NVIDIA
Nemotron-Mini-4B-Instruct** on `Symptom2Disease.csv` (1,200 records, 24 classes),
combining **FedRand** A/B matrix splitting, **Laplace DP**, **8-bit / 2-bit
affine quantization**, **RDP accounting**, and **trust × entropy aggregation**.

See the [root README](../README.md) for full architecture details, and
[`docs/RESULTS.md`](docs/RESULTS.md) / [`docs/REPORT_final.md`](docs/REPORT_final.md)
for the audited `87.5%` held-out run (`168 / 192`).

## Quickstart

```bash
pip install -r requirements.txt

# Download the ~8.4 GB base checkpoint into v1/models/Nemotron-Mini-4B-Instruct/
python -m fednemo.scripts.download_model

# Run CPU unit tests (no checkpoint required)
python -m unittest discover -s tests -v

# Run communication savings report against the committed final adapter
python -m fednemo.scripts.run_comm_report --tag final

# Run federated training (uses CUDA GPU by default: LM_HEAD_DEVICE="cuda")
python -m fednemo.scripts.run_training --tag run

# Evaluate on held-out split
python -m fednemo.scripts.run_eval --tag final

# Local offline text inference
python -m fednemo.scripts.run_inference --text "High fever with chills and sweating." --tag final
```

## Fine-tuned assets

- **Trained global LoRA adapter:** `adapters/global_adapter_final.pt` (92.4 MB, committed)
- **Full audited run bundle (compressed):** `docs/evidence/audit_final_bundle.zip` (2.41 MB — contains `audit_final/` per-node/per-round logs, `eval_final.json`, `holdout_final.json`, `training_report_final.json`, and `sample_report.png`).
