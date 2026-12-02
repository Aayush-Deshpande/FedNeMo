# FedNeMo — Presenter's Guide (3–4 min video)

> Everything here is grounded in the actual repo. Where the original design doc
> named tools we did NOT end up using (NVIDIA FLARE orchestration, DXO messaging),
> this guide states what we ACTUALLY built instead. Nothing is invented — numbers
> come from `docs/RESULTS.md`, `artifacts/audit_final/`, and the comm accounting.

---

## 0. The one-sentence pitch

"FedNeMo fine-tunes a 4-billion-parameter NVIDIA Nemotron model across 5 simulated
hospitals that never share raw patient data — and it does so privately (differential
privacy), cheaply (87.5% less communication), and on a single 6 GB laptop GPU —
reaching 87.5% diagnostic accuracy, ~1.5 points behind a non-private centralized
baseline."

---

## 1. Project Overview

**Problem.** Hospitals hold the clinical text needed to fine-tune a good medical LLM,
but privacy law and risk mean they cannot pool raw records into one dataset.
Federated learning lets them train a shared model without moving data — but three
problems remain: (a) the *updates themselves* can leak training data (gradient
inversion), (b) transmitting full model updates every round is expensive, and
(c) a 4B model won't fit the modest GPUs a real clinic has.

**Why existing approaches fall short.** Plain FedAvg shares full-precision updates
(costly) and offers no privacy guarantee (updates leak). Adding differential
privacy naively destroys a small LoRA update (we hit this — noise 600× the signal
produced gibberish). And nobody hands you a recipe for a 256k-vocab 4B model on 6 GB.

**Our core innovation.** Combine four mechanisms into one coherent stack:
1. **FedRand** — each client shares only *half* of its LoRA adapter (A **or** B per
   layer), keeping the other half private. Halves bandwidth AND breaks the algebra a
   gradient-inversion attacker needs.
2. **Signal-relative Laplace DP** — noise calibrated to 25% of each update's own
   magnitude, so privacy doesn't nuke the signal.
3. **Adaptive quantization** — 8-bit (or 2-bit) transmission of the shared half.
4. **Entropy + trust-weighted aggregation** — weight clients by data diversity,
   volume, and a trustworthiness score (poison resistance).

**Value proposition.** Private, communication-efficient federated fine-tuning of a
production NVIDIA model that actually runs on consumer hardware.

---

## 2. 3–4 Minute Presentation Flow (with timings)

| # | Section | Time | What to say |
|---|---------|------|-------------|
| 1 | **Hook** | 0:00–0:20 | "Five hospitals want one shared diagnostic AI, but none can share a single patient record. Here's how I did it on a laptop." |
| 2 | **Problem** | 0:20–0:45 | Data can't be pooled; updates leak; 4B won't fit small GPUs. |
| 3 | **Existing limits** | 0:45–1:05 | FedAvg = expensive + leaky; naive DP breaks small updates. |
| 4 | **Solution** | 1:05–1:30 | The 4-mechanism stack (FedRand + DP + quant + smart aggregation). |
| 5 | **Architecture** | 1:30–2:15 | Walk the round loop (client → protect → aggregate). Show diagram. |
| 6 | **Key innovations** | 2:15–2:50 | FedRand half-sharing (dual benefit) + signal-relative DP fix. |
| 7 | **Results** | 2:50–3:30 | 87.5% acc, 0.86 F1, 87.5% comm savings, runs on 6 GB. Show RESULTS.md + loss plot. |
| 8 | **Close** | 3:30–3:50 | "Privacy, efficiency, and accessibility in one federated stack — the ~1.5-point gap to centralized is the honest, small cost of privacy." |

---

## 3. Architecture Walkthrough (explain without code)

**What we DID build vs the original design doc:**

| Design doc said | We actually used |
|---|---|
| NVIDIA FLARE for orchestration | A plain **in-process Python orchestrator** (`orchestrator.py`) that runs clients **sequentially, one at a time** in a single process — no server, no cluster. This was a deliberate choice: single 6 GB GPU means clients *can't* run in parallel anyway, and it keeps the demo fully self-contained. |
| DXO objects for client↔server messaging | A **plain Python dataclass `ClientPayload`** carrying the quantized shared matrices + metadata. No network messaging layer. |
| Cloud / multi-node deployment | **One laptop, one GPU.** Federation is *simulated* faithfully (private state per client persists across rounds) but co-located. |

**The pipeline, start to finish:**

1. **Data partition.** `Symptom2Disease.csv` (1,200 records, 24 diseases) → a
   stratified **held-out set** is reserved first (never seen by any node), then the
   rest is split **IID, balanced, equal-parts** across 5 nodes (~200 records each).
2. **Model load (once).** Nemotron-Mini-4B loads with a VRAM-bounded layout:
   4-bit NF4 transformer body on GPU, the 256k-vocab `embed_tokens` on CPU,
   `lm_head` on GPU (4-bit). Peak ~2.3 GB. A LoRA adapter (rank 16) is attached —
   only 0.55% of params (~23M) are trainable.
3. **Round loop** (4 rounds), for each round, for each client sequentially:
   a. **Local train** on the client's full shard, reshuffled each round, with
      gradient accumulation (effective batch 4).
   b. **FedRand split** — per layer, a coin flip (`Bernoulli(0.5)`) decides whether
      to share matrix **A or B**; the other stays private on the client.
   c. **DP** — add Laplace noise = 25% of the shared matrix's own RMS.
   d. **Quantize** the shared matrix to 8-bit and package it.
4. **Trust scoring.** The same base model (adapter disabled) reads a text summary of
   each update and scores trustworthiness; blended with a deterministic heuristic so
   a bad model read can't wrongly zero a node.
5. **Aggregation.** Per (layer, matrix) slot, combine contributors weighted by
   `trust × entropy-importance`. Slots nobody sent this round keep their old value.
6. **Repeat**, then **save the global adapter** (`adapters/global_adapter_final.pt`).
7. **Inference (built, not fully verified live).** A scanned report image →
   NVIDIA hosted **nemotron-parse** API (the ONLY network call) → rule-based field
   mapping → local fine-tuned model → predicted disease.

---

## 4. Repository Walkthrough (what to open on camera)

**Show these (high value):**

| File | Purpose | Show? |
|---|---|---|
| `README.md` | Full overview + honest notes | ✅ open first |
| `fednemo/config.py` | Every knob in one place (nodes, rounds, DP, quant, LoRA) | ✅ great for "here's the whole system's dials" |
| `fednemo/federated/orchestrator.py` | The round loop — the heart | ✅ scroll the `for rnd / for client` loop |
| `fednemo/federated/fedrand.py` | The A/B split innovation | ✅ briefly |
| `fednemo/federated/dp.py` | Signal-relative Laplace noise | ✅ briefly |
| `fednemo/federated/aggregator.py` | trust × entropy weighting | ✅ briefly |
| `docs/RESULTS.md` | The headline numbers | ✅ end on this |
| `artifacts/audit_final/node_0/round_1/report.json` | Real per-layer gradient before/after DP/quant | ✅ powerful proof it's real |
| `docs/evidence/viz/per_client_loss.png` | Per-client loss curves | ✅ visual |

**Mention but don't open:** `client.py`, `quantization.py`, `trust_agent.py`,
`privacy_accounting.py`, `eval/`, `inference/`.

**Skip:** `__pycache__/`, `scripts/` internals, the 16 GB model folder.

---

## 5. Key Technical Components

| Component | What it is | Why chosen / alternative | Role in FedNeMo |
|---|---|---|---|
| **Nemotron-Mini-4B-Instruct** | NVIDIA dense 4B instruct LLM (256k vocab) | The target NVIDIA model; dense (not Mamba/MoE) so standard LoRA works | The model being fine-tuned |
| **LoRA (via PEFT)** | Low-rank adapters on attention+MLP | Train 0.55% of params vs full FT; fits 6 GB | What actually gets trained & shared |
| **4-bit NF4 (bitsandbytes)** | Quantized model weights | Only way 4B fits 6 GB | Base model storage on GPU |
| **FedRand** | Share A **or** B per layer per round (from FedRand paper) | Halves comm AND blocks gradient inversion; alt = share everything | Core privacy + efficiency mechanism |
| **Laplace DP (relative mode)** | Per-element noise = 25% of signal RMS | Pure (ε,0)-DP with fixed C destroyed the signal; alt = Gaussian/absolute-C | Per-transmission privacy |
| **Adaptive quantization** | 8-bit affine per-tensor (scale+zero-point) | 8-bit near-lossless here; 2-bit for max compression | Shrinks the transmitted half |
| **Entropy+trust aggregation** | `w = trust × (λ·entropy + (1-λ)·volume)` | Weight by diversity+size+trust; FedAvg is the degenerate case | Robust global update |
| **RDP accounting** | Rényi-DP composition across rounds | Tighter ε than naive summation | Reports honest ε_total ≈ 16 |
| **GIA check** (`eval/gia.py`) | Gradient-inversion sanity test | Substantiates FedRand's structural claim | Privacy evidence |

**On FLARE / DXO / secure aggregation:** be upfront — "The original design referenced
NVIDIA FLARE and DXO messaging; I chose a lightweight in-process Python orchestrator
instead because everything runs on one GPU sequentially. No cryptographic secure
aggregation is used — privacy comes from FedRand + DP, not from an SMPC protocol."

---

## 6. Research Contributions

- **From existing research (cited):** FedRand (randomized LoRA subparameter sharing),
  LoRA/PEFT, Laplace DP, RDP accounting, entropy-aware client weighting. Papers are in
  `Papers/`.
- **Our original engineering contributions:**
  1. **Signal-relative DP calibration** — the fix that made DP + small LoRA updates
     coexist (naive fixed-C DP produced gibberish; we calibrate noise to 25% of the
     update's own RMS).
  2. **6 GB VRAM layout** for a 256k-vocab 4B model (split-device: NF4 body on GPU,
     embeddings on CPU) with a manual cross-device forward pass.
  3. **Integration** of FedRand + DP + quantization + trust aggregation into one
     working, fully-audited pipeline, plus a **transparent per-node/round audit trail**
     recording gradients before/after every transform.
- **Why innovative:** most FL demos show one mechanism; this shows the *interaction* of
  four, with honest measurement of the privacy–utility cost.

---

## 7. Performance & Metrics (all measured)

**Accuracy (held-out, never seen by any node):**
- **87.5% accuracy (168/192)**, **macro-F1 0.862**, **0% unparseable** outputs.
- 24 classes; random baseline ~4%; centralized non-private BERT reference ~89%.
- 7 classes perfect (F1 1.0); weakest is Common Cold (F1 0.0, confused with
  Pneumonia/Asthma — genuinely overlapping symptoms).

**Communication (per client, per round, 192 LoRA layers):**
- FedAvg baseline (both matrices, fp32): **92.28 MB**
- FedNeMo 8-bit (the trained run): **11.54 MB → 87.5% reduction**
- FedNeMo 2-bit config: **2.89 MB → 96.9% reduction**

> Note the two 87.5% numbers (accuracy and comm savings) are a **coincidence** — one
> is measured classification accuracy, the other is deterministic byte math from
> 8-bit + FedRand halving. If asked, say exactly that.

**Gradient before → after (real, node 0 round 1, from the audit log):**
- A shared attention matrix (`q_proj`, A): L2 norm **2.315 → 2.457** after DP;
  the added noise_scale was **0.0026 vs signal RMS 0.0104 = exactly 25%**.
- 8-bit quantization then changed L2 **2.457 → 2.457** (near-lossless).
- Loss for that node fell **3.42 → 0.087** in round 1; across 4 rounds nodes
  converge to ~1e-3.

**Efficiency / resources:**
- Peak training VRAM ~**2.3 GB** on a 6 GB RTX 4050.
- Total wall time for the 5-node × 4-round run: **~2450 s (~41 min)**.
- LoRA trainable params: **~23M (0.55%)** of the 4B model.

**Privacy:**
- **ε_total (RDP) ≈ 16.0** over 4 rounds (δ=1e-5) — a *moderate* budget.
- Distributed DP: 5-node averaging reduces effective aggregate noise ~**2.24×**.

**Not documented / not claimed:** exact inference latency (inference path built but not
verified end-to-end against the live API), and any centralized-from-scratch comparison
beyond the ~89% BERT reference. Say so if asked — don't invent.

---

## 8. Demo Guide (screen-by-screen)

1. **Open `README.md`** — read the one-line pitch and the results table (10s).
2. **Open `config.py`** — "here's the entire system as one control panel:
   5 nodes, 4 rounds, LoRA r16, DP relative 25%, 8-bit quant" (15s).
3. **Open `orchestrator.py`** — scroll to the `for rnd … for client …` loop; narrate
   the 4 steps: train → FedRand split → DP → quantize, then trust + aggregate (30s).
4. **Open `artifacts/audit_final/node_0/round_1/report.json`** — point at one layer:
   `sent_pre_dp → after_dp_noise → after_quantization`, and `noise_scale` vs
   `signal_rms` = 25%. "This is the actual gradient, before and after privacy." (25s)
5. **Show `docs/evidence/viz/per_client_loss.png`** — 5 clients converging (15s).
6. **End on `docs/RESULTS.md`** — 87.5% / 0.86 F1 / 87.5% comm savings (15s).

**Skip on camera:** running training live (~41 min), the inference API path, and
per-class confusion details.

**If you want a live command** (fast, safe): `python -m fednemo.scripts.run_comm_report --tag final`
regenerates the communication savings in seconds.

---

## 9. Likely Questions & Answers

1. **Q: Did you use NVIDIA FLARE?**
   A: No. I used a lightweight in-process Python orchestrator that runs clients
   sequentially. On a single 6 GB GPU clients can't run in parallel anyway, and this
   keeps the whole thing self-contained and auditable. FLARE would be the natural next
   step for real multi-node deployment.

2. **Q: How do you message updates between client and server — DXO?**
   A: No DXO. A plain `ClientPayload` dataclass carries the quantized shared matrices
   plus scale/zero-point metadata. It's a function call, not a network protocol,
   because everything is co-located.

3. **Q: What aggregation strategy?**
   A: Trust × entropy-importance weighting. `ν_i = λ·(entropy) + (1−λ)·(volume)`,
   times a trust score. Vanilla FedAvg is the degenerate case when trust and entropy
   are uniform — then weights collapse to sample-proportional averaging.

4. **Q: What is FedRand and why does it help twice?**
   A: Per layer per round, a coin flip shares only the A *or* B LoRA matrix; the other
   stays private. That halves bandwidth AND removes information an inversion attacker
   needs, since they never see a full A·B pair for a layer.

5. **Q: Your DP — is it real (ε,0)-DP?**
   A: The `absolute` mode is formal (ε,0)-DP but with fixed clip C=1.0 it destroyed our
   ~0.06-magnitude LoRA updates. I ship `relative` mode: Laplace noise = 25% of the
   update's own RMS. It's a signal-calibrated heuristic, not pure (ε,0)-DP — I'm explicit
   about that in the README. RDP accounting still reports ε_total ≈ 16.

6. **Q: Do you remove the noise at the server?**
   A: No — that's the point of DP; noise is not reversible. Instead, distributed DP
   helps: each node adds independent noise, and averaging 5 nodes reduces the noise the
   *global* model sees by ~√5 ≈ 2.24×, so utility survives while each transmission stays
   private.

7. **Q: Does quantization hurt accuracy?**
   A: At 8-bit, effectively no — the L2 norm of a matrix changed at the 5th decimal.
   2-bit is more aggressive (96.9% savings) but noisier; the shipped run is 8-bit.

8. **Q: How does 4B fit in 6 GB?**
   A: 4-bit NF4 body on GPU, 256k-vocab embeddings on CPU, lm_head on GPU 4-bit, and a
   manual forward pass across devices. Peak ~2.3 GB. Only the LoRA adapter (0.55%) trains.

9. **Q: Is the data split realistic (non-IID)?**
   A: The shipped run uses an IID balanced split (each node gets equal parts of every
   class) so the federated-vs-centralized comparison is clean. The code supports skewed
   splits too, and per-client loss curves still show non-monotonic, client-specific
   behavior.

10. **Q: How do you defend the accuracy number?**
    A: It's held-out (192 stratified samples, never seen by any node), evaluated with
    constrained decoding so every output is a valid class. 168/192 = 87.5%, macro-F1
    0.862. Full per-class breakdown is in `eval_final.json`.

11. **Q: What's the trust agent — a second model?**
    A: It's the *same* Nemotron with the LoRA adapter disabled, reading a text summary
    of each update and scoring trustworthiness. Blended with a deterministic heuristic so
    a parsing misfire can't wrongly zero a legitimate node (that bug cost us accuracy
    once).

12. **Q: Gradient inversion — did you actually test it?**
    A: There's a minimal GIA sanity check in `eval/gia.py` substantiating the structural
    claim; it's a sanity test, not a full adversarial evaluation. I'd flag that honestly.

13. **Q: Scalability beyond 5 nodes?**
    A: Sequential design scales in *time*, not memory — more nodes = longer wall time,
    not more VRAM. Real parallel scale-out is where FLARE would come in.

14. **Q: Biggest weakness?**
    A: Common Cold at F1 0.0 (symptom overlap with Pneumonia/Asthma), ε≈16 is moderate
    not strong, and the inference path isn't verified against the live API yet.

15. **Q: Why Symptom2Disease and not ECG?**
    A: We started on ECG/PTB-XL but CSV-only features had no learnable waveform signal
    (capped ~57%). Symptom text → disease is a genuine text-classification task the LLM
    can actually learn, which is the honest reason for the pivot.

16. **Q: What would you do next?**
    A: Real multi-node FLARE deployment, secure aggregation (SMPC) on top of DP, tighter
    ε, and verifying the image→parse→predict inference path end-to-end.

---

## 10. Key Talking Points (emphasize these)

- **The dual-benefit insight:** FedRand's half-sharing is the star — one trick buys both
  50% less bandwidth *and* structural privacy.
- **The honest DP fix:** naive DP produced gibberish; the signal-relative calibration is
  the engineering insight that made privacy + tiny LoRA updates coexist.
- **It runs on a laptop:** a 4B model, federated + private, on 6 GB. That accessibility is
  a genuine differentiator.
- **Radical transparency:** the audit trail logs every gradient before/after DP and
  quantization — you can *prove* what the system did to each number.
- **Honesty as a feature:** you quantify the ~1.5-point privacy cost and name the weak
  class instead of hiding it.

---

## 11. Speaking Notes (conversational, not word-for-word)

Open confident and concrete: "Imagine five hospitals that all want the same diagnostic
AI but legally can't share a single patient record." Land the tension fast.

Move to the problem in plain terms — pooling data is off the table, and even sharing
model *updates* can leak the data they were trained on. **[switch to architecture
diagram]** Walk the round loop with your finger: a client trains locally, then instead
of sending its whole update, FedRand flips a coin and sends only half — that half gets
noised for privacy and compressed to 8-bit. The server weights everyone by trust and
data diversity and averages them. Repeat four times.

**[open orchestrator.py]** "This loop right here is the whole system." Don't read code —
point at the `for round / for client` structure and name the four steps.

**[open the audit JSON]** This is your credibility moment: "This is a real gradient from
the run — here it is before privacy, after Laplace noise at exactly 25% of its own
magnitude, and after 8-bit quantization, which barely moves it." Let that land.

**[show the loss plot, then RESULTS.md]** "Five clients, converging. Final result:
87.5% accuracy, 87.5% less communication, on a 6 GB laptop GPU — about a point and a half
behind a non-private centralized model. That gap is the honest, small price of privacy."

Close on impact: "Private, efficient, and it runs on hardware a real clinic actually has."

**Honesty reminders while speaking:** if asked about FLARE/DXO, say you used an
in-process orchestrator by choice; if asked about DP rigor, admit relative-mode is a
calibrated heuristic; don't claim inference latency you didn't measure.
