# Litmus — Latency, Memory & VRAM Report

## 1. Measured Deterministic Core & Harness Benchmark (All 6 Sample Candidates)

Measured locally on Linux (AMD Ryzen 7 7435HS, Python 3.12.13, `LITMUS_MODEL_TIER=mock`, `LITMUS_PREFIX_CACHE=1`) via `uv run python tests/benchmark.py` through the official competition harness across all 6 candidates (12 Git repositories) plus 6-way standalone ranking on `ranking/job_description.md`:

| Candidate | Exit Code | Warnings | `start()` (s) | Max `suggest()` (s) | Max `record()` (s) | `report()` (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `candidate_01` | 0 | 0 | 0.8135 | 0.0005 | 0.0051 | 0.0007 |
| `candidate_02` | 0 | 0 | 0.6272 | 0.0002 | 0.0018 | 0.0012 |
| `candidate_03` | 0 | 0 | 0.7395 | 0.0004 | 0.0031 | 0.0010 |
| `candidate_04` | 0 | 0 | 0.4195 | 0.0004 | 0.0028 | 0.0010 |
| `candidate_05` | 0 | 0 | 0.4970 | 0.0004 | 0.0023 | 0.0011 |
| `candidate_06` | 0 | 0 | 0.5838 | 0.0003 | 0.0026 | 0.0010 |

### Aggregate Resource & Limit Margin (Deterministic Core)
- **Mean / Max `start()` per candidate:** `0.6134s` / `0.8135s` *(hard limit: `600s`)*
- **Max `suggest()` per turn:** `0.0005s` *(hard limit: `20s`)*
- **Max `record()` per turn:** `0.0051s` *(hard limit: `20s`)*
- **Max `report()`:** `0.0012s` *(hard limit: `20s`)*
- **Standalone 6-way `rank()`:** `0.0146s`, Exit Code `0` *(hard limit: `600s`)*
- **Peak Process System RAM (`ru_maxrss`):** **`46.27 MiB`** *(budget: `30,720 MiB`)*
- **Litmus Process GPU VRAM (`mock` / Tier-0):** **`0 MiB`** *(zero PyTorch / zero model weights loaded)*

---

## 2. Kaggle T4 (`16 GB VRAM`, `30 GB RAM`) Local GGUF Runtime Envelope

Litmus uses `llama-cpp-python==0.3.8` (prebuilt CUDA wheel, zero PyTorch import) with `Q4_K_M` weights, `Q8_0` KV-cache quantization (`type_k=8, type_v=8`), compiled C++ GBNF JSON schemas, tight output caps (`suggest <= 220`, `record <= 260`, `report <= 350` tokens), and deterministic KV-cache prefix snapshot reuse (`save_state()` / `load_state()`).

| Profile (`LITMUS_MODEL_TIER`) | Pinned GGUF Model | Est. Model + KV VRAM (T4) | Est. Process RAM | Est. T4 Decode Speed | Est. `record()` Turn Time (w/ Prefix Cache) |
| --- | --- | --- | --- | --- | --- |
| `kaggle_7b` *(default)* | `Qwen2.5-Coder-7B-Instruct` (`Q4_K_M`) | ~5.8–6.5 GB / 16 GB | ~1.2 GB / 30 GB | ~28–38 tok/s | ~4–8s *(limit: 20s; internal cap: 16s)* |
| `kaggle_3b` *(fast alt)* | `Qwen2.5-Coder-3B-Instruct` (`Q4_K_M`) | ~2.8–3.2 GB / 16 GB | ~1.0 GB / 30 GB | ~55–70 tok/s | ~2–4s *(limit: 20s; internal cap: 16s)* |
| `mock` *(Tier-0 CI)* | Deterministic forensics + BM25 | 0 GB | ~46 MiB | N/A | `<0.01s` |

### Reproducing Live Numbers on Kaggle T4
Inside the Kaggle T4 notebook session (after Cell 2 downloads the pinned GGUF), run:
```bash
LITMUS_MODEL_TIER=kaggle_7b python tests/benchmark.py
LITMUS_MODEL_TIER=kaggle_3b python tests/benchmark.py
```
and record the measured T4 outputs directly from `runs/benchmark.json`.

---

## 3. Phase 6 Verifiable Eval Scorecard Summary

Executed via `uv run python tests/eval_scorecard.py` through the official harness:
- **8/8 Persona Cases:** `PASS` (`Exit Code 0`, `0` problems, `0` warnings)
- **False Accusations of Genuine Authors:** **`0`**
- **Fluency Fairness Invariance (Fluent Expert vs. Nervous Broken English):** **`True` (0 level delta)**
- **Demographic Fairness Invariance (Name/Gender/City/College/CGPA Swap):** **`True` (0 level delta)**
- **Exact Bit-for-Bit Reproducibility (`harness repro` on Expert & Injection Attacker):** **`True / True`**
