# Litmus — Evidence-Grounded Local AI Interview Engine

An offline, deterministic technical interviewer that inspects real Git history, AST code structure, and build/test logs before asking a single question—backing every brief statement, live note, skill level, verdict, and candidate ranking with verified repository and conversation evidence.

## Architecture Highlights
- **Zero-VRAM Deterministic Forensics (`src/litmus/forensics/`):** Multi-author Git ownership/cadence/attribution-removal analysis, multi-language code symbol & tech-stack indexing, build/run log failure diagnosis (e.g., `.gitignore` omissions vs. fraud), PII-redacting resume/JD parsers, and 3-layer prompt-injection defense.
- **Zero-Hallucination Evidence Vault (`src/litmus/evidence.py`):** Pre-validates every `code` (`main`-branch raw `\n` line counts), `commit` (40-char lowercase SHA), `build`, `resume`, `job_description`, and `answer` citation before returning any JSON reply.
- **Local GGUF Inference (`src/litmus/llm/`):** `llama-cpp-python` (zero PyTorch overhead) with C++ GBNF JSON schemas, greedy deterministic decoding (`temp=0`, `seed=42`), KV-cache prefix snapshot reuse, and a 0-VRAM `MockLLM` tier for fast local CI.
- **Adaptive State Machine & Conservative Verdicts (`src/litmus/interview/`):** Supports both `copilot` (human-override adaptive via `<10ms` code-aware BM25 retrieval) and `ai_only` (automatic early stopping), strict `Inconclusive` asymmetry, declared heuristics, and standalone deterministic `rank()`.

See [doc/ARCHITECTURE.md](doc/ARCHITECTURE.md) and [doc/LATENCY_REPORT.md](doc/LATENCY_REPORT.md) for detailed design and measured benchmarks.

## Quick Start (Local Development)

```bash
# 1. Install pinned dependencies
uv sync --extra dev

# 2. Run full unit + 6-persona verifiable eval test suite
uv run pytest -v

# 3. Run the Phase 6 verifiable eval scorecard (personas, fairness A/B, repro)
uv run python tests/eval_scorecard.py

# 4. Run latency & memory benchmark across all 6 sample candidates + 6-way ranking
uv run python tests/benchmark.py
```

## Running Through the Official Harness

```bash
# Copilot mode (scripted)
PYTHONPATH=src:starter-kit uv run python -m harness run \
  --class src/litmus/copilot.py:LitmusCopilot \
  --candidate starter-kit/candidates/candidate_03 \
  --script starter-kit/examples/scripts/demo_script.json

# AI-only interactive mode (type answers yourself!)
PYTHONPATH=src:starter-kit uv run python -m harness run \
  --class src/litmus/copilot.py:LitmusCopilot \
  --candidate starter-kit/candidates/candidate_06 \
  --mode ai_only

# Exact bit-for-bit reproducibility check
PYTHONPATH=src:starter-kit uv run python -m harness repro \
  --class src/litmus/copilot.py:LitmusCopilot \
  --candidate starter-kit/candidates/candidate_04 \
  --script starter-kit/examples/scripts/demo_script.json
```

## Kaggle T4 Submission
1. Upload [notebooks/kaggle_submission.ipynb](notebooks/kaggle_submission.ipynb) to Kaggle with **Accelerator: GPU T4 x1**.
2. Attach the starter kit as a Kaggle dataset (auto-discovered under `/kaggle/input`).
3. Keep `LITMUS_MODEL_TIER="kaggle_7b"` (`Qwen2.5-Coder-7B-Instruct-GGUF` Q4_K_M) or switch to `"kaggle_3b"` (`Qwen2.5-Coder-3B-Instruct-GGUF` Q4_K_M) in Cell 2.
4. Setup cells install pinned versions and download pinned GGUF weights; the final cell runs `from harness import run; run(LitmusCopilot())` completely offline.
