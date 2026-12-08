# Attest — Evidence-Grounded Local AI Interviewer Design Spec

**Date:** 2026-12-08  
**Project Directory:** `/home/asus-ronak/.gemini/antigravity/scratch/attest`  
**Build Style:** Step-by-step incremental phases (`vigil` workflow: small testable steps → run on real sample candidates → plain-English walkthrough → break-and-fix checks → Git checkpoints).  
**Primary Submission Target:** Clean Python repository + offline **Kaggle Notebook** (`1× NVIDIA T4 16 GB VRAM, 30 GB RAM`, ending with `from harness import run; run(AttestCopilot())`), with local laptop dev support (`RTX 2050 4 GB VRAM, ~8 GB RAM`).

---

## 1. Problem & Non-Negotiable Constraints

Attest screens and validates candidate projects from their real code, git history, and build/run logs against a job description, conducts an adaptive technical interview (up to 10 questions) in either **`copilot`** or **`ai_only`** mode, produces a strictly traceable final report, and deterministically ranks multiple candidates interviewed for the same job.

### Hard Competition Rules
1. **100% Local & Offline at Runtime:** No hosted model APIs. Kaggle setup cells may install pinned packages and download pinned model weights; once `start()` or `rank()` begins, zero network access is allowed.
2. **Hard Time Limits:**
   - `start`: ≤ 600s (10 min)
   - `rank`: ≤ 600s (10 min, standalone fresh instance)
   - `suggest`, `asked`, `record`, `notes`, `report`: ≤ **20s** (internal hard deadline: **16s** to avoid unkillable Python worker-thread timeouts).
3. **Exact Reproducibility (`harness repro`):** Identical inputs and conversation turns must produce byte-for-byte identical JSON outputs for `start`, `suggest`, `record`, `notes`, `report`, and `rank`. Never leak temp directory paths, wall-clock timestamps, RNG, or unsorted directory walks into prompts or outputs.
4. **Strict Harness Compatibility (Exit Code 0, 0 Warnings):**
   - Class methods execute on a single harness worker thread (`harness-copilot`), not the constructor thread; open thread-affine resources in `start()`/`rank()`, never `__init__()`.
   - Return only JSON-safe primitives (`dict`, `list`, `str`, strict `int` not `bool`, finite `float`, `bool`, `None`), max nesting < 100.
   - Omit optional keys (`suggest.area`, `suggest.project`, `suggest.evidence`, `record.evidence`, `build.quote`) rather than setting them to `null`.
   - `one_line` text fields (`suggest.question`, `suggest.reason`, `rank.ranking[].reason`) must contain no `\n` or `\r`.
5. **Conservative Asymmetry:** False accusations of genuine authors penalize more than missed cheaters. When evidence is thin, mixed, or 0 turns were recorded, return `Inconclusive` (and `level: null`).
6. **Human-Only Documents:** `RESEARCH.md` and `SOLUTION.md` are strictly written by the human candidate only. No AI drafting, editing, or generation of those two files. Optional architecture/latency documentation lives under `doc/`.
7. **Generalization:** The 6 sample candidates are for development and testing only. Zero candidate-specific or repo-name-specific logic is permitted.

---

## 2. Architecture Overview ("Best of All Worlds")

Attest combines **zero-VRAM deterministic Python forensics** with a **compact, grammar-constrained local GGUF LLM (`llama-cpp-python`)** and **on-demand code-aware BM25 retrieval**.

```text
attest/
├── src/attest/
│   ├── copilot.py          # 7-method harness adapter (start/suggest/asked/record/notes/report/rank)
│   ├── config.py           # Pinned model tiers, token/time budgets, deterministic seeds
│   ├── schemas.py          # Pydantic models mirroring harness JSON schemas
│   ├── forensics/
│   │   ├── git_forensics.py    # Commit cadence, bulk-dump ratio, multi-author blame, attribution diffs
│   │   ├── code_indexer.py     # tree-sitter / AST symbol tables, TODO/stub scan, manifest/dep check
│   │   ├── build_parser.py     # build.log & run_output.txt parsing, test counts, exit-code diagnosis
│   │   ├── doc_parser.py       # JD requirement parser + Resume project/claim parser + PII redactor
│   │   └── injection_guard.py  # Deterministic prompt-injection & hidden-unicode detector
│   ├── evidence.py         # Evidence Vault ([E1]..[En]) + exact harness-mirroring pre-validator
│   ├── retriever.py        # Code-aware BM25/TF-IDF (<50ms on-demand retrieval for off-script turns)
│   ├── llm/
│   │   ├── base.py         # Abstract LocalLLM interface (complete_json with GBNF schema)
│   │   ├── llama_cpp.py    # llama-cpp-python GGUF Q4_K_M runtime (temp=0, seed=42, GBNF)
│   │   └── mock.py         # Zero-VRAM deterministic MockLLM for fast local dev & CI
│   ├── interview/
│   │   ├── planner.py      # Brief generation, claim verification, project ranking, 4-area plan
│   │   ├── state_machine.py# Adaptive 4-area / 4-level tracker, human-override handler, ai_only stop
│   │   ├── evaluator.py    # Substance-only answer grading + anti-injection fencing
│   │   ├── reporter.py     # Conservative verdict engine, skill levels, declared heuristics
│   │   └── ranker.py       # Standalone deterministic N-way evidence ranker
│   └── telemetry.py        # Latency, peak RAM (resource.getrusage), and peak VRAM logging
├── notebooks/
│   └── kaggle_submission.ipynb # Pinned setup + offline run(AttestCopilot())
├── tests/
│   ├── unit/               # Isolated tests per module
│   ├── personas/           # 6 scripted candidate personas + adversarial/fairness/repro suites
│   └── benchmark.py        # End-to-end latency, RAM, and VRAM profiler
├── doc/                    # Optional architecture notes & latency report
├── docs/superpowers/       # Design specs & implementation plans
└── pyproject.toml          # Pinned uv dependencies
```

---

## 3. Local Model & Runtime Design

| Profile | Runtime | Pinned Model | VRAM / RAM | Speed | Use Case |
|---|---|---|---|---|---|
| **Kaggle Primary** | `llama-cpp-python` (prebuilt CUDA wheel, no `torch`) | `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M`, ~4.7 GB) | ~5.8 GB VRAM / ~1.2 GB RAM | ~28–38 tok/s (T4) | Default submission: deep multi-language code reasoning, zero `qwen2` wheel risk |
| **Kaggle Ultra-Fast** *(benchmarkable alt)* | `llama-cpp-python` | `Qwen/Qwen2.5-Coder-3B-Instruct-GGUF` (`Q4_K_M`, ~1.9 GB) | ~2.8 GB VRAM / ~1.0 GB RAM | ~55–70 tok/s (T4) | Efficiency-max candidate benchmarked in Phase 7 via 1-line config switch |
| **Laptop Local LLM** | `llama-cpp-python` | `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` (`Q4_K_M`, ~1.0 GB) | ~1.6 GB VRAM / ~0.7 GB RAM | ~60–80 tok/s (RTX 2050) | Real local LLM testing on 4 GB VRAM / 8 GB RAM laptop |
| **Laptop Fast Dev / CI** | Pure Python (`MockLLM`) | None | 0 VRAM / <50 MB RAM | <2s full run | Rapid daily unit tests, schema checks, and `harness repro` |

### Strict Determinism & Budget Guardrails
- `Llama(n_gpu_layers=-1, n_ctx=8192, n_batch=512, seed=42, flash_attn=False, type_k=8, type_v=8)`
- Call `llm.reset()` before each generation; lock samplers: `temperature=0.0, top_k=1, top_p=1.0, min_p=0.0, repeat_penalty=1.0, seed=42`.
- Pre-compile GBNF grammars (`LlamaGrammar.from_json_schema(...)`) once in `start()`.
- Cap `max_tokens` strictly per call (`suggest` ≤ 220, `record` ≤ 260, `report` ≤ 350) with an internal 16s wall-clock guard and deterministic Python fallback if budget nears expiry.

---

## 4. Forensics, Security, Fairness & Evidence Vault

### 4.1 Deterministic Forensics Engine (0 VRAM)
- **`git_forensics.py`:** Runs `git -c safe.directory=* -C <repo>` (no shell) to inspect `main`: commit count, commit timestamps/span, single-commit LOC concentration, per-author commit & LOC shares (`git shortlog`, `git log --numstat`, `git blame`), revert/bugfix commits, and diffs that delete copyright/attribution headers.
- **`code_indexer.py`:** Uses `tree-sitter` / `tree-sitter-language-pack` (with stdlib `ast` and regex fallbacks) to index functions, classes, routes, imports, manifests (`package.json`, `pyproject.toml`, `LICENSE`, `Dockerfile`), test files, unchecked `[ ]` README TODOs, and stub markers.
- **`build_parser.py`:** Parses `build_exit_code`, `run_exit_code`, `build.log`, and `run_output.txt`. Diagnoses common failure causes (e.g., `.gitignore` hiding source files, missing headers/deps) rather than equating build failures with fraud, and extracts test counts/pass-fail totals even when `status == "success"`.
- **`doc_parser.py`:**
  - **JD parser:** Splits Markdown by `^#{1,3}\s+`, isolates `## Requirements` (stopping at the next `##` heading so perks/metadata aren't misread), unfolds multi-line indented bullets, and separates `must_have` vs. `nice_to_have` requirements verbatim.
  - **Resume parser + PII redactor:** Extracts project names, repo links, claims, and technical skills. Strips name, gender, email, city/state, college/school, and CGPA/grades before any LLM call; passes candidate name/handle *only* to the isolated git authorship-matching helper.
- **`injection_guard.py`:** Scans READMEs, comments, commit messages, resumes, and live candidate answers for prompt-injection phrases and zero-width Unicode tricks. Records hits as structured heuristics/evidence rather than obeying them.

### 4.2 Evidence Vault (`[E1]..[En]`)
Every claim, statement, note, verdict, and level is hydrated from verified vault entries pre-checked against exact `harness/validate.py` rules:
- `code`: file verified on branch `main` (`git ls-tree -z main`), mode `100644`/`100755`, raw `b"\n"` byte line splitting (popping trailing `b""`), non-empty file, `1 <= start_line <= end_line <= line_count`.
- `commit`: full 40-char lowercase hex SHA verified as ancestor of `main`.
- `build` / `resume` / `job_description` / `answer`: exact case-sensitive substring match after ASCII `[ \t\r\n]+` whitespace normalization (never citing an empty `""` answer).
- LLM prompts expose only `[E#]` IDs + `<untrusted_data>` fenced excerpts; Python hydrates and validates every returned ID and enforces repo+conversation evidence pairing whenever turns exist.

---

## 5. Adaptive Interview State Machine, Verdicts & Ranking

### 5.1 Interview Flow (`start` → `suggest` → `asked` → `record` → `notes`)
- **`start()`:** Runs deterministic forensics, matches resume projects to repos (enforcing exact `build_status` parity and unique repo mapping), verifies resume claims (`verified` / `contradicted` / `unverifiable`), ranks projects by JD relevance, and builds a 4-area interview plan (`ownership`, `understanding`, `design_reasoning`, `job_fit`) within the 10-question limit.
- **`suggest()`:** Picks the highest-priority uncovered `(project, area, target_level)` or unresolved anomaly and generates one concise, one-line, code-specific question (targeting invariants, bugfix/revert commits, build errors, multi-author boundaries, or constraint extensions that an LLM/README skimmer cannot answer). In `ai_only` mode, returns `question: null` once stopping criteria are satisfied.
- **`asked(question)`:** Records the *actual* question asked. If the interviewer deviated from the suggestion, `retriever.py` fetches top-K matching `[E#]` snippets in `<50ms` so grading aligns with the real question.
- **`record(candidate_answer)`:** Evaluates technical accuracy against the actual question and retrieved `[E#]` code facts—explicitly ignoring English fluency, nervousness, or brevity. Updates `notes` (`verified`, `contradicted`, `unclear`), advances or probes deeper, and returns `{assessment, follow_up, evidence}`.

### 5.2 Conservative Verdicts & Declared Heuristics (`report()`)
- **0-Turn Rule:** If 0 turns were recorded, return `verdict: "Inconclusive"` overall and per project, and `level: null` for all skills and `job_fit` (0 errors, 0 warnings).
- **Verdict Aggregation:**
  - `Not Author` requires **both** a verified hard forensic contradiction (plagiarism/attribution removal, bulk dump without authorship knowledge, severe multi-author credit inflation, or fabricated stack) **and** corroborating interview failure to explain the claimed code.
  - `Author` requires verified conversation demonstrations of real code/design ownership without unresolved severe authorship fraud.
  - `Inconclusive` is returned whenever evidence is insufficient, mixed, or unprobed.
- **Declared Heuristics (`report.heuristics[]`):** Every numeric threshold (`single_commit_loc_ratio`, `candidate_commit_share`, `third_party_attribution_hits`, `prompt_injection_hits`, `ai_only_min_turns`) is emitted with `{name, raw_value, threshold, verdict, source}` and calibrated via Phase 6 persona experiments.

### 5.3 Standalone Deterministic Ranker (`rank()`)
Runs with zero LLM calls and zero `start()` state:
1. Primary tier: `Author` > `Inconclusive` > `Not Author` (never treating `Inconclusive` as `Not Author`, and stating in the one-line `reason` where uncertainty affects placement).
2. Secondary score: weighted average of verified `job_fit` levels (must-have requirements weighted higher than nice-to-have).
3. Tie-breakers: verified core skill levels (`ownership`, `understanding`, `design_reasoning`), then candidate ID.

---

## 6. Phased Implementation Roadmap & Verification

1. **Phase 1 — Foundation & Harness Skeleton:** Repo setup (`uv`), `schemas.py`, `MockLLM` + `llama-cpp-python` adapter, Exit Code 0 minimal `AttestCopilot`.
2. **Phase 2 — Deterministic Forensics & Evidence Vault:** `git_forensics.py`, `code_indexer.py`, `build_parser.py`, `doc_parser.py` (with PII scrubber), `injection_guard.py`, `evidence.py`, `retriever.py` — tested live on all 6 sample candidates.
3. **Phase 3 — Preparation (`start`) & Claim Verification:** Project matching, claim checking, JD relevance ranking, brief + 4-area interview plan.
4. **Phase 4 — Adaptive Interview Loop (`suggest`, `asked`, `record`, `notes`):** State machine, anti-AI-cheating questions, human override adaptation, `ai_only` stopping rule, anti-injection grading.
5. **Phase 5 — Reporting (`report`) & Ranking (`rank`):** Conservative verdict engine, skill levels, declared heuristics, standalone deterministic ranker.
6. **Phase 6 — Adversarial, Fairness & Reproducibility Suite:** 6 scripted personas, `harness repro` bit-for-bit verification, Fairness A/B swap tests, heuristic threshold calibration.
7. **Phase 7 — Kaggle T4 Packaging & Profiling:** Thin offline `kaggle_submission.ipynb`, 7B vs. 3B/4B Efficiency benchmark on T4, formal Latency/RAM/VRAM report. *(Optional Phase 8: +10pt Bonus internet sourcing pipeline if requested.)*
