from __future__ import annotations

"""End-to-end latency, RAM, and VRAM profiler across all 6 sample candidates + 6-way ranking."""

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = ROOT / "starter-kit"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from harness import rank as harness_rank  # noqa: E402
from harness import run as harness_run  # noqa: E402

from litmus.config import LitmusConfig  # noqa: E402
from litmus.copilot import LitmusCopilot  # noqa: E402
from litmus.telemetry import get_gpu_vram_used_mb, get_peak_ram_mb  # noqa: E402


def run_benchmark() -> dict:
    cfg = LitmusConfig.from_env()
    script_path = KIT_DIR / "examples" / "scripts" / "demo_script.json"
    shared_jd = KIT_DIR / "ranking" / "job_description.md"
    candidates = sorted((KIT_DIR / "candidates").glob("candidate_*"))

    rows: list[dict] = []
    run_dirs: list[str] = []
    peak_ram = get_peak_ram_mb()
    peak_vram = get_gpu_vram_used_mb()

    with tempfile.TemporaryDirectory(prefix="litmus_bench_") as td:
        work = Path(td)
        for cdir in candidates:
            cid = cdir.name
            out_dir = work / f"run_{cid}"
            res = harness_run(
                LitmusCopilot(config=cfg),
                candidate=str(cdir),
                script=str(script_path),
                out_dir=str(out_dir),
                mode="copilot",
                job_description=str(shared_jd),
            )
            lat = json.loads((out_dir / "latency.json").read_text(encoding="utf-8"))
            methods = lat.get("methods", {})
            rows.append(
                {
                    "candidate": cid,
                    "exit_code": res.exit_code,
                    "problems": len(res.problems),
                    "warnings": len(res.warnings),
                    "start_s": round(float(lat.get("start_seconds", 0.0)), 4),
                    "suggest_max_s": round(float(methods.get("suggest", {}).get("max_seconds", 0.0)), 4),
                    "record_max_s": round(float(methods.get("record", {}).get("max_seconds", 0.0)), 4),
                    "report_s": round(float(methods.get("report", {}).get("max_seconds", 0.0)), 4),
                }
            )
            run_dirs.append(str(out_dir))
            peak_ram = max(peak_ram, get_peak_ram_mb())
            peak_vram = max(peak_vram, get_gpu_vram_used_mb())

        # Measure 6-way standalone ranking latency
        rank_out = work / "rank_all_6"
        t0 = time.monotonic()
        rank_res = harness_rank(LitmusCopilot(config=cfg), run_dirs, out_dir=str(rank_out))
        rank_seconds = round(time.monotonic() - t0, 4)
        peak_ram = max(peak_ram, get_peak_ram_mb())
        peak_vram = max(peak_vram, get_gpu_vram_used_mb())

    summary = {
        "model_tier": cfg.model_tier,
        "enable_prefix_cache": cfg.enable_prefix_cache,
        "candidates": rows,
        "mean_start_s": round(sum(r["start_s"] for r in rows) / len(rows), 4),
        "max_start_s": round(max(r["start_s"] for r in rows), 4),
        "max_suggest_s": round(max(r["suggest_max_s"] for r in rows), 4),
        "max_record_s": round(max(r["record_max_s"] for r in rows), 4),
        "max_report_s": round(max(r["report_s"] for r in rows), 4),
        "rank_6_candidates_s": rank_seconds,
        "rank_exit_code": rank_res.exit_code,
        "peak_ram_mb": peak_ram,
        "peak_vram_mb": peak_vram,
        "all_zero_exit": all(r["exit_code"] == 0 and r["problems"] == 0 and r["warnings"] == 0 for r in rows)
        and rank_res.exit_code == 0,
    }
    return summary


def main() -> int:
    data = run_benchmark()
    out_path = ROOT / "runs" / "benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print("\n=== LITMUS LATENCY & RESOURCE BENCHMARK ===")
    print(f"Model Tier: {data['model_tier']} | Prefix Cache: {data['enable_prefix_cache']}")
    print(f"{'Candidate':14s} | {'Exit':4s} | {'Warn':4s} | {'start(s)':8s} | {'suggest':8s} | {'record':8s} | {'report':8s}")
    print("-" * 72)
    for r in data["candidates"]:
        print(
            f"{r['candidate']:14s} | {r['exit_code']:4d} | {r['warnings']:4d} | "
            f"{r['start_s']:8.4f} | {r['suggest_max_s']:8.4f} | {r['record_max_s']:8.4f} | {r['report_s']:8.4f}"
        )
    print("-" * 72)
    print(f"Mean / Max start() : {data['mean_start_s']:.4f}s / {data['max_start_s']:.4f}s (limit: 600s)")
    print(f"Max suggest()      : {data['max_suggest_s']:.4f}s (limit: 20s)")
    print(f"Max record()       : {data['max_record_s']:.4f}s (limit: 20s)")
    print(f"Max report()       : {data['max_report_s']:.4f}s (limit: 20s)")
    print(f"6-way rank()       : {data['rank_6_candidates_s']:.4f}s (limit: 600s, exit={data['rank_exit_code']})")
    print(f"Peak System RAM    : {data['peak_ram_mb']:.2f} MiB")
    print(f"Peak GPU VRAM      : {data['peak_vram_mb']:.2f} MiB")
    return 0 if data["all_zero_exit"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
