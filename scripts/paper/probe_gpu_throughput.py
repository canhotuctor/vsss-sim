#!/usr/bin/env python3
"""Find how many lineages to batch in one training process on this GPU.

For each experiment, runs a few generations with 1, 2, 4, ... lineages in one
process (each lineage keeps the config's num_envs_per_lineage, so the algorithm is
unchanged; only how many independent runs share the GPU changes). Stops at the first
width that fails (out of memory), measures steady-state throughput (first chunk, which
includes compilation, is dropped) and peak GPU memory, and writes the width with the
highest total env-steps/s to <output_root>/_probe/<experiment>.json, which
scripts/paper/run_paper_experiments.sh reads.

    python scripts/paper/probe_gpu_throughput.py --xp paper_curr_rho25 paper_long_randhist
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_in_waves import load_config, run_training  # noqa: E402


class GpuMemory:
    """Polls nvidia-smi and keeps the peak used memory (MiB) while active."""

    def __init__(self) -> None:
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while not self._stop.wait(0.5):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.split()
                self.peak = max(self.peak, max(int(v) for v in out)) if out else self.peak
            except (OSError, ValueError, subprocess.TimeoutExpired):
                return

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)


def measure(config: dict, lineages: int, generations: int, require_gpu: bool = True) -> dict:
    with tempfile.TemporaryDirectory(prefix="vsss-throughput-") as tmp:
        probe = {
            **config,
            "experiment_name": f"probe_{lineages}",
            "num_lineages": lineages,
            "num_generations": generations,
            "snapshot_interval": generations,
            "output_root": str(Path(tmp) / "out"),
            "require_gpu": require_gpu,
        }
        log = Path(tmp) / "probe.log"
        with GpuMemory() as memory:
            code = run_training(probe, Path(tmp) / "cfg", log)
        result = {"lineages": lineages, "ok": code == 0, "peak_gpu_mib": memory.peak,
                  "parallel_envs": lineages * int(config["num_envs_per_lineage"])}
        if code != 0:
            lines = log.read_text(errors="replace").strip().splitlines() if log.exists() else []
            result["error"] = lines[-1][:200] if lines else f"exit {code}"
            return result
        perf = Path(tmp) / "out" / probe["experiment_name"] / "performance.jsonl"
        chunks = [r for r in map(json.loads, perf.read_text().splitlines()) if r.get("event") == "train_chunk"]
        steady = chunks[1:] or chunks
        steps = sum(r["env_steps"] for r in steady)
        seconds = sum(r["seconds"] for r in steady)
        result["env_steps_per_second"] = steps / seconds
        result["per_lineage_steps_per_second"] = steps / seconds / lineages
        result["seconds_per_generation"] = seconds / sum(
            r["generation_end"] - r["generation_start"] + 1 for r in steady)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xp", nargs="+", required=True)
    parser.add_argument("--generations", type=int, default=12, help="Generations per probe run.")
    parser.add_argument("--max-lineages", type=int, help="Largest width to try (default: the config's).")
    parser.add_argument("--cpu-test", action="store_true", help="Allow CPU (only to test this script).")
    parser.add_argument("--force", action="store_true", help="Re-probe even if a result exists.")
    args = parser.parse_args()

    for name in args.xp:
        config, _ = load_config(name)
        target = Path(config["output_root"]) / "_probe" / f"{config['experiment_name']}.json"
        if target.exists() and not args.force:
            print(f"{config['experiment_name']}: already probed ({target}); use --force to redo")
            continue
        total = args.max_lineages or int(config["num_lineages"])
        widths = sorted({w for w in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32) if w <= total} | {total})
        print(f"== {config['experiment_name']}: {config['num_envs_per_lineage']} envs/lineage, "
              f"trying widths {widths} ==", flush=True)
        results = []
        for width in widths:
            r = measure(config, width, args.generations, require_gpu=not args.cpu_test)
            results.append(r)
            if not r["ok"]:
                print(f"  {width:>3} lineages: FAILED ({r.get('error', '')}) peak {r['peak_gpu_mib']} MiB", flush=True)
                break
            print(f"  {width:>3} lineages ({r['parallel_envs']:>6} envs): {r['env_steps_per_second']:>10,.0f} steps/s "
                  f"total, {r['per_lineage_steps_per_second']:>9,.0f}/lineage, "
                  f"{r['seconds_per_generation']:.2f} s/gen, peak {r['peak_gpu_mib']} MiB", flush=True)
        ok = [r for r in results if r["ok"]]
        if not ok:
            raise SystemExit(f"{config['experiment_name']}: even one lineage failed; see the error above")
        best = max(ok, key=lambda r: r["env_steps_per_second"])
        hours = (int(config["num_lineages"]) * int(config["num_generations"]) * int(config["num_envs_per_lineage"])
                 * int(config["rollout_length"]) / best["env_steps_per_second"] / 3600)
        print(f"  -> best width {best['lineages']}; all {config['num_lineages']} lineages x "
              f"{config['num_generations']} generations: about {hours:.1f} h (training only, excludes evaluation pauses)")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"experiment": config["experiment_name"], "best_width": best["lineages"],
                                      "estimated_hours": hours, "probe_generations": args.generations,
                                      "results": results}, indent=2), encoding="utf-8")
        print(f"  wrote {target}")


if __name__ == "__main__":
    main()
