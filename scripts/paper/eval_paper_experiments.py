#!/usr/bin/env python3
"""Evaluate every finished paper run and write JSON results under one folder.

Runs (each step skips outputs that already exist, so it can be stopped and resumed):
  curriculum (paper_curr_*):
    A. every lineage vs the competition strategy along training (64 matches per
       snapshot every 500 generations, 128 at the final one);
    B. round-robin head-to-head between the final policies of all curriculum lineages.
  long runs (paper_long_*):
    C. every lineage vs the competition strategy every 1000 generations (64; 128 final);
    D. every lineage's final policy vs the 8 strategy configurations (128 each);
    E. final policies vs snapshots 0..9000 of every long lineage (cross-play).

The classical opponent always decides at 60 Hz with matching geometry and no
observation noise (eval_vs_itandroids.py defaults).

    python scripts/paper/eval_paper_experiments.py --vss-root ../itandroids-vss
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "scripts" / "eval_vs_itandroids.py"
CROSS = REPO / "scripts" / "eval_history_cross.py"
REFERENCE = "EXTREME_OFFENSIVE"
STRATEGIES = ["EXTREME_OFFENSIVE", "OFFENSIVE", "ULTRA_OFFENSIVE", "EXTREME",
              "THREE_ATTACKERS", "INTERMEDIATE", "SUPER_DEFENSE", "PARK_THE_BUS"]


def finished_runs(root: Path, prefix: str) -> list[Path]:
    runs = []
    for run in sorted(p for p in root.glob(f"{prefix}*") if p.is_dir() and (p / "config.json").is_file()):
        cfg = json.loads((run / "config.json").read_text())
        final = int(cfg.get("generation_offset", 0)) + int(cfg["num_generations"])
        if all((run / f"lineage_{i:03d}" / "snapshots" / f"generation_{final:08d}.json").is_file()
               for i in range(int(cfg["num_lineages"]))):
            runs.append(run)
        else:
            print(f"skip (unfinished): {run.name}")
    return runs


def result_name(cfg: dict, lineage: int, generation: int) -> str:
    run = cfg["experiment_name"] + (f"_l{lineage:02d}" if int(cfg["num_lineages"]) > 1 else "")
    return f"{run}_g{generation}_agent{round(float(cfg['control_rate_hz']) * 6)}hz_seed0.json"


def vs_classical(run: Path, generations: list[int], final: int, strategy: str, out: Path, args) -> None:
    cfg = json.loads((run / "config.json").read_text())
    for lineage in range(int(cfg["num_lineages"])):
        for generation in generations:
            if (out / result_name(cfg, lineage, generation)).exists():
                continue
            matches = 128 if generation == final else 64
            print(f"-- {run.name} l{lineage} g{generation} vs {strategy} ({matches})", flush=True)
            subprocess.run([sys.executable, str(EVAL), "--xp", str(run / "config.json"),
                            "--lineage", str(lineage), "--generation", str(generation),
                            "--matches", str(matches), "--num-envs", str(args.num_envs),
                            "--vss-root", args.vss_root, "--strategy", strategy,
                            "--out-dir", str(out)], check=True, cwd=REPO)


def cross(runs: list[Path], generations: list[int], target: Path) -> None:
    if target.exists() or not runs:
        return
    print(f"-- cross-play {target.name}", flush=True)
    subprocess.run([sys.executable, str(CROSS), "--xp", *[str(r / "config.json") for r in runs],
                    "--generations", *map(str, generations), "--matches", "64", "--out", str(target)],
                   check=True, cwd=REPO)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vss-root", required=True, help="Path to the itandroids-vss checkout (vss_fast built).")
    parser.add_argument("--root", default=str(REPO / "outputs" / "experiments"))
    parser.add_argument("--out", default=str(REPO / "partial-results" / "paper-5080" / "evals"))
    parser.add_argument("--num-envs", type=int, default=min(64, os.cpu_count() or 8),
                        help="Parallel matches (one classical-agent process each).")
    parser.add_argument("--only", nargs="+", choices=list("ABCDE"), default=list("ABCDE"))
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.out)

    curriculum = finished_runs(root, "paper_curr_")
    long_runs = finished_runs(root, "paper_long_")
    if "A" in args.only:
        for run in curriculum:
            vs_classical(run, list(range(500, 3001, 500)), 3000, REFERENCE, out / "curriculum_vs_reference", args)
    if "B" in args.only:
        cross(curriculum, [3000], out / "curriculum_head_to_head_g3000.json")
    if "C" in args.only:
        for run in long_runs:
            vs_classical(run, list(range(0, 10001, 1000)), 10000, REFERENCE, out / "long_vs_reference", args)
    if "D" in args.only:
        for strategy in STRATEGIES:
            for run in long_runs:
                vs_classical(run, [10000], 10000, strategy, out / "long_vs_strategies" / strategy, args)
    if "E" in args.only:
        cross(long_runs, list(range(0, 9001, 1000)), out / "long_cross_play.json")
    print("== evaluation done ==")


if __name__ == "__main__":
    main()
