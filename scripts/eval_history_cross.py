#!/usr/bin/env python3
"""Play the final policy of each run against selected snapshots of every run.

Measures forgetting (a run's final policy against its own earlier snapshots) and
generalization (against the snapshots of another run). The learner is blue and the
snapshot yellow; both use the deterministic mean policy and the first run's
environment settings (referee, control rate, match length).

    JAX_PLATFORMS=cpu python scripts/eval_history_cross.py \
        --xp partial-results/configs/experiment27_long_symfull.json \
             partial-results/configs/experiment27_long_randhist.json \
        --generations 0 1000 2000 3000 4000 5000 6000 7000 8000 9000 \
        --matches 64 --out partial-results/history-cross/long_runs.json

Every lineage of a multi-lineage experiment is a separate run, named ``<experiment>/l<NN>``
(single-lineage experiments keep their plain name).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xp", nargs="+", required=True, help="Experiment configs; every lineage of each is used.")
    parser.add_argument("--generations", nargs="+", type=int, required=True)
    parser.add_argument("--matches", type=int, default=64, help="Matches per (learner, snapshot) pair.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp
    import numpy as np

    from vsss_sim.envs.brandao_observation import OBSERVATION_SIZE
    from vsss_sim.envs.jumanji import VSSJumanjiEnv
    from vsss_sim.rl.evaluate import _evaluate_group
    from vsss_sim.rl.ppo import create_policy_model
    from vsss_sim.rl.self_play import ExperimentConfig, SnapshotArchive

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    experiments = [ExperimentConfig.from_json(Path(p)) for p in args.xp]
    base = experiments[0]
    # One entry per (experiment, lineage).
    configs = [
        (cfg, lineage, cfg.experiment_name if cfg.num_lineages == 1 else f"{cfg.experiment_name}/l{lineage:02d}")
        for cfg in experiments for lineage in range(cfg.num_lineages)
    ]
    for cfg in experiments[1:]:
        for field in ("policy_architecture", "hidden_sizes", "referee_mode", "control_rate_hz",
                      "physics_substeps", "evaluation_seconds", "init_mode"):
            if getattr(cfg, field) != getattr(base, field):
                raise ValueError(f"{cfg.experiment_name}: {field} differs from {base.experiment_name}")
    horizon = int(round(base.evaluation_seconds * base.control_rate_hz))
    env = VSSJumanjiEnv(
        opponent_policy="stationary",
        max_episode_steps=horizon,
        init_mode=base.init_mode,
        terminate_on_goal=False,
        reward_profile=base.reward_profile,
        policy_architecture=base.policy_architecture,
        control_rate_hz=base.control_rate_hz,
        physics_substeps=base.physics_substeps,
        referee_mode=base.referee_mode,
    )
    model = create_policy_model(base.policy_architecture, base.hidden_sizes)
    template = model.init(jax.random.PRNGKey(0), jnp.zeros((OBSERVATION_SIZE,), dtype=jnp.float32))

    def load(entry, generation):
        cfg, lineage, _ = entry
        archive = SnapshotArchive(cfg.output_root, cfg.experiment_name, lineage)
        if generation is None:
            generation = int(archive.list_snapshots()[-1]["generation"])
        params = archive.load(template, generation, expected_hidden_sizes=cfg.hidden_sizes,
                              expected_policy_architecture=cfg.policy_architecture)
        return generation, params

    snapshots = {entry[2]: [load(entry, g) for g in args.generations] for entry in configs}
    records = []
    started = time.time()
    for learner in configs:
        final_generation, final_params = load(learner, None)
        for source in configs:
            opponents, generations = [], []
            for generation, params in snapshots[source[2]]:
                opponents.extend([params] * args.matches)
                generations.extend([generation] * args.matches)
            result = _evaluate_group(
                env, model, final_params, opponents,
                np.zeros(len(opponents), dtype=np.int32), generations,
                seed=args.seed, batch_size=args.batch_size,
            )
            records.append({
                "learner": learner[2],
                "learner_generation": final_generation,
                "opponent_run": source[2],
                "summary": result["summary"],
                "matches": result["matches"],
            })
            print(f"{learner[2]} g{final_generation} vs {source[2]}: "
                  f"{result['summary']} ({time.time() - started:.0f}s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "generations": args.generations,
        "matches_per_snapshot": args.matches,
        "seed": args.seed,
        "referee_mode": base.referee_mode,
        "evaluation_seconds": base.evaluation_seconds,
        "results": records,
    }, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
