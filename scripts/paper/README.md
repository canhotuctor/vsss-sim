# CROS paper experiments (RTX 5080 run)

Two experiment groups, all on the same GPU so the comparisons have no hardware confound.

| Group | Configs | Lineages | Generations | What it answers |
|---|---|---|---|---|
| Curriculum | `paper_curr_rho0`, `paper_curr_rho25`, `paper_curr_rho25_random` | 8 each | 3000 | Does the return-based curriculum help, and does its score carry information? (`random` keeps replay at ρ=0.25 but with i.i.d. uniform scores) |
| Long runs | `paper_long_promotion`, `paper_long_randhist` | 4 each | 10000 | Repeat the long runs to get spread across seeds for strength, time to parity, collapse and the scheme comparison |

The configs copy the saved TG configs (`experiment27_replay25_l00`, `experiment27_long_symfull`,
`experiment27_long_randhist`) and change only the name, lineage count, seed, output root and,
for the control, `curriculum_score`. Conditions within a group share base seed and wave width,
so lineage *i* starts from the same seed in every condition (paired design).

`num_envs_per_lineage` stays 1024: changing it changes the PPO batch and therefore the
algorithm. The GPU is filled by batching more independent lineages in one process instead;
`probe_gpu_throughput.py` finds the width with the highest total env-steps/s.

## Setup (once, on the training machine)

```bash
git fetch origin && git switch paper/cros-experiments
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[jax-rl,cuda]'   # RTX 50xx needs a recent jax (0.5+)
python scripts/check_gpu.py
```

## Train

```bash
source .venv/bin/activate
scripts/paper/run_paper_experiments.sh            # curriculum, then long runs (detached)
tail -f outputs/experiments/paper_driver.log
```

`scripts/paper/run_paper_experiments.sh curriculum` or `... long` runs one group. Rerunning
skips finished waves and restarts unfinished ones. To only see what the GPU handles:
`python scripts/paper/probe_gpu_throughput.py --xp paper_curr_rho25 paper_long_randhist`.

## Evaluate (needs `vss_fast` built in the itandroids-vss checkout)

```bash
python scripts/paper/eval_paper_experiments.py --vss-root ../itandroids-vss
```

Results go to `partial-results/paper-5080/evals/`; each step skips files that already exist.

## Save

```bash
python scripts/pack_runs.py --pattern 'paper_*' --out packed_paper
mkdir -p partial-results/paper-5080 && cp -r packed_paper/small partial-results/paper-5080/runs
cp outputs/experiments/_probe/*.json outputs/experiments/paper_driver.log partial-results/paper-5080/
git add partial-results/paper-5080 && git commit -m "results: paper 5080 runs and evaluations" && git push
```

`packed_paper/snapshots/*.tgz` hold the trained policies (about 90 MB per run): copy them off
the machine (external disk or `scp`), not into git. Extract one inside `outputs/experiments/`
to render or re-evaluate it.
