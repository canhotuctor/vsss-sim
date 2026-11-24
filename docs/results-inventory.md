# Results inventory (experiment 27 and ITAndroids evaluations)

Snapshot of what exists locally in `partial-results/` on 2026-11-09, which question each piece of it answers,
and what is missing. The thesis (`../tg_ITA`, Chapter 6) is generated from these files by
`tg_ITA/scripts/make_results.py`.

## 1. The four main experiments

| Name | Lineages | Gens | rho | Opponent scheme | Referee | Symmetry aug. | Eval interval | Seeds | Cost per lineage |
|---|---|---|---|---|---|---|---|---|---|
| `experiment27_replay0_l00..02` | 3 | 3000 | 0 | promotion (threshold 0.6) | `full` | none | every gen | 2700.. | 2.8 h, 3.9e4 env-steps/s |
| `experiment27_replay25_l00..07` | 8 | 3000 | 0.25 | promotion | `full` | none | every gen | 5700.. | 2.1 h, 5.1e4 env-steps/s |
| `experiment27_long_symfull` | 1 | 10000 | 0.25 | promotion | `simplified` | sampled, 24-element group | 10 gens | 2710 | 5.1 h, 7.2e4 env-steps/s |
| `experiment27_long_randhist` | 1 | 10000 | 0.25 | random history (uniform over snapshots) | `simplified` | sampled, 24-element group | n/a | 2711 | 8.0 h, 4.5e4 env-steps/s |

Common: `brandao_shared`, Brandao reward, random init, 10 Hz, 6 sub-steps, 1024 envs, 128-step rollouts,
100-step episodes ending at the first goal, PPO hyperparameters identical, kinematic drive.
The 3000-generation runs are the curriculum ablation (11 lineages, unbalanced 3 vs 8). The 10000-generation
runs are a pair that differs only in opponent selection (and seed).

**Config mismatch (resolved 2026-11-09: the saved run configs are the correct ones; the repo files `configs/experiments/experiment27_replay{0,25}.json` do not match what ran).** The configuration saved inside the 3000-generation runs
(`partial-results/experiments/*/config.json`, `partial-results/configs/*.json`) records
`mirror_augmentation: false`, `referee_mode: "full"` and no `symmetry_augmentation`. The repo files
`configs/experiments/experiment27_replay0.json` / `_replay25.json` (commit `e37569d`) say
`mirror_augmentation: true`, `referee_mode: "simplified"`. The thesis was written from the saved run
configs (the 3000-generation runs used neither augmentation nor the simplified referee). If the saved
configs are wrong, the thesis text in Chapters 4, 5 and 6 and Table 6.1 has to change back.

**Re-evaluation (2026-11-23): the thesis now uses `partial-results/itandroids-fair/`.** Same policies, generations,
match counts and seeds as the older `itandroids*/` folders, but (a) the ITAndroids wheel commands are converted so the
simulated robot realizes the agent's intended linear *and* angular velocity (`ITAndroidsPool(match_geometry=True)`;
the agent assumes 20 mm wheels 80 mm apart, the simulated robot has 26 mm / 53 mm, and the old radius-only conversion
made it turn ~1.5x too fast), and (b) the learned policy observes the exact state (`--no-policy-noise`, default), as
ITAndroids does. Main changes: long runs final 70W/23D/35L (+0.95) promotion and 93W/17D/18L (+1.99) random history;
short runs pooled -4.00 (rho=0) and -4.44 (rho=0.25); curriculum difference -0.44 [-1.90, +1.01], p = 0.69.
The numbers in section 3 below are from the older folders.

**Forgetting / generalization test (2026-11-23):** `partial-results/history-cross/long_runs_g0-9000_m64.json`
(`scripts/eval_history_cross.py`): final policy of each long run vs snapshots 0, 1000, ..., 9000 of its own run and of
the other run, 64 matches each (2560 matches, ~9 min on CPU). No forgetting in either run; the final promotion policy
beats every random-history snapshot (97% wins), while the final random-history policy loses to promotion snapshots
6000/7000/9000 (-0.7/-1.9/-1.5). Plotted by `tg_ITA/scripts/make_results.py` as `Cap6/figs/history_cross.pdf`.

## 2. What data exists for each experiment

| Data | replay0 | replay25 | long_symfull | long_randhist |
|---|---|---|---|---|
| Config | yes | yes | yes + `run_manifest.json` | yes + `run_manifest.json` |
| Training metrics (`metrics.jsonl.gz`) | yes (`small_replay0.tgz`) | yes (`small_replay25.tgz`, from branch `data/exp27-laptop`) | yes | yes |
| Performance log | yes (`small_replay0.tgz`) | yes (`small_replay25.tgz`) | yes | yes |
| Snapshots (every 50 gens + promotions) | yes (130 each) | yes | yes (410 files) | yes |
| Training-time evaluation vs stationary / random / history (final gen) | yes | yes | **no** | **no** |
| ITAndroids, final policy, 60 Hz, 128 matches | yes (run on 2026-11-09) | yes | yes | yes |
| ITAndroids, snapshots along training, 60 Hz, 64 matches | 5 per lineage | 4-6 per lineage | 15 gens | 20 gens |
| Replays (gif/mp4) | l00-l02 | none | g10000, 3 seeds | g10000 not found |

ITAndroids evaluation outputs: `itandroids/` (final), `itandroids-snapshots/` (3000-gen runs),
`itandroids-long/` (symfull), `itandroids-randhist/`, `itandroids-diagnostic/` (agent rate and wheel-geometry diagnostic).
`itandroids/experiment27_replay0_l0?_g3000_seed0.json` (no `agent60hz` in the name) are the old 10 Hz-agent
evaluations (128/128 wins): they are an artefact of running ITAndroids at the policy rate and are not used.
Pilots not used in the thesis: `outputs/experiments/experiment28_ab_*` (100 generations, three augmentation variants),
`experiment26_*` (23 generations, CPU smoke runs).

## 3. Results in one paragraph each

- **ITAndroids at 60 Hz is strong, at 10 Hz it is crippled.** Same three replay0 final policies: 96/96 wins at 10 Hz, 0/96 at 60 Hz.
- **3000 generations are not enough to beat ITAndroids.** All 11 final policies lose: pooled goal difference -5.95 (rho=0) and -7.05 (rho=0.25) per match; individual lineages from -4.6 to -11.9.
- **Curriculum: null.** rho=0.25 minus rho=0: -1.10 goals/match, bootstrap 95% [-3.08, +0.78], exact permutation p = 0.54 (3 vs 8 lineages). First promotion at generation 700 (rho=0) vs 814 (rho=0.25).
- **10000 generations beat it.** Parity at about generation 3500 in both runs. Final 128 matches: promotion 93W/24D/11L (+1.83 [1.51, 2.16]); random history 88W/19D/21L (+1.61 [1.27, 1.96]). Best random-history checkpoint +2.80 at generation 8500.
- **Promotion stalls.** Promotions at 500, 970, 1610, 2140, 3670; never again (max delta 0.54 < 0.6, mean 0.21 after generation 4000).
- **Non-monotonic.** Promotion run collapses around generation 8000 (-3.05 vs ITAndroids, 6W/55L of 64): training KL spike at 7500-7800, goals conceded per env double in 7800-8100; recovered by 9000. Random history dips at 6000 (+0.4).
- **Late improvement is defensive.** Promotion run: goals scored 6.6 -> 3.2, conceded 6.1 -> 1.4 between generation 3670 and 10000.
- **Cost.** 1.3e9 env steps (3.9e9 agent transitions) in 5.1 h (promotion) or 8.0 h (random history).

## 4. Research questions and what answers them

| Question | Evidence | Status |
|---|---|---|
| Q1 feasibility of large-scale training on one GPU | performance logs of all runs | answered (caveat: simpler physics; pure-physics throughput table needs the GPU benchmark) |
| Q2 does shared-policy PPO self-play learn to beat a classical strategy | long runs vs ITAndroids | yes after ~3500 gens; one lineage each |
| Q3 does the return-based curriculum help | short pair, 3 vs 8 lineages | not shown (underpowered) |
| Q4 promoted opponent vs random history | long pair | similar final strength, no stat. claim (n=1) |
| Q5 progress beyond 3000 gens, monotonic? | long runs | progress to ~4000, then plateau vs ITAndroids; collapse near 8000 |
| Q6 is the ITAndroids reference sound | diagnostic | rate-dependent; use 60 Hz |
| not answered: effect of symmetry augmentation, sim-to-real, quantified role differentiation | | no clean pair of runs / not attempted |

## 5. Gaps that could still be filled without more training

1. **Hardware**: replay0 on a desktop with a GTX 1080 Ti; all other runs on a laptop (Ryzen 7 5800H, RTX 3060 Laptop 6 GB, driver 580.178.04, JAX 0.6.2, Flax 0.10.7, Optax 0.2.8). Desktop driver/library versions still unknown.
2. ~~Pure-physics throughput table~~: done on the laptop (`scripts/perf_bench.py`); only the N=1024 full-generation cell exists (training used that batch size only).
3. **Head-to-head replay0 vs replay25 final policies** (24 cross pairs): needs a policy-vs-policy runner across lineages (not implemented; the training-time evaluator only plays a lineage against its own history).
4. **Stationary / random / history evaluation of the long runs** (exists for the short runs only): `scripts/evaluate_jax.py`.
5. **Behaviour figure**: not in the thesis. A position heat-map analysis was tried (`scripts/eval_vs_itandroids.py --record-positions`, `tg_ITA/scripts/make_behaviour.py`, data in `partial-results/positions/`) and left out by the author; the four-step behaviour list stays the author's reading of replays (`renders/`).
6. ~~replay25 training metrics and wall-clock~~: done (2026-11-09, `small_replay25.tgz`).
7. **Checkpoint selection**: ITAndroids curves show peaks away from the final generation (random history: 8500); an evaluation at every 500 generations of the 10k runs with more matches would pick a defensible checkpoint.
