# HGRL Cloud Orchestration — Reference Implementation

This repository accompanies the book chapter *"Human-Guided Reinforcement
Learning for Cloud Orchestration."* It provides a lightweight, runnable
reference implementation of the auto-scaling case study described in
Section 6.4, for readers who want to reproduce the general methodology
and run their own experiments.

## Important note on results

**The illustrative figures reported in Section 6.4 of the chapter
(e.g., 98% SLA compliance, 22% latency reduction) are representative
values synthesized from patterns reported across the broader HGRL
literature cited in the chapter — they are not the output of this
specific codebase.**

This code is provided so readers can run their *own* experiments and
obtain their *own* results, which will vary depending on:
- the reward function weighting you choose (SLA penalty vs. cost
  penalty vs. stability penalty),
- training duration and PPO hyperparameters,
- the workload trace parameters (spike frequency/magnitude, seed),
- random seeds used for training and evaluation.

We encourage users to treat this as a starting point for their own
investigation rather than a tool for regenerating the chapter's
illustrative numbers.

## What's included

```
env/
  k8s_autoscale_env.py     Gym-style simulation of Kubernetes pod
                            auto-scaling (state: CPU/mem utilization,
                            latency, cost; actions: scale down/hold/up)

scripts/
  generate_workload.py     Synthetic 30-day workload trace generator
                            (daily/weekly seasonality + promotional spikes)
  heuristic_policy.py       Threshold-based auto-scaling baseline
  manual_scheduler.py       Periodic, reactive "manual operator" baseline
  train_ppo.py              Trains RL-only and HGRL PPO agents
  evaluate.py               Evaluates all 4 policies across multiple
                            seeds, with paired t-tests

data/
  workload_trace.json       Pre-generated example trace (seed=42)

results/                    Example output from one run (your own run
                            will produce different numbers — see above)
```

## Human-guidance mechanisms implemented

Consistent with Section 5.1 of the chapter, two guidance hooks are
implemented in `KubernetesAutoScalingEnv`:

- **Reward shaping** (`human_guidance={"reward_shaping": True}`):
  adds a bonus for proactively scaling up before a latency violation,
  and a small penalty for holding while near capacity.
- **Safety intervention** (`human_guidance={"safety_intervention": True}`):
  vetoes an unsafe downscale action when projected near-future load is
  high, standing in for a human operator's override
  (formalized as π(a|s) = 0 for a ∈ A_unsafe in Section 5.1).

Preference-based comparison (Section 5.1's "Preference modeling") is
not implemented in this minimal reference version; it is noted as an
extension point for future work.

## Quickstart

```bash
pip install gymnasium numpy stable-baselines3 pandas scipy

cd scripts
python generate_workload.py --days 30 --seed 42 --out ../data/workload_trace.json
python train_ppo.py        # trains rlonly and hgrl agents, ~5-10 min on CPU
python evaluate.py          # runs 10-seed evaluation, prints summary table
```

Output: `results/evaluation_summary.csv`, `results/evaluation_results.json`,
`results/ttest_results.json`.

## Limitations

This is a simplified simulation, not a connection to a live Kubernetes
cluster. Latency/cost dynamics are modeled with simple closed-form
approximations rather than measured from a real system. It is intended
as a pedagogical and methodological reference, not a production
benchmark.

## Citation

If you use this code, please cite the accompanying book chapter:
[citation to be added by author upon publication]

## License

MIT License (or author's preferred license — to be specified).
