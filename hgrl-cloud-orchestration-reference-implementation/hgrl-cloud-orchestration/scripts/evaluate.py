"""
evaluate.py
-----------
Evaluates four orchestration policies on held-out segments of the
workload trace:
  1. Manual Scheduling      (manual_scheduler.ManualScheduler)
  2. Heuristic Auto-Scaling (heuristic_policy.heuristic_policy)
  3. RL-only PPO            (results/ppo_rlonly_seed0.zip)
  4. HGRL PPO               (results/ppo_hgrl_seed0.zip, with reward
                              shaping + safety intervention active
                              during evaluation as well, since these
                              hooks represent operator-side safeguards
                              that remain active at deployment time,
                              consistent with Section 6.4's "Deploy
                              policy with intermittent human oversight")

Runs N_EVAL_RUNS independent episodes per policy, each starting at a
different (but reproducible) offset into the workload trace, and reports
mean +/- std for each metric, plus a paired t-test comparing HGRL vs
RL-only (matching the statistical-rigor request raised in peer review).

Outputs:
  results/evaluation_results.json  (raw per-run metrics)
  results/evaluation_summary.csv   (aggregated table, used to populate
                                     Table 2 / Section 6.5 of the chapter)
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from stable_baselines3 import PPO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "env"))
from k8s_autoscale_env import KubernetesAutoScalingEnv
from heuristic_policy import heuristic_policy
from manual_scheduler import ManualScheduler

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "workload_trace.json")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

N_EVAL_RUNS = 10
EPISODE_LENGTH = 1440  # one simulated day per evaluation run


def run_episode_with_policy(env, policy_fn, reset_seed):
    obs, info = env.reset(seed=reset_seed)
    util = info["utilization"]
    pods = env.current_pods

    sla_violations = 0
    sla_margins = []
    latencies = []
    costs = []
    utils = []
    pod_counts = []

    done = False
    while not done:
        action = policy_fn(util, pods)
        obs, reward, terminated, truncated, info = env.step(action)
        util = info["utilization"]
        pods = info["pods"]

        latencies.append(info["latency_ms"])
        costs.append(info["cost_per_minute"])
        utils.append(util)
        pod_counts.append(pods)
        if info["sla_violation"]:
            sla_violations += 1
            sla_margins.append(info["sla_violation_margin"])
        done = terminated or truncated

    n_steps = len(latencies)
    return {
        "avg_latency_ms": float(np.mean(latencies)),
        "sla_violations": int(sla_violations),
        "sla_compliance_pct": 100.0 * (1 - sla_violations / n_steps),
        "avg_sla_violation_margin_pct": float(np.mean(sla_margins) * 100) if sla_margins else 0.0,
        "avg_cost_per_minute": float(np.mean(costs)),
        "total_cost": float(np.sum(costs)),
        "avg_resource_utilization_pct": float(np.mean(np.clip(utils, 0, 1)) * 100),
        "avg_pods": float(np.mean(pod_counts)),
        "makespan_proxy_total_latency": float(np.sum(latencies)) / 1000.0,  # arbitrary "time units"
    }


def run_episode_with_rl_model(env, model, reset_seed):
    obs, info = env.reset(seed=reset_seed)

    sla_violations = 0
    sla_margins = []
    latencies = []
    costs = []
    utils = []
    pod_counts = []

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))

        latencies.append(info["latency_ms"])
        costs.append(info["cost_per_minute"])
        utils.append(info["utilization"])
        pod_counts.append(info["pods"])
        if info["sla_violation"]:
            sla_violations += 1
            sla_margins.append(info["sla_violation_margin"])
        done = terminated or truncated

    n_steps = len(latencies)
    return {
        "avg_latency_ms": float(np.mean(latencies)),
        "sla_violations": int(sla_violations),
        "sla_compliance_pct": 100.0 * (1 - sla_violations / n_steps),
        "avg_sla_violation_margin_pct": float(np.mean(sla_margins) * 100) if sla_margins else 0.0,
        "avg_cost_per_minute": float(np.mean(costs)),
        "total_cost": float(np.sum(costs)),
        "avg_resource_utilization_pct": float(np.mean(np.clip(utils, 0, 1)) * 100),
        "avg_pods": float(np.mean(pod_counts)),
        "makespan_proxy_total_latency": float(np.sum(latencies)) / 1000.0,
    }


def main():
    with open(DATA_PATH) as f:
        data = json.load(f)
    trace = np.array(data["trace_rps"])

    rlonly_model = PPO.load(os.path.join(RESULTS_DIR, "ppo_rlonly_seed0.zip"))
    hgrl_model = PPO.load(os.path.join(RESULTS_DIR, "ppo_hgrl_seed0.zip"))

    all_results = {"manual": [], "heuristic": [], "rlonly": [], "hgrl": []}

    eval_seeds = list(range(1000, 1000 + N_EVAL_RUNS))  # disjoint from training seed (0)

    for run_idx, seed in enumerate(eval_seeds):
        # --- Manual Scheduling ---
        env = KubernetesAutoScalingEnv(trace, human_guidance={}, seed=seed,
                                        episode_length=EPISODE_LENGTH)
        scheduler = ManualScheduler()
        scheduler.reset()
        result = run_episode_with_policy(
            env, lambda u, p: scheduler.act(u, p), reset_seed=seed
        )
        all_results["manual"].append(result)

        # --- Heuristic Auto-Scaling ---
        env = KubernetesAutoScalingEnv(trace, human_guidance={}, seed=seed,
                                        episode_length=EPISODE_LENGTH)
        result = run_episode_with_policy(
            env, lambda u, p: heuristic_policy(u, p), reset_seed=seed
        )
        all_results["heuristic"].append(result)

        # --- RL-only PPO ---
        env = KubernetesAutoScalingEnv(trace, human_guidance={}, seed=seed,
                                        episode_length=EPISODE_LENGTH)
        result = run_episode_with_rl_model(env, rlonly_model, reset_seed=seed)
        all_results["rlonly"].append(result)

        # --- HGRL PPO (guidance hooks active at deployment) ---
        env = KubernetesAutoScalingEnv(
            trace, human_guidance={"reward_shaping": True, "safety_intervention": True},
            seed=seed, episode_length=EPISODE_LENGTH
        )
        result = run_episode_with_rl_model(env, hgrl_model, reset_seed=seed)
        all_results["hgrl"].append(result)

        print(f"Eval run {run_idx + 1}/{N_EVAL_RUNS} (seed={seed}) complete")

    # Save raw results
    with open(os.path.join(RESULTS_DIR, "evaluation_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    # Build summary table
    summary_rows = []
    metrics = ["sla_compliance_pct", "avg_latency_ms", "sla_violations",
               "avg_sla_violation_margin_pct", "avg_cost_per_minute", "total_cost",
               "avg_resource_utilization_pct", "makespan_proxy_total_latency"]

    for method in ["manual", "heuristic", "rlonly", "hgrl"]:
        runs = all_results[method]
        row = {"method": method}
        for m in metrics:
            vals = [r[m] for r in runs]
            row[f"{m}_mean"] = np.mean(vals)
            row[f"{m}_std"] = np.std(vals)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "evaluation_summary.csv"), index=False)

    # Paired t-tests: HGRL vs RL-only, and HGRL vs Heuristic
    print("\n=== Paired t-tests (HGRL vs RL-only) ===")
    ttest_results = {}
    for m in metrics:
        hgrl_vals = np.array([r[m] for r in all_results["hgrl"]])
        rlonly_vals = np.array([r[m] for r in all_results["rlonly"]])
        t_stat, p_val = stats.ttest_rel(hgrl_vals, rlonly_vals)
        ttest_results[m] = {"t_stat": float(t_stat), "p_value": float(p_val)}
        print(f"  {m}: t={t_stat:.3f}, p={p_val:.4f}")

    with open(os.path.join(RESULTS_DIR, "ttest_results.json"), "w") as f:
        json.dump(ttest_results, f, indent=2)

    print("\n=== Summary (mean +/- std across", N_EVAL_RUNS, "runs) ===")
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", None)
    print(summary_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
