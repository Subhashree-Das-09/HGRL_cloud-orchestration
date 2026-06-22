"""
KubernetesAutoScalingEnv
-------------------------
A lightweight Gym-style simulation of pod auto-scaling for a containerized
microservices application, used as the RL environment for the case study
in Section 6.4 of the chapter.

This is a SIMPLIFIED SIMULATION, not a connection to a real Kubernetes
cluster. It models the core dynamics referenced in the chapter:

  State:   [cpu_utilization, memory_utilization, request_latency_ms,
            cost_per_minute, current_pods, request_rate_rps]
  Actions: 0 = scale down (-1 pod), 1 = hold, 2 = scale up (+1 pod)

Reward combines:
  - SLA term:        penalizes latency above the SLA threshold
  - Cost term:        penalizes over-provisioning relative to load
  - Stability term:   small penalty for thrashing (frequent scale changes)

Human guidance hooks (used by the HGRL training loop, see train_ppo.py):
  - reward_shaping_fn(state, action, next_state) -> float
        Adds a bonus when the agent scales up *before* a latency violation
        (proactive scaling), modeling the "Reward Shaping" mechanism from
        Section 6.4.
  - safety_intervention(state, action) -> action
        Vetoes an unsafe downscale action during a detected traffic spike,
        modeling the "Intervention" mechanism from Section 6.4. In this
        simulation the intervention rule stands in for a human operator's
        override, consistent with the rule-based veto formalized in
        Section 5.1 (pi(a|s) = 0 for a in A_unsafe).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class KubernetesAutoScalingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, workload_trace, sla_latency_ms=200.0,
                 cost_per_pod_minute=0.01, capacity_per_pod_rps=15.0,
                 max_pods=40, min_pods=1, episode_length=1440,
                 human_guidance=None, start_step_offset=None, seed=None):
        super().__init__()
        self.workload_trace = np.asarray(workload_trace, dtype=np.float64)
        self.sla_latency_ms = sla_latency_ms
        self.cost_per_pod_minute = cost_per_pod_minute
        self.capacity_per_pod_rps = capacity_per_pod_rps
        self.max_pods = max_pods
        self.min_pods = min_pods
        self.episode_length = episode_length
        # human_guidance: dict with optional keys
        #   "reward_shaping": bool
        #   "safety_intervention": bool
        #   "preference_weight": float  (used only by training script
        #                                 for preference-based comparisons)
        self.human_guidance = human_guidance or {}
        self._rng = np.random.default_rng(seed)
        self._start_step_offset = start_step_offset

        self.action_space = spaces.Discrete(3)  # down, hold, up
        # [cpu_util, mem_util, latency_ms, cost_per_min, pods_norm, rps_norm]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([2, 2, 2000, 50, 1, 1], dtype=np.float32),
            dtype=np.float32
        )

        self.current_pods = 5
        self.t = 0
        self._trace_ptr = 0
        self._last_action = 1
        self._scale_change_count = 0

    def _get_rps(self):
        idx = (self._trace_ptr + self.t) % len(self.workload_trace)
        return self.workload_trace[idx]

    def _compute_state_metrics(self, rps, pods):
        capacity = max(pods, 1) * self.capacity_per_pod_rps
        utilization = rps / capacity
        cpu_util = np.clip(utilization, 0, 2.0)
        mem_util = np.clip(0.6 * utilization + 0.1, 0, 2.0)

        # Latency grows non-linearly (queueing-like behavior) as
        # utilization approaches/exceeds capacity.
        if utilization <= 0.7:
            latency = 40 + 30 * utilization
        elif utilization <= 1.0:
            latency = 40 + 30 * 0.7 + 300 * (utilization - 0.7)
        else:
            latency = 40 + 30 * 0.7 + 300 * 0.3 + 800 * (utilization - 1.0)

        cost = pods * self.cost_per_pod_minute
        return cpu_util, mem_util, latency, cost, utilization

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.current_pods = 5
        self.t = 0
        self._scale_change_count = 0
        if self._start_step_offset is not None:
            self._trace_ptr = self._start_step_offset
        else:
            self._trace_ptr = int(self._rng.integers(0, len(self.workload_trace)))

        rps = self._get_rps()
        cpu, mem, lat, cost, util = self._compute_state_metrics(rps, self.current_pods)
        obs = self._to_obs(cpu, mem, lat, cost, self.current_pods, rps)
        info = {"rps": rps, "utilization": util}
        return obs, info

    def _to_obs(self, cpu, mem, lat, cost, pods, rps):
        return np.array([
            cpu, mem, lat, cost,
            pods / self.max_pods,
            min(rps / 600.0, 1.0)
        ], dtype=np.float32)

    def step(self, action):
        prev_pods = self.current_pods
        rps_now = self._get_rps()

        # --- Optional safety intervention (human guidance hook) ---
        if self.human_guidance.get("safety_intervention", False):
            action = self._apply_safety_intervention(action, rps_now)

        if action == 0:
            self.current_pods = max(self.min_pods, self.current_pods - 1)
        elif action == 2:
            self.current_pods = min(self.max_pods, self.current_pods + 1)
        # action == 1 -> hold

        if self.current_pods != prev_pods:
            self._scale_change_count += 1

        self.t += 1
        rps_next = self._get_rps()
        cpu, mem, lat, cost, util = self._compute_state_metrics(rps_next, self.current_pods)

        # --- Base environment reward (R_env) ---
        sla_violation = max(0.0, lat - self.sla_latency_ms) / self.sla_latency_ms
        sla_penalty = -2.0 * sla_violation
        target_util = 0.75
        overprovision_penalty = -0.5 * max(0.0, target_util - util)
        underprovision_penalty = -1.0 * max(0.0, util - 1.0)
        thrash_penalty = -0.02 if self.current_pods != prev_pods else 0.0
        cost_penalty = -0.05 * cost

        reward = (1.0 + sla_penalty + overprovision_penalty
                  + underprovision_penalty + thrash_penalty + cost_penalty)

        # --- Optional reward shaping (human guidance hook) ---
        if self.human_guidance.get("reward_shaping", False):
            reward += self._reward_shaping_bonus(action, rps_now, rps_next, util)

        obs = self._to_obs(cpu, mem, lat, cost, self.current_pods, rps_next)
        terminated = False
        truncated = self.t >= self.episode_length
        info = {
            "rps": rps_next,
            "utilization": util,
            "latency_ms": lat,
            "cost_per_minute": cost,
            "pods": self.current_pods,
            "sla_violation": sla_violation > 0,
            "sla_violation_margin": sla_violation,
        }
        self._last_action = action
        return obs, reward, terminated, truncated, info

    def _apply_safety_intervention(self, action, rps_now):
        """
        Vetoes aggressive downscaling when current/near-future load is high.
        This stands in for a human operator's manual override of an unsafe
        scaling decision (Section 5.1: pi(a|s) = 0 for a in A_unsafe).
        """
        lookahead_idx = (self._trace_ptr + self.t + 5) % len(self.workload_trace)
        near_future_rps = self.workload_trace[lookahead_idx]
        capacity_after_downscale = max(self.current_pods - 1, self.min_pods) * self.capacity_per_pod_rps
        projected_util = near_future_rps / max(capacity_after_downscale, 1e-6)

        if action == 0 and projected_util > 0.85:
            return 1  # veto the downscale -> hold instead
        return action

    def _reward_shaping_bonus(self, action, rps_now, rps_next, util):
        """
        Rewards proactive scale-up *before* utilization crosses a risk
        threshold, modeling an operator's preference for anticipatory
        scaling over reactive scaling (Section 6.4, "Reward Shaping").
        """
        bonus = 0.0
        rising_load = rps_next > rps_now * 1.05
        if action == 2 and rising_load and util < 0.9:
            bonus += 0.3  # proactive scale-up rewarded
        if action == 1 and util > 0.95:
            bonus -= 0.2  # failing to act while near capacity is discouraged
        return bonus
