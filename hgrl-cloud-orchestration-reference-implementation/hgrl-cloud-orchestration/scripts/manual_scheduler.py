"""
Manual scheduling baseline.

Simulates a human operator who reacts to dashboards/alerts with a delay
(checks roughly every N minutes rather than continuously) and applies a
coarser, more conservative threshold than the automated heuristic policy.
This models "manual scheduling" as referenced in the chapter -- a human
making scaling decisions periodically and reactively, as distinct from
the continuously-evaluated rule-based heuristic policy.
"""

from heuristic_policy import heuristic_policy


class ManualScheduler:
    def __init__(self, check_interval_minutes=15, scale_up_threshold=0.85,
                 scale_down_threshold=0.30, min_pods=1, max_pods=40):
        self.check_interval = check_interval_minutes
        self.scale_up_threshold = scale_up_threshold
        self.scale_down_threshold = scale_down_threshold
        self.min_pods = min_pods
        self.max_pods = max_pods
        self._step_count = 0

    def reset(self):
        self._step_count = 0

    def act(self, utilization, current_pods):
        self._step_count += 1
        # Operator only "looks at the dashboard" every check_interval steps
        if self._step_count % self.check_interval != 0:
            return 1  # hold (no action between checks)
        return heuristic_policy(
            utilization, current_pods,
            min_pods=self.min_pods, max_pods=self.max_pods,
            scale_up_threshold=self.scale_up_threshold,
            scale_down_threshold=self.scale_down_threshold
        )
