"""
Heuristic threshold-based auto-scaling policy.

This implements the conventional "threshold-based auto-scaling" baseline
referenced in Section 1 and Section 6.4 of the chapter -- the standard
alternative to learning-based orchestration that HGRL is compared against.

Rule: scale up if utilization > 0.80, scale down if utilization < 0.40,
otherwise hold. This mirrors common Kubernetes Horizontal Pod Autoscaler
(HPA) default-style logic (target CPU utilization with up/down bands).
"""


def heuristic_policy(utilization, current_pods, min_pods=1, max_pods=40,
                      scale_up_threshold=0.80, scale_down_threshold=0.40):
    if utilization > scale_up_threshold and current_pods < max_pods:
        return 2  # scale up
    elif utilization < scale_down_threshold and current_pods > min_pods:
        return 0  # scale down
    return 1  # hold
