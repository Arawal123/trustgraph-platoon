import numpy as np

from evaluation.metrics import compute_metrics
from platoon.simulator import RolloutResult


def test_metrics_detect_collision_and_are_finite(base_config):
    states = np.zeros((3, 2, 3))
    states[:, 0, 0] = [0.0, 1.0, 2.0]
    states[:, 1, 0] = [-20.0, -3.0, 3.0]
    states[:, :, 1] = 10.0
    result = RolloutResult(
        time=np.arange(3) * 0.1,
        states=states,
        commands=np.zeros((2, 2)),
        trust=np.ones((2, 2, 2)),
        labels=np.ones((2, 2, 2)),
        edge_mask=np.ones((2, 2, 2), dtype=bool),
        trusted_states=np.zeros((2, 2, 3)),
        shield_activations=np.zeros((2, 2), dtype=bool),
        inference_times=np.zeros(2),
        graph_records=[],
    )
    metrics = compute_metrics(result, base_config)
    assert metrics["collision_count"] > 0
    assert np.isfinite(metrics["rms_spacing_error"])
    assert np.isfinite(metrics["disturbance_amplification_ratio"])
