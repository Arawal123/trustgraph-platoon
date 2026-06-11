import numpy as np

from platoon.dynamics import VehicleParams, initial_states, step_dynamics
from platoon.spacing_policy import physical_gaps, spacing_errors
from platoon.simulator import run_rollout


def test_acceleration_command_increases_velocity_after_lag():
    states = initial_states(2, 10.0, 8.0, 0.6, 5.0)
    params = VehicleParams(jerk_max=None)
    first = step_dynamics(states, np.array([2.0, 2.0]), 0.1, params)
    second = step_dynamics(first, np.array([2.0, 2.0]), 0.1, params)
    assert second[0, 1] > first[0, 1]


def test_braking_decreases_velocity_after_lag():
    states = initial_states(2, 10.0, 8.0, 0.6, 5.0)
    params = VehicleParams(jerk_max=None)
    first = step_dynamics(states, np.array([-2.0, -2.0]), 0.1, params)
    second = step_dynamics(first, np.array([-2.0, -2.0]), 0.1, params)
    assert second[0, 1] < first[0, 1]


def test_gap_and_spacing_error_sign():
    states = initial_states(2, 20.0, 8.0, 0.6, 5.0)
    assert np.isclose(physical_gaps(states, 5.0)[0], 20.0)
    assert np.isclose(spacing_errors(states, 8.0, 0.6, 5.0)[0], 0.0)
    states[1, 0] -= 2.0
    assert spacing_errors(states, 8.0, 0.6, 5.0)[0] > 0


def test_rollout_has_no_nans(base_config):
    config = base_config
    config["simulation"]["T"] = 2.0
    result = run_rollout(config, "raw_cacc")
    assert np.isfinite(result.states).all()
