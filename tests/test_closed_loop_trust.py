import copy

import numpy as np

from platoon.simulator import run_rollout


def test_edge_trust_is_saved_and_changes_closed_loop_trajectory(base_config):
    config = copy.deepcopy(base_config)
    config["simulation"]["T"] = 4.0
    config["attack"].update(
        attack_type="fdi_position",
        attacked_sender_ids=[1],
        attack_start_time=0.0,
        attack_end_time=4.0,
        magnitude=12.0,
        probability=1.0,
    )
    raw = run_rollout(config, "raw_cacc")
    oracle = run_rollout(config, "oracle_trust_cacc")
    attacked_edge = oracle.edge_mask & (oracle.labels == 0)
    assert attacked_edge.any()
    assert np.all(raw.trust[attacked_edge] == 1.0)
    assert np.all(oracle.trust[attacked_edge] == 0.0)
    assert not np.allclose(raw.states, oracle.states)
