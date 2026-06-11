import numpy as np

from communication.attacks import apply_attack


def message():
    return {
        "sender_id": 2,
        "receiver_id": 3,
        "p_reported": 1.0,
        "v_reported": 2.0,
        "a_reported": 0.0,
        "timestamp": 10.0,
        "delay": 0,
        "packet_received": True,
        "attack_label": 0,
        "attack_type": "none",
    }


def config(kind, magnitude=3.0):
    return {
        "attack_type": kind,
        "attacked_sender_ids": [2],
        "attack_start_time": 0.0,
        "attack_end_time": 20.0,
        "magnitude": magnitude,
        "probability": 1.0,
    }


def test_fdi_changes_message():
    attacked = apply_attack(message(), config("fdi_position"), 10.0, [], np.random.default_rng(0))
    assert attacked["p_reported"] == 4.0
    assert attacked["attack_label"] == 1


def test_replay_uses_old_state():
    history = [np.zeros((4, 3)), np.ones((4, 3))]
    attacked = apply_attack(message(), config("replay", 2), 10.0, history, np.random.default_rng(0))
    assert attacked["p_reported"] == 0.0


def test_packet_loss_drops_message():
    attacked = apply_attack(message(), config("packet_loss"), 10.0, [], np.random.default_rng(0))
    assert not attacked["packet_received"]


def test_stealth_sequence_is_smooth():
    values = []
    for t in np.linspace(10, 11, 11):
        attacked = apply_attack(message(), config("stealth"), float(t), [], np.random.default_rng(0))
        values.append(attacked["p_reported"])
    assert np.max(np.abs(np.diff(values, n=2))) < 0.1
