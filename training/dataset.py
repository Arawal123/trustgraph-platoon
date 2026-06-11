from __future__ import annotations

import copy
from typing import Any

import torch
from torch.utils.data import Dataset

from platoon.simulator import run_rollout


class GraphSnapshotDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {key: torch.from_numpy(value) for key, value in self.records[index].items()}


def graph_collate(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    node_parts, edge_parts, feature_parts, label_parts, physics_parts = [], [], [], [], []
    offset = 0
    for sample in samples:
        node_parts.append(sample["node_features"])
        edge_parts.append(sample["edge_index"] + offset)
        feature_parts.append(sample["edge_features"])
        label_parts.append(sample["labels"])
        physics_parts.append(sample["physics_energy"])
        offset += sample["node_features"].shape[0]
    return {
        "node_features": torch.cat(node_parts),
        "edge_index": torch.cat(edge_parts),
        "edge_features": torch.cat(feature_parts),
        "labels": torch.cat(label_parts),
        "physics_energy": torch.cat(physics_parts),
    }


def generate_records(
    base_config: dict[str, Any],
    seeds: list[int],
    attacks: list[str],
    profiles: list[str],
    stride: int = 5,
    rollout_time: float = 24.0,
) -> list[dict]:
    records: list[dict] = []
    for seed in seeds:
        for attack in attacks:
            for profile in profiles:
                config = copy.deepcopy(base_config)
                config["simulation"].update(seed=seed, T=min(float(config["simulation"]["T"]), rollout_time), leader_profile=profile)
                config["attack"].update(attack_type=attack, seed=seed)
                rollout = run_rollout(config, "raw_cacc", collect_graphs=True)
                records.extend(rollout.graph_records[::stride])
    return records
