from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.dataset import GraphSnapshotDataset, generate_records, graph_collate
from training.losses import safegraph_loss
from trust.gnn_trust import EdgeTrustGNN


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SafeGraph edge-trust model.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output", default="checkpoints/safegraph.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    gnn = config["gnn"]
    epochs = args.epochs or int(gnn["epochs"])
    attacks = ["none", "fdi_position", "fdi_velocity", "fdi_acceleration", "replay", "delay", "packet_loss", "mixed"]
    records = generate_records(config, args.seeds, attacks, ["brake", "sinusoidal"], args.stride)
    dataset = GraphSnapshotDataset(records)
    generator = torch.Generator().manual_seed(int(config["simulation"]["seed"]))
    loader = DataLoader(
        dataset,
        batch_size=int(gnn["batch_size"]),
        shuffle=True,
        collate_fn=graph_collate,
        generator=generator,
    )
    torch.manual_seed(int(config["simulation"]["seed"]))
    model = EdgeTrustGNN(
        hidden_dim=int(gnn["hidden_dim"]),
        num_layers=int(gnn["num_layers"]),
        dropout=float(gnn["dropout"]),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(gnn["lr"]))
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in loader:
            optimizer.zero_grad()
            prediction = model(batch["node_features"], batch["edge_index"], batch["edge_features"])
            loss, parts = safegraph_loss(
                prediction,
                batch["labels"],
                batch["physics_energy"],
                float(gnn["lambda_bce"]),
                float(gnn["lambda_phys"]),
                float(gnn.get("lambda_cal", 0.0)),
            )
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        record = {"epoch": epoch + 1, "loss": total / max(1, len(loader)), **parts}
        history.append(record)
        print(f"epoch={epoch + 1:03d} loss={record['loss']:.5f}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": config, "history": history}, output)
    with open(output.with_suffix(".history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    print(f"saved checkpoint: {output}")


if __name__ == "__main__":
    main()
