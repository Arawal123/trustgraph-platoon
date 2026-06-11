from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from trust.gnn_trust import EdgeTrustGNN


def load_trust_model(checkpoint: str | None, config: dict[str, Any]) -> EdgeTrustGNN:
    gnn = config["gnn"]
    model = EdgeTrustGNN(
        hidden_dim=int(gnn["hidden_dim"]),
        num_layers=int(gnn["num_layers"]),
        dropout=float(gnn["dropout"]),
    )
    if checkpoint:
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"Trust checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload.get("model_state", payload))
    model.eval()
    return model
