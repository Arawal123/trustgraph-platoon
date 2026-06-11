from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EdgeTrustGNN(nn.Module):
    """Small graph network whose only output is online edge trust."""

    def __init__(
        self,
        node_dim: int = 8,
        edge_dim: int = 12,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.edge_encoder = MLP(2 * node_dim + edge_dim, hidden_dim, hidden_dim, dropout)
        self.node_updates = nn.ModuleList(
            MLP(node_dim + hidden_dim if layer == 0 else 2 * hidden_dim, hidden_dim, hidden_dim, dropout)
            for layer in range(num_layers)
        )
        self.decoder = MLP(3 * hidden_dim + edge_dim, hidden_dim, 1, dropout)

    def forward(
        self, node_features: torch.Tensor, edge_index: torch.Tensor, edge_features: torch.Tensor
    ) -> torch.Tensor:
        senders, receivers = edge_index[:, 0], edge_index[:, 1]
        edge_hidden = self.edge_encoder(
            torch.cat([node_features[senders], node_features[receivers], edge_features], dim=-1)
        )
        node_hidden: torch.Tensor | None = None
        for layer, update in enumerate(self.node_updates):
            aggregate = torch.zeros(
                (node_features.shape[0], edge_hidden.shape[-1]),
                dtype=edge_hidden.dtype,
                device=edge_hidden.device,
            )
            aggregate.index_add_(0, receivers, edge_hidden)
            degree = torch.zeros(node_features.shape[0], dtype=edge_hidden.dtype, device=edge_hidden.device)
            degree.index_add_(0, receivers, torch.ones_like(receivers, dtype=edge_hidden.dtype))
            aggregate = aggregate / degree.clamp_min(1.0).unsqueeze(-1)
            base = node_features if layer == 0 else node_hidden
            node_hidden = update(torch.cat([base, aggregate], dim=-1))
        assert node_hidden is not None
        logits = self.decoder(
            torch.cat([node_hidden[senders], node_hidden[receivers], edge_hidden, edge_features], dim=-1)
        ).squeeze(-1)
        return torch.sigmoid(logits)
