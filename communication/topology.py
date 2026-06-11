from __future__ import annotations


def communication_edges(n: int, topology: str) -> list[tuple[int, int]]:
    supported = {
        "predecessor_following",
        "predecessor_leader_following",
        "two_predecessor_following",
    }
    if topology not in supported:
        raise ValueError(f"Unknown topology: {topology}")
    edges: list[tuple[int, int]] = []
    for receiver in range(1, n):
        senders = [receiver - 1]
        if topology == "predecessor_leader_following" and receiver > 1:
            senders.append(0)
        elif topology == "two_predecessor_following" and receiver > 1:
            senders.append(receiver - 2)
        edges.extend((sender, receiver) for sender in dict.fromkeys(senders))
    return edges
