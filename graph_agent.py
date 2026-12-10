"""Last-token policy and trajectory collection for graph traversal."""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from sector_graph import SectorGraph


class LastTokenAgent:
    def __init__(self, vocab_size: int, rng: np.random.Generator, embedding_dim: int = 8):
        self.embedding = rng.standard_normal((vocab_size, embedding_dim))
        self.readout = rng.standard_normal((embedding_dim, vocab_size)) / np.sqrt(embedding_dim)

    def __call__(self, history: np.ndarray) -> np.ndarray:
        """Map an observable history prefix to logits over all colors and edges."""
        return self.embedding[history[-1]] @ self.readout


@dataclass
class Trajectory:
    history: np.ndarray       # color, edge token, color, ... (2 * steps + 1)
    nodes: np.ndarray         # ground truth for analysis, never model input


def edge_frequencies(trajectories: Iterable[Trajectory]) -> dict[tuple[int, int], float]:
    """Fraction of all moves across each visited undirected edge."""
    counts = Counter()
    for traj in trajectories:
        counts.update((min(u, v), max(u, v)) for u, v in zip(traj.nodes, traj.nodes[1:]))
    moves = counts.total()
    if not moves:
        raise ValueError("edge frequencies require at least one move")
    return {edge: count / moves for edge, count in counts.items()}


def rollout(
    graph: SectorGraph,
    color_probs: np.ndarray,
    agent: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
    *,
    start_node: int = 0,
    steps: int = 100,
) -> Trajectory:
    """Walk local edge slots; draw a fresh color from color_probs[node] on every visit."""
    n_nodes, n_edges = graph.neighbors.shape
    color_probs = np.asarray(color_probs, dtype=float)
    if color_probs.ndim != 2 or color_probs.shape[0] != n_nodes:
        raise ValueError("expected one color probability vector per node")
    n_colors = color_probs.shape[1]
    if np.any(color_probs < 0) or not np.allclose(color_probs.sum(axis=1), 1, rtol=0, atol=1e-8):
        raise ValueError("each color probability vector must be a distribution")
    if not 0 <= start_node < n_nodes or steps < 0:
        raise ValueError("expected a valid start node and a nonnegative number of steps")

    history = np.empty(2 * steps + 1, dtype=int)
    nodes = np.empty(steps + 1, dtype=int)
    nodes[0] = start_node
    history[0] = rng.choice(n_colors, p=color_probs[start_node])
    for t in range(steps):
        row = graph.neighbors[nodes[t]]
        slots = np.flatnonzero(row >= 0)
        if not slots.size:
            raise ValueError(f"node {nodes[t]} has no outgoing edge")

        end = 2 * t + 1
        logits = agent(history[:end])
        if logits.shape != (n_colors + n_edges,):
            raise ValueError("expected one logit per color and local edge slot")
        edge_logits = logits[n_colors + slots]
        weights = np.exp(edge_logits - edge_logits.max())
        slot = rng.choice(slots, p=weights / weights.sum())
        history[end] = n_colors + slot

        nodes[t + 1] = row[slot]
        history[end + 1] = rng.choice(n_colors, p=color_probs[nodes[t + 1]])
    return Trajectory(history, nodes)
