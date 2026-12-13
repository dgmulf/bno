"""Last-token policy and trajectory collection for graph traversal."""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from sector_graph import SectorGraph
from tokenizer import Tokenizer


class LastTokenAgent:
    def __init__(self, vocab_size: int, rng: np.random.Generator, embedding_dim: int = 8):
        self.embedding = rng.standard_normal((vocab_size, embedding_dim))
        self.readout = rng.standard_normal((embedding_dim, vocab_size)) / np.sqrt(embedding_dim)

    def __call__(self, history: np.ndarray) -> np.ndarray:
        """Map an observable history prefix to logits over all colors and edges."""
        return self.embedding[history[-1]] @ self.readout


@dataclass
class Trajectory:
    colors: np.ndarray  # observed color IDs, including the starting color
    slots: np.ndarray   # local edge selections, independent of the vocabulary
    nodes: np.ndarray   # ground truth for analysis, never model input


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
    tokenizer: Tokenizer,
    start_node: int = 0,
    steps: int = 100,
) -> Trajectory:
    """Walk local edge slots; draw a fresh color from color_probs[node] on every visit."""
    n_nodes, n_edges = graph.neighbors.shape
    color_probs = np.asarray(color_probs, dtype=float)
    if color_probs.ndim != 2 or color_probs.shape[0] != n_nodes:
        raise ValueError("expected one color probability vector per node")
    if color_probs.shape[1] > len(tokenizer.color_tokens) or n_edges > len(tokenizer.edge_tokens):
        raise ValueError("tokenizer must support all environment colors and edge slots")
    if np.any(color_probs < 0) or not np.allclose(color_probs.sum(axis=1), 1, rtol=0, atol=1e-8):
        raise ValueError("each color probability vector must be a distribution")
    if not 0 <= start_node < n_nodes or steps < 0:
        raise ValueError("expected a valid start node and a nonnegative number of steps")

    history = np.empty(2 * steps + 1, dtype=int)
    nodes = np.empty(steps + 1, dtype=int)
    colors = np.empty(steps + 1, dtype=int)
    slots = np.empty(steps, dtype=int)
    nodes[0] = start_node
    for t in range(steps + 1):
        probs = color_probs[nodes[t]]
        colors[t] = rng.choice(len(probs), p=probs)
        history[2 * t] = tokenizer.color_tokens[colors[t]]
        if t == steps:
            break

        row = graph.neighbors[nodes[t]]
        available = np.flatnonzero(row >= 0)
        if not available.size:
            raise ValueError(f"node {nodes[t]} has no outgoing edge")

        end = 2 * t + 1
        logits = agent(history[:end])
        if logits.shape != (tokenizer.vocab_size,):
            raise ValueError("expected one logit per vocabulary token")
        edge_logits = logits[tokenizer.edge_tokens[available]]
        weights = np.exp(edge_logits - edge_logits.max())
        slot = rng.choice(available, p=weights / weights.sum())
        slots[t] = slot
        history[end] = tokenizer.edge_tokens[slot]
        nodes[t + 1] = row[slot]
    return Trajectory(colors, slots, nodes)
