"""Causal transformer and trajectory collection for graph traversal."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from sector_graph import SectorGraph
from tokenizer import Tokenizer


KVCache = dict[int, tuple[Tensor, Tensor]]


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate adjacent pairs of channels within each attention head."""
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x, cos, sin, mask, past):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm(x)).view(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        x = x + self.out(y.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(x), (k, v)


class TransformerAgent(nn.Module):
    def __init__(self, vocab_size: int, *, layers: int = 2, width: int = 32, heads: int = 4):
        super().__init__()
        if min(layers, width, heads) < 1 or width % (2 * heads):
            raise ValueError("expected positive dimensions and an even width per head")
        dim = width // heads
        self.register_buffer("frequencies", 10000 ** (-torch.arange(0, dim, 2).float() / dim))
        self.bos_id = vocab_size  # Input only: never a candidate color or edge.
        self.embedding = nn.Embedding(vocab_size + 1, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))

    def with_bos(self, tokens: Tensor) -> Tensor:
        """Prepend BOS to each row without changing the recorded walk."""
        return F.pad(tokens, (1, 0), value=self.bos_id)

    def forward(self, tokens: Tensor, cache: KVCache | None = None) -> Tensor:
        """Return [batch, time, vocab] logits. Pass {} to cache, then only new tokens."""
        offset = cache[0][0].size(2) if cache else 0
        positions = torch.arange(offset, offset + tokens.size(1), device=tokens.device)
        angles = positions[:, None] * self.frequencies
        x = self.embedding(tokens)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        mask = None
        if offset:
            # Cached keys precede every query; only the new suffix needs masking.
            keys = torch.arange(offset + tokens.size(1), device=tokens.device)
            mask = keys <= positions[:, None]
        for i, block in enumerate(self.blocks):
            x, kv = block(x, cos, sin, mask, cache.get(i) if cache is not None else None)
            if cache is not None:
                cache[i] = kv
        return self.readout(x)


def community_colors(graph: SectorGraph) -> np.ndarray:
    """Red, blue, then a split community with a red pivot and blue second half."""
    community, half = graph.sector.T
    blue = (community == 1) | ((community == 2) & (half == 1))
    return np.eye(2)[blue.astype(int)]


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
    agent: TransformerAgent | None,
    rng: np.random.Generator,
    *,
    tokenizer: Tokenizer,
    start_node: int = 0,
    steps: int = 100,
) -> Trajectory:
    """Walk from start_node, sampling valid slots uniformly if agent is None."""
    batch = rollout_batch(graph, color_probs, agent, rng, tokenizer=tokenizer,
                          count=1, start_node=start_node, steps=steps)
    return Trajectory(batch.colors[0], batch.slots[0], batch.nodes[0])


@torch.inference_mode()
def rollout_batch(
    graph: SectorGraph,
    color_probs: np.ndarray,
    agent: TransformerAgent | None,
    rng: np.random.Generator,
    *,
    tokenizer: Tokenizer,
    count: int,
    start_node: int | None = 0,
    steps: int = 100,
) -> Trajectory:
    """Advance walks together. With start_node=None, draw each start uniformly."""
    n_nodes, n_edges = graph.neighbors.shape
    color_probs = np.asarray(color_probs, dtype=float)
    if color_probs.ndim != 2 or color_probs.shape[0] != n_nodes:
        raise ValueError("expected one color probability vector per node")
    if color_probs.shape[1] > len(tokenizer.color_tokens) or n_edges > len(tokenizer.edge_tokens):
        raise ValueError("tokenizer must support all environment colors and edge slots")
    if np.any(color_probs < 0) or not np.allclose(color_probs.sum(axis=1), 1, rtol=0, atol=1e-8):
        raise ValueError("each color probability vector must be a distribution")
    if n_nodes == 0 or (start_node is not None and not 0 <= start_node < n_nodes) or steps < 0 or count < 1:
        raise ValueError("expected a valid start node, nonnegative steps and positive count")

    color_cdf = color_probs.cumsum(axis=1)[:, :-1]

    def sample_colors(current):
        return (rng.random((count, 1)) >= color_cdf[current]).sum(axis=1)

    cache: KVCache = {}
    colors = np.empty((count, steps + 1), dtype=int)
    slots = np.empty((count, steps), dtype=int)
    nodes = np.empty((count, steps + 1), dtype=int)
    nodes[:, 0] = rng.integers(n_nodes, size=count) if start_node is None else start_node
    colors[:, 0] = sample_colors(nodes[:, 0])
    for t in range(steps):
        rows = graph.neighbors[nodes[:, t]]
        valid = rows >= 0
        dead = ~valid.any(axis=1)
        if dead.any():
            raise ValueError(f"node {nodes[dead, t][0]} has no outgoing edge")

        if agent is None:
            # The maximum of independent uniform draws is equally likely in each valid slot.
            scores = rng.random(rows.shape)
        else:
            suffix = tokenizer.color_tokens[colors[:, t, None]]
            if t:
                suffix = np.column_stack((tokenizer.edge_tokens[slots[:, t - 1]], suffix))
            tokens = torch.as_tensor(suffix, dtype=torch.long, device=agent.frequencies.device)
            if t == 0:
                tokens = agent.with_bos(tokens)
            logits = agent(tokens, cache)[:, -1]
            if logits.size(1) != tokenizer.vocab_size:
                raise ValueError("expected one logit per vocabulary token")
            # Gumbel-max samples the edge-only softmax independently for each walk.
            edge_logits = logits.cpu().numpy()[:, tokenizer.edge_tokens[:n_edges]]
            scores = edge_logits + rng.gumbel(size=rows.shape)
        scores[~valid] = -np.inf
        slots[:, t] = scores.argmax(axis=1)
        nodes[:, t + 1] = rows[np.arange(count), slots[:, t]]
        colors[:, t + 1] = sample_colors(nodes[:, t + 1])
    return Trajectory(colors, slots, nodes)
