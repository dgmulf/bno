"""Fit a transformer to all colors on fixed, uniformly sampled graph walks."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from graph_agent import TransformerAgent, community_colors, rollout_batch
from sector_graph import SectorGraph, three_community_graph
from tokenizer import Tokenizer


def check_unique(rows: np.ndarray, label: str) -> None:
    """Keep only a 128-bit digest and the first rollout index for each sequence."""
    seen = {}
    for index, row in enumerate(rows):
        digest = blake2b(row, digest_size=16).digest()
        first = seen.setdefault(digest, index)
        if first != index:
            raise ValueError(f"Duplicate {label} hash for rollouts {first} and {index}")


def collect_splits(
    graph: SectorGraph, colors: np.ndarray, rng: np.random.Generator,
    *, tokenizer: Tokenizer, sizes: tuple[int, int, int] = (512, 64, 64), steps: int = 100,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return training, validation, and test tensors with one complete walk per row."""
    if min(sizes) < 1 or steps < 1:
        raise ValueError("each split needs at least one walk with at least one move")
    walks = rollout_batch(
        graph, colors, None, rng, tokenizer=tokenizer, count=sum(sizes), start_node=None, steps=steps
    )
    check_unique(walks.nodes, "node path")
    histories = tokenizer.encode(walks.colors, walks.slots)
    check_unique(histories, "token history")
    return torch.as_tensor(histories, dtype=torch.long).split(sizes)


def color_predictions(model: TransformerAgent, histories: Tensor, n_colors: int):
    """Predict the first color from a learned prior and later colors from edge prefixes."""
    prior = model.initial_logits[:n_colors].expand(len(histories), 1, n_colors)
    logits = model(histories[:, :-1])
    predictions = torch.cat((prior, logits[:, 1::2, :n_colors]), dim=1)
    return predictions.reshape(-1, n_colors), histories[:, ::2].reshape(-1)


@dataclass
class Metrics:
    loss: float
    accuracy: float

    def __str__(self):
        return f"CE={self.loss:.4f} accuracy={self.accuracy:.2%}"


def run_epoch(model, histories, n_colors, batch_size, optimizer=None) -> Metrics:
    training = optimizer is not None
    model.train(training)
    if training:
        histories = histories[torch.randperm(len(histories))]
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for batch in histories.split(batch_size):
            logits, targets = color_predictions(model, batch, n_colors)
            loss = F.cross_entropy(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * targets.numel()
            correct += (logits.argmax(dim=-1) == targets).sum().item()
            count += targets.numel()
    return Metrics(total_loss / count, correct / count)


def fit(
    model: TransformerAgent, train: Tensor, validation: Tensor, n_colors: int,
    *, epochs: int = 10, batch_size: int = 32, lr: float = 1e-3,
) -> int:
    """Restore the highest-validation-accuracy epoch, breaking ties by lower CE."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best = None
    for epoch in range(1, epochs + 1):
        training = run_epoch(model, train, n_colors, batch_size, optimizer)
        val = run_epoch(model, validation, n_colors, batch_size)
        print(f"epoch {epoch}: train {training} | validation {val}")
        score = (val.accuracy, -val.loss)
        if best is None or score > best:
            best = score
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_epoch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save", type=Path, help="save the selected model state dict")
    args = parser.parse_args()

    graph = three_community_graph()
    colors = community_colors(graph)
    tokenizer = Tokenizer(colors.shape[1], graph.neighbors.shape[1])
    train, validation, test = collect_splits(graph, colors, np.random.default_rng(args.seed),
                                             tokenizer=tokenizer)
    torch.manual_seed(args.seed)
    n_colors = colors.shape[1]
    model = TransformerAgent(tokenizer.vocab_size)
    selected = fit(model, train, validation, n_colors, epochs=args.epochs, batch_size=args.batch_size)
    print(f"selected epoch {selected}: test {run_epoch(model, test, n_colors, args.batch_size)}")
    majority = train[:, ::2].flatten().bincount().argmax()
    baseline = (test[:, ::2] == majority).float().mean()
    print(f"training majority color {majority}: test accuracy={baseline:.2%}")
    if args.save:
        torch.save(model.state_dict(), args.save)
