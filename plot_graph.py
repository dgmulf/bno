"""Plot the three-community graph as three pentagons."""

import argparse
from collections.abc import Sequence
from math import cos, radians, sin
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter

from graph_agent import LastTokenAgent, Trajectory, edge_frequencies, rollout
from sector_graph import ALL, three_community_graph
from tokenizer import Tokenizer


def plot_graph(path: Path, trajectories: Sequence[Trajectory] | None = None):
    """Plot the three-community topology, optionally shading edges by use."""
    graph = three_community_graph()
    # Node order in the template: shared tip, left shoulder/foot, right shoulder/foot.
    angles = (90, 162, 234, 18, 306)
    frames = [(0, 2.6, 0), (-1.65, 0, 144), (1.65, 0, -144)]
    # Each palette: reflection half 0, shared pivot, reflection half 1.
    palettes = [
        ("#beb6ec", "#9181d3", "#6553ae"),
        ("#ffc98f", "#f19a51", "#c96a28"),
        ("#a5dcb2", "#65b67e", "#358353"),
    ]
    xy, colors = [], []
    for node, (pentagon, half) in enumerate(graph.sector):
        x, y, rotation = frames[pentagon]
        angle = radians(angles[node % 5] + rotation)
        xy.append((x + cos(angle), y + sin(angle)))
        colors.append(palettes[pentagon][1 if half == ALL else 2 * half])

    fig, ax = plt.subplots(figsize=(6, 5.3), layout="constrained")
    if trajectories is not None:
        freq = edge_frequencies(trajectories)
        cmap = LinearSegmentedColormap.from_list("visits", ["#c5cdd5", "#3485bb", "#102663"])
        scale = ScalarMappable(norm=Normalize(0, max(freq.values())), cmap=cmap)
    for u, v in graph.edges():
        color, width = "#30343b", 1.8
        if trajectories is not None:
            share = freq.get((u, v), 0)
            color, width = scale.to_rgba(share), 1.8 + 4 * scale.norm(share)
        ax.plot(*zip(xy[u], xy[v]), color=color, linewidth=width, zorder=1)
    ax.scatter(*zip(*xy), c=colors, s=510, edgecolors="#30343b", zorder=2)
    for node, (x, y) in enumerate(xy):
        ax.text(x, y, str(node), ha="center", va="center",
                color="white" if graph.sector[node, 1] == 1 else "#19232c")
    ax.set(aspect="equal")
    ax.margins(0.09)
    ax.axis("off")
    if trajectories is None:
        ax.set_title("Three pentagons linked by single bridges")
        fig.supxlabel("Hue: outer sector   ·   Shade: half 0 (light), shared (mid), half 1 (dark)",
                      fontsize=10)
    else:
        moves = sum(len(traj.nodes) - 1 for traj in trajectories)
        ax.set_title(f"Edge visits across {len(trajectories)} rollouts ({moves} moves)")
        fig.colorbar(scale, ax=ax, location="bottom", shrink=0.75,
                     format=PercentFormatter(1), label="Share of moves, both directions")
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visits", action="store_true", help="plot a seeded agent's edge visits")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for --visits (default: 0); rollouts use seed + 1")
    args = parser.parse_args()
    if args.visits:
        if args.seed < 0:
            parser.error("--seed must be nonnegative")
        graph = three_community_graph()
        blue = np.array([1., 0.75, 0.5])[graph.sector[:, 0]]
        colors = np.column_stack((1 - blue, blue))
        tokenizer = Tokenizer(n_colors=2, n_slots=4)
        agent = LastTokenAgent(tokenizer.vocab_size, np.random.default_rng(args.seed))
        rng = np.random.default_rng(args.seed + 1)
        walks = [rollout(graph, colors, agent, rng, tokenizer=tokenizer) for _ in range(5)]
        plot_graph(Path(__file__).with_name("edge-visits.png"), walks)
    else:
        plot_graph(Path(__file__).with_name("three-pentagons.png"))
