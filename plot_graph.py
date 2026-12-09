"""Plot the three-community graph as three pentagons."""

from math import cos, radians, sin
from pathlib import Path

import matplotlib.pyplot as plt

from sector_graph import ALL, three_community_graph


def plot_graph(path: Path):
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
    for u, v in graph.edges():
        ax.plot(*zip(xy[u], xy[v]), color="#30343b", linewidth=1.8, zorder=1)
    ax.scatter(*zip(*xy), c=colors, s=510, edgecolors="#30343b", zorder=2)
    for node, (x, y) in enumerate(xy):
        ax.text(x, y, str(node), ha="center", va="center",
                color="white" if graph.sector[node, 1] == 1 else "#19232c")
    ax.set(aspect="equal")
    ax.margins(0.09)
    ax.axis("off")
    ax.set_title("Three pentagons linked by single bridges")
    fig.supxlabel("Hue: outer sector   ·   Shade: half 0 (light), shared (mid), half 1 (dark)",
                  fontsize=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_graph(Path(__file__).with_name("three-pentagons.png"))
