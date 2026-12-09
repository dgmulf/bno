# Behavioral Network Optimization

Algorithm for learning to optimize a network off-policy. A generalization of behavioral policy optimization ([Papini et al., 2024](https://rlj.org/papers/papini2024policy)).

## Tiled state graph

![Three pentagons, shaded by sector, with one bridge per pair](three-pentagons.png)

`sector_graph.three_community_graph()` builds a five-node community from two
triangles with a shared pivot, then connects three such communities in a ring.
For the resulting graph `g`, `g.neighbors[nodes, actions]` gives the next
nodes for a batch of local actions (0 through 3). Slots are sorted by neighbor
ID, not compass direction. In irregular intermediate graphs, `-1` pads
unavailable actions; mask these slots before selecting an action.

`g.sector[node]` gives `(community, half)`, with dimension sizes
`g.sector_sizes == (3, 2)`. A pivot has `ALL` (`-1`) in the dimension where it
is shared. This denotes membership in every half, not a negative array index.
Hue and shade in the figure describe these sectors, not stochastic observations.

Run `uv run --extra plot python plot_graph.py` to regenerate the figure and
`uv run python -m unittest` to check the topology.
