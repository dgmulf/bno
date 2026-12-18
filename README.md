# Behavioral Network Optimization

Algorithm for learning to optimize a network off-policy. A generalization of behavioral policy optimization ([Papini et al., 2024](https://rlj.org/papers/papini2024policy)).

## Sector graphs

A **sector graph** is an undirected graph built by repeatedly calling `tile()`.
Each call makes copies of the current graph, called **sectors**. It can reflect
copies across shared nodes called **pivots** or connect them with new edges.
Tiling a graph that already contains sectors makes the same patterns repeat
at different scales.

For example, `three_community_graph()` starts with a triangle. The first
tiling reflects the triangle across a pivot and adds edges between the two
halves to form a five-node community. The second tiling connects three copies
of that community in a ring.

![Three pentagons, shaded by sector, with one bridge per pair](three-pentagons.png)

Each tiling adds a sector index to a node’s address. Here, `g.sector[node]`
gives `(community, half)`. A shared pivot belongs to both halves, so its
half is `ALL`. The figure uses hue for community and shade for half. These
are not the colors the agent observes.

Run `uv run --extra plot python plot_graph.py` to regenerate the figure.

### Action correspondence across sectors

We call the map from each node to its counterpart in the next sector a
**reflection**, even when there are more than two sectors. Let $\phi$ denote
this map. At a node $s$ that is not shared between sectors, the same action
$a$ follows the corresponding edge in each sector:

$$
\mathrm{neighbors}[\phi(s), a]
= \phi(\mathrm{neighbors}[s, a]).
$$

In other words, **acting and then reflecting gives the same result as
reflecting and then acting.** At a shared pivot, the node stays fixed, so
we also reflect the action to select the matching edge in the next sector.

### Agent trajectories

`rollout()` generates a trajectory through a sector graph. The agent reads
a one-dimensional sequence of alternating observation and action tokens:
`color, edge, color, edge, …`. Each observation gives the current node’s
color. Each action selects an edge by its index at that node.

The returned trajectory records the nodes visited, the colors observed,
and the edges selected. The node identities stay hidden from the agent.

## Color prediction

`train.py` trains an agent to predict node colors on random walks through
the three-community ring. Each node has a fixed color, and the coloring
pattern varies by community. The agent predicts the first color from a
beginning-of-sequence token and each subsequent color from the history
through the preceding action.

Run `uv run python train.py` to compare the agent’s test accuracy with a
baseline that always predicts the most common color in the training walks.
Add `--save agent.pt` to save the trained agent.

## Edge visitation frequency

![Edge visitation frequency across five rollouts on the three-community graph](edge-visits.png)

`plot_graph.py` shows the agent’s trajectories through the three-community
graph. Darker, thicker edges are used more often.

Run `uv run --extra plot python plot_graph.py --visits --seed 10` to
reproduce the figure.
