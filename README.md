# Behavioral Network Optimization

Algorithm for learning to optimize a network off-policy. A generalization of behavioral policy optimization ([Papini et al., 2024](https://rlj.org/papers/papini2024policy)).

## Tiled state graph

![Three pentagons, shaded by sector, with one bridge per pair](three-pentagons.png)

`sector_graph.three_community_graph()` builds a five-node community from two
triangles with a shared pivot, then connects three such communities in a ring.
For the resulting graph `g`, `g.neighbors[nodes, actions]` gives the next
nodes for a batch of local actions (0 through 3). Only the seed graph sorts
neighbors by ID. Each `tile()` preserves inherited action slots at non-pivots
and appends new edges in declaration order. At a shared pivot, edges to other
pivots come first, followed by one identically ordered block per copy.
In irregular intermediate graphs, `-1` pads unavailable actions; mask these
slots before selecting an action.

`g.sector[node]` gives `(community, half)`, with dimension sizes
`g.sector_sizes == (3, 2)`. A pivot has `ALL` (`-1`) in the dimension where it
is shared. This denotes membership in every half, not a negative array index.
Hue and shade in the figure describe these sectors, not stochastic observations.

Run `uv run --extra plot python plot_graph.py` to regenerate the figure and
`uv run python -m unittest` to check the topology.

### Action correspondence across sectors

Let $\phi$ be the graph automorphism that rotates each community to the next
one in the ring. For every node $s$ and action $a$,

$$
\operatorname{neighbors}[\phi(s), a]
= \phi(\operatorname{neighbors}[s, a]).
$$

In other words, **acting and then rotating gives the same result as rotating
and then acting.** For example, action 3 crosses a community bridge from
node 2 to node 9. Rotating both endpoints gives the same action from node 7
to node 14.

Reflection reverses the ring and exchanges the two halves of each community.
The same equation holds at non-pivots. At a shared pivot, reflection swaps
the action blocks `(0, 1)` and `(2, 3)`, so the action on the left must also
be reflected: `0 ↔ 2` and `1 ↔ 3`.

## Last-token traversal baseline

```python
import numpy as np
from graph_agent import LastTokenAgent, rollout
from sector_graph import three_community_graph
from tokenizer import Tokenizer

g = three_community_graph()
# Red (0) or blue (1), sampled afresh on every visit, including the start.
p_blue = np.array([1.0, 0.75, 0.5])[g.sector[:, 0]]
color_probs = np.column_stack((1 - p_blue, p_blue))
tokenizer = Tokenizer(n_colors=2, n_slots=4)
agent = LastTokenAgent(tokenizer.vocab_size, np.random.default_rng(0))
traj = rollout(g, color_probs, agent, np.random.default_rng(1), tokenizer=tokenizer)
history = tokenizer.encode(traj.colors, traj.slots)
print(history[:5])  # first color, edge token, color, edge token, color

# Reuse this walk with a model supporting six colors, without sampling again.
larger = Tokenizer(n_colors=6, n_slots=4)
print(larger.encode(traj.colors, traj.slots)[:5])
```

The tokenizer reserves space for all supported colors, then all edge slots.
In the first vocabulary, slot 0 is token 2; in the larger one, it is token 6.
`traj.colors` and `traj.slots` store raw IDs so neither depends on that offset.
From a color-ending prefix the rollout samples a softmax over available edge
slots only. It appends the edge token, follows that
slot from the current node, and appends the color emitted by the destination.
`traj.nodes` records the hidden walk for inspection, not as input to the agent.
After 100 moves there are 201 tokens. Arrival colors are recorded, not
predicted during collection, so a future model can score them all after rollout.

The rollout passes the full prefix to select each action. The baseline uses
only its final color token; its embedding and readout are randomly initialized.

## Edge visitation frequency

![Edge visitation frequency across five rollouts on the three-community graph](edge-visits.png)

Run `uv run --extra plot python plot_graph.py --visits --seed 10` to reproduce
this example, chosen to show visits across all three communities. The seed
initializes the agent; a separate RNG seeded with `seed + 1` samples five
100-step rollouts from node 0. Darker, thicker edges account for a larger
share of the 500 moves. Traversals in opposite directions count toward the same
edge; the node colors still denote graph sectors, not visitation.

To plot your own rollouts on this topology, pass them to
`plot_graph(Path("my-visits.png"), trajectories)` from the `plot_graph` module.
