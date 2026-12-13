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
Hue and shade in the figure describe these sectors, not the observed colors.

Run `uv run --extra plot python plot_graph.py` to regenerate the figure and
`uv run python -m unittest tests.test_sector_graph` to check the topology.

### Action correspondence across sectors

Let $\phi$ be the graph automorphism that rotates each community to the next
one in the ring. For every node $s$ and action $a$,

$$
\mathrm{neighbors}[\phi(s), a]
= \phi(\mathrm{neighbors}[s, a]).
$$

In other words, **acting and then rotating gives the same result as rotating
and then acting.** For example, action 3 crosses a community bridge from
node 2 to node 9. Rotating both endpoints gives the same action from node 7
to node 14.

Reflection reverses the ring and exchanges the two halves of each community.
The same equation holds at non-pivots. At a shared pivot, reflection swaps
the action blocks `(0, 1)` and `(2, 3)`, so the action on the left must also
be reflected: `0 ↔ 2` and `1 ↔ 3`.

## Transformer traversal

```python
import numpy as np
import torch
from graph_agent import TransformerAgent, community_colors, rollout
from sector_graph import three_community_graph
from tokenizer import Tokenizer

g = three_community_graph()
color_probs = community_colors(g)
tokenizer = Tokenizer(n_colors=2, n_slots=4)
torch.manual_seed(0)
agent = TransformerAgent(tokenizer.vocab_size).eval()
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

Community 0 is red (0) and community 1 is blue (1). In community 2, the pivot
and first half are red and the second half is blue. This gives 8 red and 7 blue
nodes, with a fixed color on every visit.

From a color-ending prefix the rollout samples a softmax over available edge
slots only. It appends the edge token, follows that
slot from the current node, and appends the color emitted by the destination.
`traj.nodes` records the hidden walk for inspection, not as input to the agent.
After 100 moves there are 201 tokens. The transformer uses two causal attention
blocks by default, with rotary positions and a dense feedforward network.
Each rollout starts a fresh KV cache and processes only the new tokens at each
move. Pass `None` instead of the agent for uniform sampling over available slots.

## Color prediction

Run `uv run python train.py --save agent.pt` to train one model (omit `--save`
to report metrics only). The default `--seed 0` reproduces a fixed dataset of
100-move uniform walks: 512 training, 64 validation and 64 test trajectories.
In all three splits, each walk starts independently at a uniformly sampled
node. The model sees only its color, not the node ID. `rollout_batch` advances
all walks together, one move at a time. Before splitting, training checks
128-bit BLAKE2b hashes of complete node paths and, separately, complete token
histories. A repeated hash stops training without resampling and reports the
two rollout indices. Shared subpaths are allowed.
Only the training rows are shuffled between epochs.

The model predicts the first color from learned logits shared across walks,
then predicts each subsequent color using the prefix through the preceding
edge. Cross-entropy scores all 101 observations and normalizes over colors
only. This objective does not train the edge readout to choose actions.
After 10 epochs, the script restores the highest validation accuracy checkpoint
(lower cross-entropy breaks ties) and evaluates it on the test set. To use it
in the example above, insert
`agent.load_state_dict(torch.load("agent.pt", weights_only=True))` before `rollout`.

The script also reports test accuracy for always predicting the most frequent
color in the training walks.

## Edge visitation frequency

![Edge visitation frequency across five rollouts on the three-community graph](edge-visits.png)

Run `uv run --extra plot python plot_graph.py --visits --seed 10` to reproduce
this example, chosen to show visits across all three communities. The seed
initializes an untrained transformer; a separate RNG seeded with `seed + 1` samples five
100-step rollouts from node 0. Darker, thicker edges account for a larger
share of the 500 moves. Traversals in opposite directions count toward the same
edge; the node colors still denote graph sectors, not visitation.

To plot your own rollouts on this topology, pass them to
`plot_graph(Path("my-visits.png"), trajectories)` from the `plot_graph` module.
