import unittest

import numpy as np

from graph_agent import LastTokenAgent, Trajectory, edge_frequencies, rollout
from sector_graph import SectorGraph, three_community_graph
from tokenizer import Tokenizer


class GraphAgentTests(unittest.TestCase):
    def test_edge_frequencies_pool_moves_not_rollout_boundaries(self):
        walks = [Trajectory(np.zeros(len(nodes), int), np.zeros(len(nodes) - 1, int), np.array(nodes))
                 for nodes in ([0, 1, 0, 1], [2, 1])]
        self.assertEqual(edge_frequencies(walks), {(0, 1): 0.75, (1, 2): 0.25})
        with self.assertRaisesRegex(ValueError, "at least one move"):
            edge_frequencies([])

    def test_embedding_uses_only_last_token(self):
        agent = LastTokenAgent(6, np.random.default_rng(0))
        for prefix in ([3], [1, 3], [0, 2, 1, 3]):
            np.testing.assert_array_equal(agent(prefix), agent.embedding[3] @ agent.readout)

    def test_one_action_call_per_move_and_hidden_walk(self):
        graph = SectorGraph.from_edges(3, [(0, 1), (0, 2)])
        # A different deterministic color for each node makes arrivals observable.
        color_probs = np.eye(3)
        prefixes = []

        def agent(history):
            prefixes.append(history.tolist())
            # Ignore the extra color, extra slot, and padded slots.
            return np.array([3000., 3000., 3000., 3000., 1000., 2000., 3000.])

        tokenizer = Tokenizer(n_colors=4, n_slots=3)
        traj = rollout(graph, color_probs, agent, np.random.default_rng(1),
                       tokenizer=tokenizer, steps=3)
        self.assertEqual(traj.nodes.tolist(), [0, 2, 0, 2])
        self.assertEqual(traj.slots.tolist(), [1, 0, 1])
        history = tokenizer.encode(traj.colors, traj.slots)
        self.assertEqual(history.tolist(), [0, 5, 2, 4, 0, 5, 2])
        self.assertEqual(prefixes, [history[:i].tolist() for i in (1, 3, 5)])
        larger = Tokenizer(n_colors=6, n_slots=3)
        self.assertEqual(larger.encode(traj.colors, traj.slots).tolist(), [0, 7, 2, 6, 0, 7, 2])

    def test_insufficient_vocabulary(self):
        graph = three_community_graph()
        colors = np.full((15, 2), 0.5)
        rng = np.random.default_rng(1)
        for tokenizer in (Tokenizer(1, 4), Tokenizer(2, 3)):
            with self.assertRaisesRegex(ValueError, "tokenizer must support"):
                rollout(graph, colors, LastTokenAgent(6, rng), rng, tokenizer=tokenizer)

    def test_stochastic_traversal_on_experiment_graph(self):
        g = three_community_graph()
        p_blue = np.array([1., 0.75, 0.5])[g.sector[:, 0]]
        colors = np.column_stack((1 - p_blue, p_blue))
        tokenizer = Tokenizer(2, 4)
        agent = LastTokenAgent(tokenizer.vocab_size, np.random.default_rng(0))
        traj = rollout(g, colors, agent, np.random.default_rng(1), tokenizer=tokenizer)
        self.assertEqual(tokenizer.encode(traj.colors, traj.slots).shape, (201,))
        slots = traj.slots
        self.assertTrue(np.all((slots >= 0) & (slots < 4)))
        np.testing.assert_array_equal(g.neighbors[traj.nodes[:-1], slots], traj.nodes[1:])
        observed = traj.colors
        self.assertTrue(np.all(observed[p_blue[traj.nodes] == 1.] == 1))
        self.assertTrue(any(len(set(observed[traj.nodes == n])) == 2 for n in traj.nodes))

    def test_empty_walk_and_dead_end(self):
        graph = SectorGraph.from_edges(1, [])
        rng = np.random.default_rng(0)
        agent = LastTokenAgent(1, rng)
        tokenizer = Tokenizer(1, 0)
        traj = rollout(graph, [[1.]], agent, rng, tokenizer=tokenizer, steps=0)
        self.assertEqual(tokenizer.encode(traj.colors, traj.slots).tolist(), [0])
        self.assertEqual(traj.nodes.tolist(), [0])
        with self.assertRaisesRegex(ValueError, "no outgoing edge"):
            rollout(graph, [[1.]], agent, rng, tokenizer=tokenizer, steps=1)
