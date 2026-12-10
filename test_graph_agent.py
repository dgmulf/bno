import unittest

import numpy as np

from graph_agent import LastTokenAgent, Trajectory, edge_frequencies, rollout
from sector_graph import SectorGraph, three_community_graph


class GraphAgentTests(unittest.TestCase):
    def test_edge_frequencies_pool_moves_not_rollout_boundaries(self):
        walks = [Trajectory(history=np.zeros(2 * len(nodes) - 1, dtype=int), nodes=np.array(nodes))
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
            # Color tokens and padded slots must never be sampled.
            return np.array([3000., 3000., 3000., 1000., 2000.])

        traj = rollout(graph, color_probs, agent, np.random.default_rng(1), steps=3)
        self.assertEqual(traj.nodes.tolist(), [0, 2, 0, 2])
        self.assertEqual(traj.history.tolist(), [0, 4, 2, 3, 0, 4, 2])
        self.assertEqual(prefixes, [traj.history[:i].tolist() for i in (1, 3, 5)])

    def test_stochastic_traversal_on_experiment_graph(self):
        g = three_community_graph()
        p_blue = np.array([1., 0.75, 0.5])[g.sector[:, 0]]
        colors = np.column_stack((1 - p_blue, p_blue))
        agent = LastTokenAgent(6, np.random.default_rng(0))
        traj = rollout(g, colors, agent, np.random.default_rng(1))
        self.assertEqual(traj.history.shape, (201,))
        slots = traj.history[1::2] - 2
        self.assertTrue(np.all((slots >= 0) & (slots < 4)))
        np.testing.assert_array_equal(g.neighbors[traj.nodes[:-1], slots], traj.nodes[1:])
        observed = traj.history[::2]
        self.assertTrue(np.all(observed[p_blue[traj.nodes] == 1.] == 1))
        self.assertTrue(any(len(set(observed[traj.nodes == n])) == 2 for n in traj.nodes))

    def test_empty_walk_and_dead_end(self):
        graph = SectorGraph.from_edges(1, [])
        rng = np.random.default_rng(0)
        agent = LastTokenAgent(1, rng)
        traj = rollout(graph, [[1.]], agent, rng, steps=0)
        self.assertEqual(traj.history.tolist(), [0])
        self.assertEqual(traj.nodes.tolist(), [0])
        with self.assertRaisesRegex(ValueError, "no outgoing edge"):
            rollout(graph, [[1.]], agent, rng, steps=1)
