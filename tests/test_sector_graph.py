import unittest
from collections import Counter
from itertools import combinations

import numpy as np

from sector_graph import ALL, SectorGraph, three_community_graph


class SectorGraphTests(unittest.TestCase):
    def test_shared_pivot_and_wraparound(self):
        seed = SectorGraph.from_edges(2, [(0, 1)])
        wheel = seed.tile(4, pivots=[0], edges=[(1, 1)])
        self.assertEqual(wheel.sector[:, 0].tolist(), [ALL, 0, 1, 2, 3])
        self.assertEqual(set(wheel.edges()), {
            (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (1, 4),
        })
        for i in range(4):
            # Even at wraparound, the same actions go to the hub, next, previous.
            np.testing.assert_array_equal(
                wheel.neighbors[i + 1], [0, 1 + (i + 1) % 4, 1 + (i - 1) % 4, -1]
            )

    def test_pivot_blocks_and_fixed_slots(self):
        seed = SectorGraph.from_edges(4, [(0, 1), (1, 2)])
        g = seed.tile(3, pivots=[1, 2], edges=[(3, 1)])
        # Pivot 2 is fixed. Pivot 1 reaches nodes 0 and 3 in each copy,
        # including the new edge whose pivot endpoint was listed second.
        np.testing.assert_array_equal(g.neighbors[1], [2, 0, 3, 4, 5, 6, 7])
        for u in (0, 3, 4, 5, 6, 7):
            self.assertEqual(g.neighbors[u, 0], 1)

    def test_actions_under_rotation_and_reflection(self):
        g = three_community_graph()
        nodes = np.arange(15)
        rotation = (nodes + 5) % 15
        np.testing.assert_array_equal(g.neighbors[rotation], rotation[g.neighbors])

        # Reflection reverses the community ring and exchanges the two halves.
        reflection = (-(nodes // 5) % 3) * 5 + np.array([0, 3, 4, 1, 2])[nodes % 5]
        expected = reflection[g.neighbors]
        expected[::5] = expected[::5, [2, 3, 0, 1]]  # swap blocks only at pivots
        np.testing.assert_array_equal(g.neighbors[reflection], expected)

    def test_retiling_preserves_inherited_slots(self):
        seed = SectorGraph.from_edges(2, [(0, 1)])
        wheel = seed.tile(4, pivots=[0], edges=[(1, 1)])
        tiled = wheel.tile(3, edges=[(1, 2)])
        for offset in (0, 5, 10):
            for u, row in enumerate(wheel.neighbors):
                inherited = row[row >= 0]
                np.testing.assert_array_equal(
                    tiled.neighbors[offset + u, :len(inherited)], inherited + offset
                )

    def test_three_community_graph(self):
        g = three_community_graph()
        self.assertEqual(g.sector_sizes, (3, 2))
        self.assertEqual(g.neighbors.shape, (15, 4))
        for u, row in enumerate(g.neighbors):
            self.assertEqual(len(set(row)), 4)
            for v in row:
                self.assertTrue(0 <= v < 15 and u != v)
                self.assertIn(u, g.neighbors[v])
        counts = Counter(tuple(sorted((g.sector[u, 0], g.sector[v, 0])))
                         for u, v in g.edges())
        for a, b in combinations(range(3), 2):
            self.assertEqual(counts[a, b], 1)
        for outer in range(3):
            self.assertEqual(counts[outer, outer], 9)
            halves = g.sector[g.sector[:, 0] == outer, 1]
            np.testing.assert_array_equal(halves, [ALL, 0, 0, 1, 1])
