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
