"""Undirected graphs built from cyclic copies with shared pivot nodes."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


ALL = -1  # A sector coordinate shared by all copies along that dimension.


@dataclass
class SectorGraph:
    neighbors: np.ndarray  # [node, local action]; -1 pads shorter rows.
    sector: np.ndarray  # [node, dimension], outermost dimension first.
    sector_sizes: tuple[int, ...]

    @classmethod
    def from_edges(cls, n: int, edges: Iterable[tuple[int, int]]) -> "SectorGraph":
        """Start with n nodes and no sector dimensions."""
        return cls._build(np.empty((n, 0), dtype=int), (), edges)

    @classmethod
    def _build(cls, sector, sector_sizes, edges):
        adj = [set() for _ in sector]
        for u, v in edges:
            if not (0 <= u < len(adj) and 0 <= v < len(adj)) or u == v:
                raise ValueError(f"invalid undirected edge: {(u, v)}")
            adj[u].add(v)
            adj[v].add(u)
        degree = max(map(len, adj), default=0)
        neighbors = np.full((len(adj), degree), -1, dtype=int)
        for u, row in enumerate(adj):
            neighbors[u, :len(row)] = sorted(row)
        return cls(neighbors, sector, sector_sizes)

    def edges(self):
        """Yield each undirected edge once (and skip padding)."""
        for u, row in enumerate(self.neighbors):
            for v in row:
                if u < v:
                    yield u, v

    def tile(self, k: int, pivots=(), edges=()) -> "SectorGraph":
        """Share pivots, and connect u in each copy to v in the next for each (u,v).

        Copy 0 keeps the input IDs. Later copies append non-pivots in input
        order. Repeated undirected edges coalesce (notably for k=2).
        """
        n = len(self.sector)
        pivots = set(pivots)
        edges = tuple(edges)
        if k < 1 or not pivots <= set(range(n)):
            raise ValueError("expected positive k and pivot IDs in the input graph")
        if any(not (0 <= u < n and 0 <= v < n) for u, v in edges):
            raise ValueError("bridge endpoints must be input node IDs")

        copies = []
        addresses = []
        for i in range(k):
            ids = []
            for u, old in enumerate(self.sector):
                if i and u in pivots:
                    ids.append(copies[0][u])
                else:
                    ids.append(len(addresses))
                    addresses.append((ALL if u in pivots else i, *old))
            copies.append(ids)

        tiled_edges = []
        internal = list(self.edges())
        for i, ids in enumerate(copies):
            following = copies[(i + 1) % k]
            tiled_edges.extend((ids[u], ids[v]) for u, v in internal)
            tiled_edges.extend((ids[u], following[v]) for u, v in edges)

        sizes = (k, *self.sector_sizes)
        sector = np.asarray(addresses, dtype=int).reshape(len(addresses), len(sizes))
        return self._build(sector, sizes, tiled_edges)


def three_community_graph() -> SectorGraph:
    """Build three five-node communities with one edge between each pair."""
    pivot, internal, boundary = range(3)
    seed = SectorGraph.from_edges(3, [(pivot, internal), (pivot, boundary), (internal, boundary)])
    community = seed.tile(2, pivots=[pivot], edges=[(internal, internal), (internal, boundary)])
    # The two boundary nodes (2 and its copy, 4) each need one external edge.
    return community.tile(3, edges=[(boundary, 4)])
