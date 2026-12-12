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
        adj = [set() for _ in range(n)]
        for u, v in edges:
            if not (0 <= u < len(adj) and 0 <= v < len(adj)) or u == v:
                raise ValueError(f"invalid undirected edge: {(u, v)}")
            adj[u].add(v)
            adj[v].add(u)
        return cls._build(np.empty((n, 0), dtype=int), (), [sorted(row) for row in adj])

    @classmethod
    def _build(cls, sector, sector_sizes, adj):
        degree = max(map(len, adj), default=0)
        neighbors = np.full((len(adj), degree), -1, dtype=int)
        for u, row in enumerate(adj):
            neighbors[u, :len(row)] = row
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
        Non-pivots keep inherited slots, then add bridges in input order.
        Pivots list fixed neighbors first, then one action block per copy.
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

        # Define each action by its original destination and relative copy.
        # Rebuilding from undirected edges would lose the order at one endpoint.
        actions = [[(v, 0) for v in row if v >= 0] for row in self.neighbors]
        for u, v in edges:
            if u == v and (k == 1 or u in pivots):
                raise ValueError(f"invalid undirected edge: {(u, v)}")
            actions[u].append((v, 1))
            actions[v].append((u, -1))

        adj = [[] for _ in addresses]
        for u, row in enumerate(actions):
            if u in pivots:
                # A shared source has no relative copy. Group by destination copy.
                fixed = [v for v, _ in row if v in pivots]
                block = [v for v, _ in row if v not in pivots]
                targets = fixed + [ids[v] for ids in copies for v in block]
                adj[u] = list(dict.fromkeys(targets))
            else:
                for i, ids in enumerate(copies):
                    targets = [copies[(i + offset) % k][v] for v, offset in row]
                    adj[ids[u]] = list(dict.fromkeys(targets))

        sizes = (k, *self.sector_sizes)
        sector = np.asarray(addresses, dtype=int).reshape(len(addresses), len(sizes))
        return self._build(sector, sizes, adj)


def three_community_graph() -> SectorGraph:
    """Build three five-node communities with one edge between each pair."""
    pivot, internal, boundary = range(3)
    seed = SectorGraph.from_edges(3, [(pivot, internal), (pivot, boundary), (internal, boundary)])
    community = seed.tile(2, pivots=[pivot], edges=[(internal, internal), (internal, boundary)])
    # The two boundary nodes (2 and its copy, 4) each need one external edge.
    return community.tile(3, edges=[(boundary, 4)])
