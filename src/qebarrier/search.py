"""Bottleneck search for energy barriers and verification of explicit walks.

Everything is phrased on a *space*: vectors in GF(2)^nbits, a subspace of trivial operators
(stabilizers, which commute with every term and so never change the energy), and a set of
single-site moves. The energy of a vector is the number of terms it anticommutes with, i.e. the
weight of its syndrome. The barrier is

    min over walks 0 = v_0, v_1, ..., v_t (each step adds one move) ending at a nontrivial logical
    of max_i energy(v_i),

where a nontrivial logical is a vector with zero syndrome that is not a trivial operator
(Bravyi and Terhal, New J. Phys. 11, 043029 (2009), arXiv:0810.1983).

Walks of operators and walks of cosets modulo the trivial subspace have the same energies, so the
search runs on cosets: a minimax (bottleneck) Dijkstra from the zero coset that stops at the first
nonzero coset with zero syndrome.
"""
import time
from dataclasses import dataclass

from .gf2 import Basis


@dataclass
class Space:
    nbits: int
    trivial: list       # generators of the trivial subspace (int vectors)
    bit_syndrome: list  # bit_syndrome[j] = syndrome (int over terms) of the unit vector e_j
    moves: list         # int vectors of the single-site moves
    labels: list        # user-facing label of each move

    def syndrome(self, v):
        s = 0
        while v:
            low = v & -v
            s ^= self.bit_syndrome[low.bit_length() - 1]
            v ^= low
        return s


@dataclass
class SearchResult:
    """``lower <= barrier <= upper``; ``upper`` is None when no walk was found.

    ``walk`` lists the move labels of a walk whose peak energy is ``upper``. ``no_logical`` is True
    when the search proved that there is no nontrivial logical (k = 0).
    """

    lower: int
    upper: int = None
    walk: list = None
    states: int = 0
    no_logical: bool = False

    @property
    def exact(self):
        return self.upper is not None and self.lower == self.upper


def bottleneck_search(space, max_states=1_000_000, time_limit=None, stop_above=None):
    """Barrier of ``space`` by a threshold sweep over cosets of the trivial subspace.

    For t = 0, 1, 2, ... (only the energies that occur), the set of cosets reachable from 0 through
    cosets of energy <= t is closed by breadth-first search; the first t whose closure contains a
    nonzero coset with zero syndrome is the barrier, and the search tree gives a walk with that peak.
    Only reached cosets are stored, so memory is proportional to the number of states reported.

    Returns early with a certified lower bound ``lower = t`` when more than ``max_states`` cosets
    are stored, when ``time_limit`` seconds have passed, or when t exceeds ``stop_above``: every
    closure below t was completed without meeting a nontrivial logical.
    """
    basis = Basis(space.trivial)
    moves, seen = [], set()
    for i, m in enumerate(space.moves):
        r = basis.reduce(m)
        if r and r not in seen:  # a move inside the trivial subspace never changes the coset
            seen.add(r)
            moves.append((r, space.syndrome(m), i))
    t0 = time.monotonic()
    synd, parent = {0: 0}, {0: None}  # coset -> syndrome, coset -> (parent coset, move index)

    def walk_to(s):
        walk = []
        while parent[s] is not None:
            s, i = parent[s]
            walk.append(space.labels[i])
        return walk[::-1]

    t = 0
    while True:
        if stop_above is not None and t > stop_above:
            return SearchResult(lower=t, states=len(synd))
        frontier, blocked = list(synd), None  # re-expand everything: cut-off neighbours may now pass
        while frontier:
            nxt = []
            for s in frontier:
                sy = synd[s]
                for r, ms, i in moves:
                    u = s ^ r
                    if u in synd:
                        continue
                    us = sy ^ ms
                    e = us.bit_count()
                    if e > t:
                        blocked = e if blocked is None else min(blocked, e)
                        continue
                    synd[u], parent[u] = us, (s, i)
                    if not us:
                        return SearchResult(lower=t, upper=t, walk=walk_to(u), states=len(synd))
                    nxt.append(u)
                if len(synd) > max_states or (time_limit is not None
                                              and time.monotonic() - t0 > time_limit):
                    return SearchResult(lower=t, states=len(synd))
            frontier = nxt
        if blocked is None:
            return SearchResult(lower=t, states=len(synd), no_logical=True)
        t = blocked


@dataclass
class WalkCheck:
    peak: int           # maximum number of violated terms along the walk (start and end included)
    energies: list      # energy after each step, starting with 0 for the empty operator
    is_logical: bool    # the final operator has zero syndrome and is not a trivial operator


def check_walk(space, walk):
    """Replay a walk given as move labels from the zero operator and report its energies."""
    index = {lab: i for i, lab in enumerate(space.labels)}
    v = s = 0
    energies = [0]
    for lab in walk:
        if lab not in index:
            raise ValueError(f"{lab!r} is not a single-site move of this space")
        i = index[lab]
        v ^= space.moves[i]
        s ^= space.syndrome(space.moves[i])
        energies.append(s.bit_count())
    is_logical = s == 0 and Basis(space.trivial).reduce(v) != 0
    return WalkCheck(peak=max(energies), energies=energies, is_logical=is_logical)
