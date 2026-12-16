"""Public API: energy barriers of quantum codes, classical codes and Ising graphs, and walk checks."""
from dataclasses import dataclass, field

from .code import CSSCode, PauliCode
from .gf2 import bits
from .search import Space, bottleneck_search, check_walk


def _incidence(n, terms):
    """bit_syndrome for a CSS sector: e_q anticommutes with every term containing q."""
    out = [0] * n
    for a, t in enumerate(terms):
        for q in t:
            out[q] |= 1 << a
    return out


def css_space(code, error):
    """Space of pure ``error`` ('X' or 'Z') operators of a CSS code; moves are qubit indices."""
    if error == "X":
        trivial, detect = code.x_terms, code.z_terms
    elif error == "Z":
        trivial, detect = code.z_terms, code.x_terms
    else:
        raise ValueError("error must be 'X' or 'Z'")
    n = code.n
    return Space(n, [bits(t) for t in trivial], _incidence(n, detect),
                 [1 << q for q in range(n)], list(range(n)))


def pauli_space(code):
    """Space of all Pauli operators; moves are labels ``(qubit, 'X' | 'Y' | 'Z')``."""
    if isinstance(code, CSSCode):
        code = code.to_pauli()
    n = code.n
    bit_syn = [0] * (2 * n)
    for a, (x, z) in enumerate(code.terms):
        for q in range(n):
            if z >> q & 1:
                bit_syn[q] |= 1 << a          # X_q anticommutes with terms that have Z or Y at q
            if x >> q & 1:
                bit_syn[n + q] |= 1 << a      # Z_q anticommutes with terms that have X or Y at q
    moves, labels = [], []
    for q in range(n):
        for p, v in (("X", 1 << q), ("Z", 1 << (n + q)), ("Y", (1 << q) | (1 << (n + q)))):
            moves.append(v)
            labels.append((q, p))
    return Space(2 * n, [code.symplectic(x, z) for x, z in code.terms], bit_syn, moves, labels)


def classical_space(n, checks):
    """Space of bit-flip patterns of a classical code with parity checks ``checks`` (supports)."""
    return Space(n, [], _incidence(n, checks), [1 << j for j in range(n)], list(range(n)))


@dataclass
class BarrierResult:
    """``lower <= delta <= upper``, in numbers of violated terms (energy 2J per term for H = -J sum S_a).

    ``walk`` is a walk whose peak equals ``upper``; its labels are qubit indices for a CSS sector
    (``sector`` says which error type) and ``(qubit, Pauli)`` pairs for a general Pauli code.
    ``sectors`` holds the per-sector search results of a CSS code.
    """

    lower: int
    upper: int = None
    walk: list = None
    sector: str = None
    states: int = 0
    sectors: dict = field(default_factory=dict)

    @property
    def exact(self):
        return self.upper is not None and self.lower == self.upper


def energy_barrier(code, max_states=1_000_000, time_limit=None, mode="auto"):
    """Energy barrier of a :class:`CSSCode` or :class:`PauliCode`.

    For a CSS code (``mode='auto'`` or ``'css'``) the X- and Z-error sectors are searched separately
    and ``delta = min(delta_X, delta_Z)``. This is exact for CSS term lists: restricting every step
    of a walk to its X (or Z) part never increases the number of violated terms, and a nontrivial
    logical has a nontrivial X or Z part. ``mode='pauli'`` searches all Pauli operators instead
    (useful as a cross-check). ``max_states`` and ``time_limit`` apply to each sector.
    """
    if code.k == 0:
        raise ValueError("the code has no logical qubit (k = 0)")
    if isinstance(code, CSSCode) and mode in ("auto", "css"):
        rx = bottleneck_search(css_space(code, "X"), max_states, time_limit)
        cap = rx.upper if rx.exact else None
        rz = bottleneck_search(css_space(code, "Z"), max_states, time_limit, stop_above=cap)
        found = [(r.upper, s, r) for s, r in (("X", rx), ("Z", rz)) if r.upper is not None]
        upper, sector, best = min(found, key=lambda f: f[0]) if found else (None, None, None)
        return BarrierResult(lower=min(rx.lower, rz.lower), upper=upper,
                             walk=best.walk if best else None, sector=sector,
                             states=rx.states + rz.states, sectors={"X": rx, "Z": rz})
    if mode not in ("auto", "pauli"):
        raise ValueError("mode must be 'auto', 'css' or 'pauli'")
    r = bottleneck_search(pauli_space(code), max_states, time_limit)
    return BarrierResult(lower=r.lower, upper=r.upper, walk=r.walk, states=r.states)


def classical_barrier(n, checks, max_states=1_000_000, time_limit=None):
    """Barrier of a classical code: min over bit-flip walks from 0 to a nonzero codeword of the peak
    number of violated checks."""
    r = bottleneck_search(classical_space(n, checks), max_states, time_limit)
    if r.no_logical:
        raise ValueError("the code has no nonzero codeword")
    return BarrierResult(lower=r.lower, upper=r.upper, walk=r.walk, states=r.states)


def ising_barrier(num_vertices, edges, max_states=1_000_000, time_limit=None):
    """Energy barrier of the ferromagnetic Ising model on a connected graph.

    Single spin flips take the all-up state to the all-down state; the energy is the number of
    edges with unequal spins (repeat an edge to give it a larger integer weight). This is the
    classical barrier of the code whose checks are the edges.
    """
    adj = [set() for _ in range(num_vertices)]
    for u, v in edges:
        if u == v:
            raise ValueError("self-loops are not allowed")
        adj[u].add(v)
        adj[v].add(u)
    seen, stack = {0}, [0]
    while stack:
        for w in adj[stack.pop()] - seen:
            seen.add(w)
            stack.append(w)
    if len(seen) != num_vertices:
        raise ValueError("the graph must be connected")
    return classical_barrier(num_vertices, [tuple(e) for e in edges], max_states, time_limit)


def verify_walk(code, walk, sector=None):
    """Replay a logical error path and return its peak and whether it ends at a nontrivial logical.

    For a CSS code pass ``sector='X'`` or ``'Z'`` and a list of qubit indices (each step applies
    that Pauli to one qubit), or ``sector=None`` and ``(qubit, 'X' | 'Y' | 'Z')`` pairs. For a
    :class:`PauliCode` use the pairs. Applying the same single-qubit Pauli twice undoes it.
    """
    if sector is not None:
        if not isinstance(code, CSSCode):
            raise ValueError("sector is only defined for a CSS code")
        return check_walk(css_space(code, sector), walk)
    return check_walk(pauli_space(code), [(int(q), str(p).upper()) for q, p in walk])


def pauli_walk(pauli, order=None):
    """Walk that applies a Pauli string (e.g. a logical operator) one qubit at a time, in ``order``."""
    sites = [q for q, c in enumerate(pauli) if c.upper() != "I"]
    order = sites if order is None else list(order)
    if sorted(order) != sites:
        raise ValueError("order must list each non-identity site exactly once")
    return [(q, pauli[q].upper()) for q in order]
