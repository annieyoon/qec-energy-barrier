"""Code objects defined by a list of check terms.

A check term is one Hamiltonian term ``-J S_a``. Terms may be repeated or linearly dependent;
every listed term is counted separately when the energy (number of violated terms) is computed.
"""
from dataclasses import dataclass, field

from .gf2 import Basis, bits

_PAULI = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}


def _supports(terms, n):
    out = []
    for t in terms:
        s = tuple(sorted(set(int(q) for q in t)))
        if len(s) != len(list(t)):
            raise ValueError(f"term {t} repeats a qubit")
        if s and not 0 <= s[0] <= s[-1] < n:
            raise ValueError(f"term {t} has a qubit outside range({n})")
        out.append(s)
    return out


@dataclass
class CSSCode:
    """CSS code with X-type terms ``x_terms`` and Z-type terms ``z_terms`` (lists of qubit supports).

    ``coords`` optionally gives a 2D position for every qubit. It is stored for the user and is not
    used by the barrier search.
    """

    n: int
    x_terms: list
    z_terms: list
    coords: list = None
    check: bool = True
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.x_terms = _supports(self.x_terms, self.n)
        self.z_terms = _supports(self.z_terms, self.n)
        if self.coords is not None and len(self.coords) != self.n:
            raise ValueError("coords must have one entry per qubit")
        if self.check:
            zs = [bits(t) for t in self.z_terms]
            for t in self.x_terms:
                x = bits(t)
                for z in zs:
                    if (x & z).bit_count() & 1:
                        raise ValueError("an X term and a Z term anticommute")

    @property
    def k(self):
        return self.n - Basis(map(bits, self.x_terms)).rank - Basis(map(bits, self.z_terms)).rank

    def to_pauli(self):
        """The same term list as a :class:`PauliCode`."""
        terms = [(bits(t), 0) for t in self.x_terms] + [(0, bits(t)) for t in self.z_terms]
        return PauliCode(self.n, terms, coords=self.coords, check=False)


@dataclass
class PauliCode:
    """Code defined by commuting Pauli terms, each given as an ``(x, z)`` pair of bit integers.

    Use :func:`from_pauli_strings` to build one from strings such as ``"XZZXI"``.
    """

    n: int
    terms: list
    coords: list = None
    check: bool = True

    def __post_init__(self):
        self.terms = [(int(x), int(z)) for x, z in self.terms]
        if any((x | z) >> self.n for x, z in self.terms):
            raise ValueError(f"a term acts outside range({self.n})")
        if self.coords is not None and len(self.coords) != self.n:
            raise ValueError("coords must have one entry per qubit")
        if self.check:
            for i, (x1, z1) in enumerate(self.terms):
                for x2, z2 in self.terms[:i]:
                    if ((x1 & z2).bit_count() + (z1 & x2).bit_count()) & 1:
                        raise ValueError("two terms anticommute")

    def symplectic(self, x, z):
        """Pack an (x, z) pair into one 2n-bit integer: x in bits 0..n-1, z in bits n..2n-1."""
        return x | (z << self.n)

    @property
    def k(self):
        return self.n - Basis(self.symplectic(x, z) for x, z in self.terms).rank


def from_pauli_strings(strings, coords=None):
    """Build a :class:`PauliCode` from strings over ``IXYZ`` (qubit j = character j); signs are ignored."""
    strings = [s.strip().lstrip("+-").replace(" ", "") for s in strings]
    if not strings:
        raise ValueError("no terms")
    n = len(strings[0])
    terms = []
    for s in strings:
        if len(s) != n:
            raise ValueError("all strings must have the same length")
        x = z = 0
        for j, c in enumerate(s.upper()):
            if c not in _PAULI:
                raise ValueError(f"unknown Pauli {c!r}")
            a, b = _PAULI[c]
            x |= a << j
            z |= b << j
        terms.append((x, z))
    return PauliCode(n, terms, coords=coords)
