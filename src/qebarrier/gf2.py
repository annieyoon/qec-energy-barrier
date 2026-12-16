"""Linear algebra over GF(2) with vectors stored as Python integers (bit j = coordinate j)."""


def bits(support):
    """Integer with the bits of ``support`` (an iterable of indices) set."""
    v = 0
    for j in support:
        v ^= 1 << j
    return v


def support(v):
    """Sorted list of the set bits of ``v``."""
    out = []
    while v:
        low = v & -v
        out.append(low.bit_length() - 1)
        v ^= low
    return out


class Basis:
    """Row space in reduced row echelon form.

    Every stored row has a pivot bit that no other stored row contains, so ``reduce`` is a single
    pass and is linear: ``reduce(a ^ b) == reduce(a) ^ reduce(b)``. Two vectors are in the same
    coset of the row space iff their reductions are equal.
    """

    def __init__(self, rows=()):
        self.rows = {}  # pivot -> row
        for r in rows:
            self.add(r)

    def reduce(self, v):
        for p, r in self.rows.items():
            if v >> p & 1:
                v ^= r
        return v

    def add(self, v):
        """Insert ``v``; return False if it was already in the span."""
        v = self.reduce(v)
        if not v:
            return False
        p = v.bit_length() - 1
        for q, r in self.rows.items():
            if r >> p & 1:
                self.rows[q] = r ^ v
        self.rows[p] = v
        return True

    def __contains__(self, v):
        return self.reduce(v) == 0

    @property
    def rank(self):
        return len(self.rows)


def rank(rows):
    return Basis(rows).rank
