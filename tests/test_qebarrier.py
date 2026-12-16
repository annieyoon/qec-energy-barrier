"""Correctness tests on published codes and small generic examples. Run: python -m unittest -v"""
import itertools
import unittest

from qebarrier import (CSSCode, bivariate_bicycle_code, classical_barrier, energy_barrier,
                       from_pauli_strings, generalized_shor_code, hypergraph_product,
                       ising_barrier, pauli_walk, planar_surface_code, quilt_code,
                       repetition_checks, rotated_surface_code, tile_code, toric_code,
                       verify_walk)
from qebarrier.gf2 import Basis


def brute_force_barrier(code):
    """Independent reference: threshold flood fill over all 4^n Pauli operators (no quotient)."""
    n = code.n
    terms = code.terms
    def energy(x, z):
        return sum(((x & tz).bit_count() + (z & tx).bit_count()) & 1 for tx, tz in terms)
    stab = Basis(code.symplectic(x, z) for x, z in terms)
    ops = [(x, z) for x in range(1 << n) for z in range(1 << n)]
    E = {op: energy(*op) for op in ops}
    targets = {op for op in ops if E[op] == 0 and code.symplectic(*op) not in stab}
    steps = [(1 << q, 0) for q in range(n)] + [(0, 1 << q) for q in range(n)] + \
            [(1 << q, 1 << q) for q in range(n)]
    for t in sorted(set(E.values())):
        reach, stack = {(0, 0)}, [(0, 0)]
        while stack:
            x, z = stack.pop()
            for dx, dz in steps:
                nb = (x ^ dx, z ^ dz)
                if nb not in reach and E[nb] <= t:
                    reach.add(nb)
                    stack.append(nb)
        if reach & targets:
            return t
    return None


class KnownCodes(unittest.TestCase):
    def test_rotated_surface(self):
        for d in (3, 5, 9):
            c = rotated_surface_code(d)
            self.assertEqual((c.n, c.k, len(c.x_terms) + len(c.z_terms)), (d * d, 1, d * d - 1))
        r = energy_barrier(rotated_surface_code(5))
        self.assertEqual((r.lower, r.upper), (1, 1))

    def test_planar_surface(self):
        c = planar_surface_code(4)
        self.assertEqual((c.n, c.k), (16 + 9, 1))
        self.assertEqual(energy_barrier(c).upper, 1)

    def test_toric(self):
        for L in (3, 4, 5):
            c = toric_code(L)
            self.assertEqual((c.n, c.k), (2 * L * L, 2))
            r = energy_barrier(c)
            self.assertTrue(r.exact)
            self.assertEqual(r.upper, 2)

    def test_bivariate_bicycle_parameters(self):
        # [[72,12,6]] and [[144,12,12]] of Bravyi et al., Nature 627, 778 (2024)
        A, B = [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]
        for l, m in ((6, 6), (12, 6)):
            c = bivariate_bicycle_code(l, m, A, B)
            self.assertEqual((c.n, c.k), (2 * l * m, 12))

    def test_tile_parameters(self):
        # open tile codes of the [[288,8,12]] family (arXiv:2504.09171), supports f = 1 + x + x^-1 y^2,
        # g = 1 + y + x^-2 y^-1, normalised; parameters as in the public tilecodesim presets
        F = [(1, 0), (2, 0), (0, 2)]
        G = [(2, 1), (2, 2), (0, 0)]
        for L in (6, 12):
            c = tile_code(L, L, F, G)
            self.assertEqual((c.n, c.k), (2 * L * L, 8))

    def test_shor_code(self):
        c = generalized_shor_code(3, (3, 1), block_pairs=[(0, 1), (1, 2)])
        self.assertEqual((c.n, c.k, len(c.x_terms), len(c.z_terms)), (9, 1, 2, 6))

    def test_ising(self):
        path = [(i, i + 1) for i in range(5)]
        self.assertEqual(ising_barrier(6, path).upper, 1)
        cycle = path + [(5, 0)]
        self.assertEqual(ising_barrier(6, cycle).upper, 2)
        for n in (4, 5, 6):  # complete graph: every walk passes a set of size floor(n/2)
            K = list(itertools.combinations(range(n), 2))
            self.assertEqual(ising_barrier(n, K).upper, (n // 2) * ((n + 1) // 2))
        with self.assertRaises(ValueError):
            ising_barrier(4, [(0, 1), (2, 3)])

    def test_classical_repetition(self):
        self.assertEqual(classical_barrier(5, repetition_checks(5)).upper, 1)


class Engines(unittest.TestCase):
    def test_against_brute_force(self):
        codes = [
            from_pauli_strings(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]),   # [[5,1,3]]
            from_pauli_strings(["ZZI", "IZZ"]),                         # repetition
            from_pauli_strings(["XXXX", "ZZZZ"]),                       # [[4,2,2]]
            from_pauli_strings(["YYI", "ZZZ"]),                         # non-CSS terms
            toric_code(2).to_pauli(),
        ]
        for c in codes:
            with self.subTest(c=c.terms):
                r = energy_barrier(c)
                self.assertTrue(r.exact)
                self.assertEqual(r.upper, brute_force_barrier(c))

    def test_css_sectors_equal_pauli_search(self):
        for c in (toric_code(3), rotated_surface_code(3), generalized_shor_code(3, (2, 2))):
            self.assertEqual(energy_barrier(c).upper, energy_barrier(c, mode="pauli").upper)

    def test_walk_is_verified(self):
        c = toric_code(4)
        r = energy_barrier(c)
        chk = verify_walk(c, r.walk, sector=r.sector)
        self.assertTrue(chk.is_logical)
        self.assertEqual(chk.peak, r.upper)

    def test_walk_rejects_stabilizer_endpoint(self):
        c = rotated_surface_code(3)
        chk = verify_walk(c, list(c.x_terms[0]), sector="X")
        self.assertFalse(chk.is_logical)

    def test_pauli_walk_of_a_logical(self):
        c = from_pauli_strings(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"])
        chk = verify_walk(c, pauli_walk("XXXXX"))
        self.assertTrue(chk.is_logical)
        self.assertGreaterEqual(chk.peak, energy_barrier(c).upper)

    def test_budget_gives_lower_bound(self):
        c = toric_code(4)
        r = energy_barrier(c, max_states=3)
        self.assertLessEqual(r.lower, 2)
        self.assertIsNone(r.upper)

    def test_repeated_terms_count_twice(self):
        # every walk to 111 cuts the repeated check (0, 1) at some step
        self.assertEqual(classical_barrier(3, [(0, 1), (1, 2)]).upper, 1)
        self.assertEqual(classical_barrier(3, [(0, 1), (0, 1), (1, 2)]).upper, 2)
        # quantum: a repeated Z term is counted twice along an X-error walk
        c = CSSCode(3, [(0, 1, 2)], [(0, 1), (0, 1), (1, 2)])
        self.assertEqual(verify_walk(c, [2, 1, 0], sector="X").energies, [0, 1, 2, 0])


class Constructions(unittest.TestCase):
    def test_anticommuting_terms_rejected(self):
        with self.assertRaises(ValueError):
            CSSCode(2, [(0,)], [(0, 1), (0,)])
        with self.assertRaises(ValueError):
            from_pauli_strings(["XI", "ZI"])

    def test_hypergraph_product_counts(self):
        h = [(0, 1), (1, 2), (0, 2, 3)]
        c = hypergraph_product(4, h, 4, h)
        self.assertEqual((c.n, len(c.x_terms), len(c.z_terms)), (16 + 9, 12, 12))

    def test_quilt_structure(self):
        # A: a triangle with its face; G: a path on three vertices (generic small inputs)
        A_edges, faces = [(0, 1), (1, 2), (0, 2)], [[0, 1, 2]]
        G_edges = [(0, 1), (1, 2)]
        c = quilt_code(3, A_edges, faces, 3, G_edges)
        self.assertEqual(c.n, 3 * 3 + 3 * 2)
        self.assertEqual(len(c.x_terms), 3 * 2)
        self.assertEqual(len(c.z_terms), 3 * 3 + 1 * 2)
        with self.assertRaises(ValueError):                    # a non-cycle "face" breaks commutation
            quilt_code(3, A_edges, [[0, 1]], 3, G_edges)

    def test_shor_blocks_coords(self):
        c = generalized_shor_code(4, (2, 3))
        self.assertEqual((c.n, len(c.x_terms), len(c.z_terms)), (24, 6, 4 * 7))
        self.assertEqual(len(set(c.coords)), c.n)

    def test_tile_removal_and_sites(self):
        F, G = [(1, 0), (2, 0), (0, 2)], [(2, 1), (2, 2), (0, 0)]
        c = tile_code(6, 6, F, G, removed=[(0, 0, 0)])
        self.assertEqual(c.n, 71)
        self.assertNotIn((0, 0, 0), c.meta["sites"])
        with self.assertRaises(ValueError):                    # this removal breaks commutation
            tile_code(6, 6, F, G, removed=[(5, 5, 1)])


if __name__ == "__main__":
    unittest.main()
