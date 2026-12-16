"""Code constructions. Every function returns a :class:`~qebarrier.code.CSSCode`.

Literature constructions carry their reference in the docstring. ``quilt_code`` and
``generalized_shor_code`` are constructions used in the accompanying thesis. They take all of
their structure (graphs, faces, block sizes, block pairs) from the caller.
"""
from itertools import combinations

from .code import CSSCode


# --------------------------------------------------------------------------- classical seeds

def repetition_checks(n, periodic=False):
    """Parity checks (supports) of the length-``n`` repetition code: (i, i+1), and (n-1, 0) if periodic."""
    if n < 2:
        raise ValueError("n must be at least 2")
    checks = [(i, i + 1) for i in range(n - 1)]
    if periodic:
        checks.append((n - 1, 0) if n > 2 else (0, 1))
    return checks


# --------------------------------------------------------------------------- product codes

def hypergraph_product(n1, checks1, n2, checks2):
    """Hypergraph product of two classical codes.

    J.-P. Tillich and G. Zemor, "Quantum LDPC codes with positive rate and minimum distance
    proportional to n^{1/2}", IEEE Trans. Inf. Theory 60, 1193 (2014), doi:10.1109/TIT.2013.2292061,
    arXiv:0903.0566.

    ``checks_i`` lists the supports of the rows of H_i (bits ``0..n_i-1``). With m_i = len(checks_i),
    H_X = [H1 (x) I_{n2} | I_{m1} (x) H2^T] and H_Z = [I_{n1} (x) H2 | H1^T (x) I_{m2}].
    Qubits: (v1, v2) -> v1*n2 + v2, then (c1, c2) -> n1*n2 + c1*m2 + c2. X term (c1, v2), Z term (v1, c2).
    ``coords`` places bit i at 2i and check i at 2i+1 along each axis.
    """
    m1, m2 = len(checks1), len(checks2)
    vv = lambda v1, v2: v1 * n2 + v2
    cc = lambda c1, c2: n1 * n2 + c1 * m2 + c2
    bits_of2 = [[c for c in range(m2) if v in checks2[c]] for v in range(n2)]
    bits_of1 = [[c for c in range(m1) if v in checks1[c]] for v in range(n1)]
    x_terms = [[vv(v1, v2) for v1 in checks1[c1]] + [cc(c1, c2) for c2 in bits_of2[v2]]
               for c1 in range(m1) for v2 in range(n2)]
    z_terms = [[vv(v1, v2) for v2 in checks2[c2]] + [cc(c1, c2) for c1 in bits_of1[v1]]
               for v1 in range(n1) for c2 in range(m2)]
    coords = ([(2 * v1, 2 * v2) for v1 in range(n1) for v2 in range(n2)]
              + [(2 * c1 + 1, 2 * c2 + 1) for c1 in range(m1) for c2 in range(m2)])
    return CSSCode(n1 * n2 + m1 * m2, x_terms, z_terms, coords=coords)


def toric_code(L):
    """Kitaev's toric code [[2L^2, 2, L]] as the hypergraph product of two periodic repetition codes.

    A. Yu. Kitaev, "Fault-tolerant quantum computation by anyons", Ann. Phys. 303, 2 (2003),
    doi:10.1016/S0003-4916(02)00018-0, arXiv:quant-ph/9707021.
    """
    rep = repetition_checks(L, periodic=True)
    return hypergraph_product(L, rep, L, rep)


def planar_surface_code(L):
    """Planar surface code [[L^2 + (L-1)^2, 1, L]] as the hypergraph product of two open repetition codes.

    S. B. Bravyi and A. Yu. Kitaev, "Quantum codes on a lattice with boundary",
    arXiv:quant-ph/9811052 (1998).
    """
    rep = repetition_checks(L)
    return hypergraph_product(L, rep, L, rep)


def rotated_surface_code(d):
    """Rotated surface code [[d^2, 1, d]] with one data qubit per site of the open d x d grid.

    H. Bombin and M. A. Martin-Delgado, "Optimal resources for topological two-dimensional
    stabilizer codes: Comparative study", Phys. Rev. A 76, 012305 (2007), arXiv:quant-ph/0703272;
    D. Horsman, A. G. Fowler, S. Devitt and R. Van Meter, "Surface code quantum computing by
    lattice surgery", New J. Phys. 14, 123011 (2012), arXiv:1111.4022.

    Qubit (x, y) -> x*d + y. Squares with corners {i, i+1} x {j, j+1}, -1 <= i, j < d: a square with
    four corners on the grid is an X term if i + j is even and a Z term otherwise; a two-corner
    square is kept as an X term on the boundaries i = -1, d-1 when i + j is even and as a Z term on
    the boundaries j = -1, d-1 when i + j is odd.
    """
    if d < 2:
        raise ValueError("d must be at least 2")
    idx = lambda x, y: x * d + y
    x_terms, z_terms = [], []
    for i in range(-1, d):
        for j in range(-1, d):
            sup = [idx(x, y) for x in (i, i + 1) for y in (j, j + 1) if 0 <= x < d and 0 <= y < d]
            even = (i + j) % 2 == 0
            if len(sup) == 4:
                (x_terms if even else z_terms).append(sup)
            elif len(sup) == 2:
                if i in (-1, d - 1) and even:
                    x_terms.append(sup)
                elif j in (-1, d - 1) and not even:
                    z_terms.append(sup)
    coords = [(x, y) for x in range(d) for y in range(d)]
    return CSSCode(d * d, x_terms, z_terms, coords=coords)


def bivariate_bicycle_code(l, m, A, B, placement=None):
    """Bivariate bicycle code with H_X = [A | B] and H_Z = [B^T | A^T].

    S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall and T. J. Yoder, "High-threshold and
    low-overhead fault-tolerant quantum memory", Nature 627, 778 (2024),
    doi:10.1038/s41586-024-07107-7, arXiv:2308.07915.

    ``A`` and ``B`` are lists of exponents ``(p, q)`` of monomials x^p y^q on Z_l x Z_m; the matrix of
    x^p y^q has a 1 in row z and column z + (p, q). Qubits: L_z -> z1*m + z2, R_z -> l*m + z1*m + z2.
    ``placement(block, (z1, z2)) -> (x, y)`` with block 'L' or 'R' sets ``coords`` (optional).
    """
    def mono(z, p, q, sign=1):
        return ((z[0] + sign * p) % l) * m + (z[1] + sign * q) % m

    def row(z, P, sign, offset):  # mod-2 sum of the monomial rows
        cols = {}
        for p, q in P:
            c = offset + mono(z, p, q, sign)
            cols[c] = cols.get(c, 0) ^ 1
        return [c for c, b in cols.items() if b]

    zs = [(a, b) for a in range(l) for b in range(m)]
    lm = l * m
    x_terms = [row(z, A, 1, 0) + row(z, B, 1, lm) for z in zs]
    z_terms = [row(z, B, -1, 0) + row(z, A, -1, lm) for z in zs]
    coords = None
    if placement is not None:
        coords = [placement("L", z) for z in zs] + [placement("R", z) for z in zs]
    return CSSCode(2 * lm, x_terms, z_terms, coords=coords)


def tile_code(Lx, Ly, F, G, periodic=False, removed=()):
    """Tile code on two layers of an Lx x Ly lattice.

    V. Steffan, S. H. Choe, N. P. Breuckmann, F. R. F. Pereira and J. N. Eberhardt, "Tile codes:
    High-efficiency quantum codes on a lattice with boundary", arXiv:2504.09171 (2025);
    Z. Liang, J. N. Eberhardt and Y.-A. Chen, "Planar quantum low-density parity-check codes with
    open boundaries", arXiv:2504.08887 (2025).

    ``F`` and ``G`` are the X-term supports on layer 0 and layer 1, given as offsets (x, y) >= 0 inside
    a box of size sx x sy (sx = 1 + max x, sy = 1 + max y over F and G). The Z term uses the
    reflected supports Gbar on layer 0 and Fbar on layer 1, with (x, y) -> (sx-1-x, sy-1-y).
    Open boundary: X terms are translated by 0 <= i <= Lx - sx, -sy < j < Ly and Z terms by
    -sx < i < Lx, 0 <= j <= Ly - sy; parts outside the lattice are cut off. Periodic: every
    translation, wrapped. After removing the sites in ``removed`` (triples (x, y, layer)), terms of
    weight <= 1 are dropped. (Same boundary convention as the tilecodesim package,
    https://github.com/annieyoon/strictly-local-tile-code-architectures.)

    The returned code has ``meta['sites']``: the (x, y, layer) of every kept qubit, in index order.
    """
    F, G = [tuple(p) for p in F], [tuple(p) for p in G]
    if min(min(p) for p in F + G) < 0:
        raise ValueError("offsets must be nonnegative (normalise the supports first)")
    sx = 1 + max(x for x, _ in F + G)
    sy = 1 + max(y for _, y in F + G)
    bar = lambda P: [(sx - 1 - x, sy - 1 - y) for x, y in P]
    xpat = [(x, y, 0) for x, y in F] + [(x, y, 1) for x, y in G]
    zpat = [(x, y, 0) for x, y in bar(G)] + [(x, y, 1) for x, y in bar(F)]

    def translate(pat, i, j):
        out = set()
        for x, y, layer in pat:
            X, Y = x + i, y + j
            if periodic:
                X, Y = X % Lx, Y % Ly
            elif not (0 <= X < Lx and 0 <= Y < Ly):
                continue
            out ^= {(X, Y, layer)}
        return out

    if periodic:
        xs = [translate(xpat, i, j) for j in range(Ly) for i in range(Lx)]
        zs = [translate(zpat, i, j) for i in range(Lx) for j in range(Ly)]
    else:
        xs = [translate(xpat, i, j) for j in range(1 - sy, Ly) for i in range(0, Lx - sx + 1)]
        zs = [translate(zpat, i, j) for i in range(1 - sx, Lx) for j in range(0, Ly - sy + 1)]
    gone = {tuple(s) for s in removed}
    sites = [(x, y, layer) for layer in (0, 1) for y in range(Ly) for x in range(Lx)
             if (x, y, layer) not in gone]
    index = {s: q for q, s in enumerate(sites)}
    keep = lambda terms: [[index[s] for s in t if s in index] for t in terms]
    x_terms = [t for t in keep(xs) if len(t) > 1]
    z_terms = [t for t in keep(zs) if len(t) > 1]
    return CSSCode(len(sites), x_terms, z_terms, meta={"sites": sites})


# --------------------------------------------------------------------------- general constructions

def quilt_code(nA, edges_A, faces_A, nG, edges_G, placement=None):
    """Graph-product ("quilt") code of a graph A with faces and a graph G.

    Construction used in the accompanying thesis. It is of homological-product type:
    the chain complex F_A -> E_A -> V_A of A (faces optional) times the complex E_G -> V_G of G.

    Qubits: V_A x V_G (index a*nG + g), then E_A x E_G (index nA*nG + alpha*|E_G| + e).
    X term (a, e) for a in V_A, e = (g, h) in E_G: (a, g), (a, h), and (alpha, e) for every edge
    alpha of A incident to a. Z term (alpha, g) for alpha = (a, b) in E_A, g in V_G: (a, g), (b, g),
    and (alpha, e) for every edge e of G incident to g. Z term (f, e) for every face f of A (a list
    of edge indices of A whose boundary is a cycle) and e in E_G: {(alpha, e) : alpha in f}.
    ``placement(kind, (i, j)) -> (x, y)`` with kind 'VV' or 'EE' sets ``coords`` (optional).
    """
    eA, eG = len(edges_A), len(edges_G)
    vv = lambda a, g: a * nG + g
    ee = lambda alpha, e: nA * nG + alpha * eG + e
    inc_A = [[i for i, (u, v) in enumerate(edges_A) if a in (u, v)] for a in range(nA)]
    inc_G = [[i for i, (u, v) in enumerate(edges_G) if g in (u, v)] for g in range(nG)]
    x_terms = [[vv(a, g), vv(a, h)] + [ee(al, e) for al in inc_A[a]]
               for a in range(nA) for e, (g, h) in enumerate(edges_G)]
    z_terms = [[vv(a, g), vv(b, g)] + [ee(al, e) for e in inc_G[g]]
               for al, (a, b) in enumerate(edges_A) for g in range(nG)]
    z_terms += [[ee(al, e) for al in f] for f in faces_A for e in range(eG)]
    coords = None
    if placement is not None:
        coords = ([placement("VV", (a, g)) for a in range(nA) for g in range(nG)]
                  + [placement("EE", (al, e)) for al in range(eA) for e in range(eG)])
    return CSSCode(nA * nG + eA * eG, x_terms, z_terms, coords=coords)


def generalized_shor_code(num_blocks, block_shape, block_pairs=None, block_origins=None):
    """Block code generalising Shor's nine-qubit code.

    Construction used in the accompanying thesis.

    Shor's code (P. W. Shor, "Scheme for reducing decoherence in quantum computer memory",
    Phys. Rev. A 52, R2493 (1995), doi:10.1103/PhysRevA.52.R2493) is the case of three 3 x 1
    blocks with block pairs (0, 1), (1, 2).

    Each block is an open ``block_shape = (Lx, Ly)`` grid. Inside a block there is one ZZ term per
    nearest-neighbour pair of sites; for every block pair (i, j) in ``block_pairs`` (default: all
    pairs) there is one X term on all qubits of blocks i and j. Qubit (block, x, y) ->
    block*Lx*Ly + x*Ly + y. ``block_origins`` (default: blocks side by side along x) set ``coords``.
    """
    Lx, Ly = block_shape
    size = Lx * Ly
    idx = lambda b, x, y: b * size + x * Ly + y
    pairs = list(combinations(range(num_blocks), 2)) if block_pairs is None else block_pairs
    z_terms = []
    for b in range(num_blocks):
        for x in range(Lx):
            for y in range(Ly):
                if x + 1 < Lx:
                    z_terms.append([idx(b, x, y), idx(b, x + 1, y)])
                if y + 1 < Ly:
                    z_terms.append([idx(b, x, y), idx(b, x, y + 1)])
    x_terms = [list(range(i * size, (i + 1) * size)) + list(range(j * size, (j + 1) * size))
               for i, j in pairs]
    origins = [(b * Lx, 0) for b in range(num_blocks)] if block_origins is None else block_origins
    coords = [(origins[b][0] + x, origins[b][1] + y)
              for b in range(num_blocks) for x in range(Lx) for y in range(Ly)]
    return CSSCode(num_blocks * size, x_terms, z_terms, coords=coords)
