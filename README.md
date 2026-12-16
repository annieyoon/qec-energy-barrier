# qebarrier

A small tool written for my BSc thesis: build a stabilizer code from its check terms and compute
its energy barrier.

```sh
pip install -e .                                   # or just add src/ to PYTHONPATH
python -m unittest discover -s tests
```

## Energy barrier

Each check term counts as one (repeated terms count separately). A walk starts at the identity and
changes one qubit per step; the barrier is the smallest possible maximum number of violated terms
along a walk that ends at a nontrivial logical operator (Bravyi and Terhal, New J. Phys. 11, 043029
(2009), arXiv:0810.1983).

```python
from qebarrier import toric_code, energy_barrier, verify_walk

code = toric_code(5)
res = energy_barrier(code)                       # res.lower <= delta <= res.upper
print(res.lower, res.upper)                      # 2 2
print(verify_walk(code, res.walk, sector=res.sector).peak)   # replays the witness walk: 2
```

- `energy_barrier(code, max_states=..., time_limit=...)`: exact search. If it stops early, `lower`
  is still a valid lower bound and `upper` is `None`.
- `verify_walk(code, walk, sector)`: peak of any walk you give it, and whether it ends at a
  nontrivial logical. Walks are qubit indices for a CSS sector (`sector='X'` or `'Z'`), or
  `(qubit, 'X'/'Y'/'Z')` pairs; `pauli_walk("XXXXX")` turns an operator into such a walk.
- `classical_barrier(n, checks)` and `ising_barrier(num_vertices, edges)`: the same for a classical
  code and for the Ising model on a connected graph.

## Codes

| function                                                    | code                                         | reference                                                                                                                        |
| ----------------------------------------------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `CSSCode(n, x_terms, z_terms)`, `from_pauli_strings([...])` | any check list                               | —                                                                                                                                |
| `toric_code(L)`                                             | toric code                                   | Kitaev, Ann. Phys. 303, 2 (2003), arXiv:quant-ph/9707021                                                                         |
| `planar_surface_code(L)`                                    | planar surface code                          | Bravyi and Kitaev, arXiv:quant-ph/9811052                                                                                        |
| `rotated_surface_code(d)`                                   | rotated surface code                         | Bombin and Martin-Delgado, PRA 76, 012305 (2007), arXiv:quant-ph/0703272; Horsman et al., NJP 14, 123011 (2012), arXiv:1111.4022 |
| `hypergraph_product(n1, H1, n2, H2)`                        | hypergraph product                           | Tillich and Zémor, IEEE TIT 60, 1193 (2014), arXiv:0903.0566                                                                     |
| `bivariate_bicycle_code(l, m, A, B)`                        | bivariate bicycle codes                      | Bravyi et al., Nature 627, 778 (2024), arXiv:2308.07915                                                                          |
| `tile_code(Lx, Ly, F, G)`                                   | tile codes                                   | Steffan et al., arXiv:2504.09171; Liang, Eberhardt and Chen, arXiv:2504.08887                                                    |
| `quilt_code(...)`                                           | graph × graph-with-faces product             | Construction used in the accompanying thesis.                                                                                |
| `generalized_shor_code(...)`                                | grid blocks with ZZ inside, X on block pairs | Construction used in the accompanying thesis. Generalises Shor, PRA 52, R2493 (1995).                                                                |

Docstrings give the exact qubit indexing and term definitions.

## Note

The search is exact but exponential: it stores every coset (modulo the stabilizer group) reachable
below the barrier, about 150 bytes each. It works when the barrier is small. On one core, toric
L = 10 takes about 1 s, the [[144,12,12]] bicycle code about 3 s, and the [[288,8,12]] tile code
about 70 s and 180 MB. For anything bigger, expect only a lower bound and check an upper bound with
your own walk via `verify_walk`.
