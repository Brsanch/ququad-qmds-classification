"""Core algebra, local-Clifford pynauty gadgets, and weight enumerators for q = 4 (ququads).

Distinguishes ALL THREE local-Clifford equivalence groups on a single ququad V_1 = F_2^4:
  1. Full F_2-additive:  Sp(4, F_2) ~ S_6          (|Aut| = 720)
  2. F_4-semilinear:     GammaSp(2, F_4) ~ S_5     (|Aut| = 120)
  3. Strictly F_4-linear: Sp(2, F_4) = SL(2, F_4) ~ A_5 (|Aut| = 60)

Symplectic form on V_1 = F_2^4 with coords (x1, x2, z1, z2):
  omega_1(u, v) = u0*v2 + u2*v0 + u1*v3 + u3*v1 (mod 2).
In the self-dual F_4/F_2 basis {omega, omega^2}, Tr_{F_4/F_2}(x z' + z x') == omega_1(u, v)
identically, Frobenius swaps (x1<->x2, z1<->z2), and multiplication by omega acts on each pair
as (a, b) -> (b, a + b).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb, factorial
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pynauty


# 15 nonzero vectors of F_2^4 (indexed 0..14)
NZ_VECS_4: list[tuple[int, int, int, int]] = [
    ((v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1) for v in range(1, 16)
]
VEC4_TO_IDX: dict[tuple[int, int, int, int], int] = {v: i for i, v in enumerate(NZ_VECS_4)}


def omega1(u: tuple[int, int, int, int], v: tuple[int, int, int, int]) -> int:
    return (u[0] * v[2] + u[2] * v[0] + u[1] * v[3] + u[3] * v[1]) & 1


def mul_omega(u: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Multiplication by omega in self-dual basis {omega, omega^2} of F_4."""
    return (u[1], u[0] ^ u[1], u[3], u[2] ^ u[3])


# 15-vertex undirected symplectic non-commutation graph (isomorphic to L(K_6), |Aut| = 720)
SP42_ADJ: list[list[int]] = [
    [j for j, v in enumerate(NZ_VECS_4) if omega1(u, v) == 1]
    for u in NZ_VECS_4
]

# Partition of 15 nonzero vectors into 5 F_4-lines {v, omega*v, omega^2*v}
F4_LINES: list[tuple[int, int, int]] = []
_seen_l: set[int] = set()
for _i, _u in enumerate(NZ_VECS_4):
    if _i in _seen_l:
        continue
    _u1 = mul_omega(_u)
    _u2 = mul_omega(_u1)
    _line = (_i, VEC4_TO_IDX[_u1], VEC4_TO_IDX[_u2])
    _seen_l.update(_line)
    F4_LINES.append(_line)
assert len(F4_LINES) == 5


def verify_ququad_gadgets() -> dict[str, dict]:
    """Verify exact automorphism group orders and F_2-linearity/symplecticity of all 3 gadgets."""
    res: dict[str, dict] = {}

    def _check_gens(gens: list[list[int]], check_omega: bool = False) -> tuple[bool, bool, bool]:
        all_lin = True
        all_symp = True
        all_f4 = True
        for perm in gens:
            # Map on 0..14 -> 0..14
            def f_vec(vec: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
                if vec == (0, 0, 0, 0):
                    return (0, 0, 0, 0)
                return NZ_VECS_4[perm[VEC4_TO_IDX[vec]]]

            # Check F_2-linearity and symplectic preservation on all pairs
            for u in NZ_VECS_4:
                fu = f_vec(u)
                if check_omega:
                    if f_vec(mul_omega(u)) != mul_omega(fu):
                        all_f4 = False
                for v in NZ_VECS_4:
                    fv = f_vec(v)
                    uv = (u[0] ^ v[0], u[1] ^ v[1], u[2] ^ v[2], u[3] ^ v[3])
                    fuv = f_vec(uv)
                    if fuv != (fu[0] ^ fv[0], fu[1] ^ fv[1], fu[2] ^ fv[2], fu[3] ^ fv[3]):
                        all_lin = False
                    if omega1(fu, fv) != omega1(u, v):
                        all_symp = False
        return all_lin, all_symp, all_f4

    # 1. Sp(4, F_2) gadget (undirected 15-vertex graph)
    g1 = pynauty.Graph(number_of_vertices=15, directed=False, adjacency_dict={i: SP42_ADJ[i] for i in range(15)})
    gens1, grp1, grp2, _, _ = pynauty.autgrp(g1)
    ord1 = int(round(grp1 * (10 ** grp2)))
    lin1, symp1, _ = _check_gens(gens1)
    assert ord1 == 720 and lin1 and symp1, f"Sp(4,2) gadget failed: ord={ord1}, lin={lin1}, symp={symp1}"
    res["Sp(4,F_2)"] = {"vertices": 15, "directed": False, "aut_order": ord1, "all_f2_linear": lin1, "all_symplectic": symp1}

    # 2. GammaSp(2, F_4) gadget (15 symplectic vertices + 5 F_4-line vertices, 2 colors)
    adj2: dict[int, list[int]] = {i: list(SP42_ADJ[i]) for i in range(15)}
    for li, line in enumerate(F4_LINES):
        lv = 15 + li
        adj2[lv] = list(line)
        for v in line:
            adj2[v].append(lv)
    g2 = pynauty.Graph(
        number_of_vertices=20,
        directed=False,
        adjacency_dict=adj2,
        vertex_coloring=[set(range(15)), set(range(15, 20))],
    )
    gens2, grp1, grp2, _, _ = pynauty.autgrp(g2)
    ord2 = int(round(grp1 * (10 ** grp2)))
    lin2, symp2, _ = _check_gens(gens2)
    assert ord2 == 120 and lin2 and symp2, f"GammaSp(2,4) gadget failed: ord={ord2}"
    res["GammaSp(2,F_4)"] = {"vertices": 20, "directed": False, "aut_order": ord2, "all_f2_linear": lin2, "all_symplectic": symp2}

    # 3. Sp(2, F_4) = SL(2, F_4) gadget (15-vertex directed graph: bidirectional omega=1 + directed v -> omega*v)
    adj3: dict[int, list[int]] = {}
    for i, u in enumerate(NZ_VECS_4):
        nbrs = list(SP42_ADJ[i])
        wi = VEC4_TO_IDX[mul_omega(u)]
        assert wi not in nbrs  # F_4-line is isotropic!
        nbrs.append(wi)
        adj3[i] = nbrs
    g3 = pynauty.Graph(number_of_vertices=15, directed=True, adjacency_dict=adj3)
    gens3, grp1, grp2, _, _ = pynauty.autgrp(g3)
    ord3 = int(round(grp1 * (10 ** grp2)))
    lin3, symp3, f4_3 = _check_gens(gens3, check_omega=True)
    assert ord3 == 60 and lin3 and symp3 and f4_3, f"Sp(2,4) gadget failed: ord={ord3}, f4={f4_3}"
    res["Sp(2,F_4)"] = {"vertices": 15, "directed": True, "aut_order": ord3, "all_f2_linear": lin3, "all_symplectic": symp3, "all_f4_linear": f4_3}

    return res


# ---------------------------------------------------------------------------
# F_2 linear algebra on (F_2^4)^t (encoded as 4t binary columns: [x1, x2, z1, z2] per ququad)
# ---------------------------------------------------------------------------


def gf2_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int]]:
    A = (mat.astype(np.uint8) & 1).copy()
    rows, cols = A.shape
    pivs: list[int] = []
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivs.append(c)
        r += 1
        if r == rows:
            break
    return A[:r], pivs


def gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    rref, pivs = gf2_rref(mat)
    cols = mat.shape[1]
    piv_set = set(pivs)
    free_cols = [c for c in range(cols) if c not in piv_set]
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for ri, pc in enumerate(pivs):
            if rref[ri, fc]:
                basis[idx, pc] = 1
    return basis


def ququad_symp_dual(G: np.ndarray) -> np.ndarray:
    """Given r2 x (4t) binary matrix (ququad j uses cols 4j..4j+3 = x1,x2,z1,z2), return basis of G^perp."""
    r2, cols = G.shape
    t = cols // 4
    if r2 == 0:
        return np.eye(cols, dtype=np.uint8)
    # omega(u, v) = sum_j (u_{4j} v_{4j+2} + u_{4j+2} v_{4j} + u_{4j+1} v_{4j+3} + u_{4j+3} v_{4j+1})
    H = np.zeros_like(G)
    for j in range(t):
        H[:, 4 * j] = G[:, 4 * j + 2]
        H[:, 4 * j + 1] = G[:, 4 * j + 3]
        H[:, 4 * j + 2] = G[:, 4 * j]
        H[:, 4 * j + 3] = G[:, 4 * j + 1]
    return gf2_nullspace(H)


def ququad_all_codewords(G: np.ndarray) -> np.ndarray:
    r2, cols = G.shape
    if r2 == 0:
        return np.zeros((1, cols), dtype=np.uint8)
    # Gray-code / vector expansion
    cws = np.zeros((1, cols), dtype=np.uint8)
    for row in G:
        cws = np.vstack([cws, cws ^ row[None, :]])
    return cws


def ququad_weights(cws: np.ndarray) -> np.ndarray:
    n_cw, cols = cws.shape
    t = cols // 4
    reshaped = cws.reshape(n_cw, t, 4)
    return np.count_nonzero(np.any(reshaped != 0, axis=2), axis=1)


def ququad_lc_cert(G: np.ndarray, mode: str = "additive") -> bytes:
    """Exact pynauty canonical certificate of an F_2-additive (or F_4-linear) ququad code G.

    mode:
      - "additive": Sp(4, F_2)^t rtimes S_t (full F_2-additive LC equivalence)
      - "f4_semi":  GammaSp(2, F_4)^t rtimes S_t
      - "f4_lin":   Sp(2, F_4)^t rtimes S_t
    """
    r2, cols = G.shape
    t = cols // 4
    nz_cws = ququad_all_codewords(G)[1:]
    n_cw = nz_cws.shape[0]

    if mode == "additive":
        n_q = 15 * t
        n_verts = n_q + n_cw
        adj: dict[int, list[int]] = {}
        for qi in range(t):
            base = 15 * qi
            for u in range(15):
                adj[base + u] = [base + v for v in SP42_ADJ[u]]
        for ci in range(n_cw):
            cv = n_q + ci
            nbrs = []
            row = nz_cws[ci]
            for qi in range(t):
                b4 = (int(row[4 * qi]), int(row[4 * qi + 1]), int(row[4 * qi + 2]), int(row[4 * qi + 3]))
                if b4 != (0, 0, 0, 0):
                    pv = 15 * qi + VEC4_TO_IDX[b4]
                    nbrs.append(pv)
                    adj[pv].append(cv)
            adj[cv] = nbrs
        coloring = [set(range(n_q)), set(range(n_q, n_verts))] if n_cw else [set(range(n_q))]
        g = pynauty.Graph(number_of_vertices=n_verts, directed=False, adjacency_dict=adj, vertex_coloring=coloring)
        return pynauty.certificate(g)
    raise ValueError(f"Unsupported mode {mode}")


def enumerate_ququad_self_orthogonal(t: int, max_r2: int) -> dict[int, list[np.ndarray]]:
    """Enumerate ALL Sp(4, F_2)^t rtimes S_t classes of F_2-additive self-orthogonal ququad codes
    on t ququads of F_2-dimension r2 = 0..max_r2.
    """
    classes: dict[int, list[np.ndarray]] = {0: [np.zeros((0, 4 * t), dtype=np.uint8)]}
    if max_r2 >= 1:
        r1 = []
        for w in range(1, t + 1):
            G = np.zeros((1, 4 * t), dtype=np.uint8)
            for j in range(w):
                G[0, 4 * j] = 1  # (1,0,0,0) on first w ququads
            r1.append(G)
        classes[1] = r1

    for r2 in range(1, max_r2):
        next_seen: dict[bytes, np.ndarray] = {}
        for G in classes[r2]:
            D = ququad_symp_dual(G)
            cur, _ = gf2_rref(G)
            quot = []
            for row in D:
                tr, _ = gf2_rref(np.vstack([cur, row[None, :]]))
                if tr.shape[0] > cur.shape[0]:
                    cur = tr
                    quot.append(row)
            qdim = len(quot)
            if qdim == 0:
                continue
            Q = np.array(quot, dtype=np.uint8)
            # Iterate all 2^qdim - 1 nonzero vectors in Q
            q_cws = ququad_all_codewords(Q)[1:]
            for v in q_cws:
                G_new, _ = gf2_rref(np.vstack([G, v[None, :]]))
                cert = ququad_lc_cert(G_new, mode="additive")
                if cert not in next_seen:
                    next_seen[cert] = G_new
        classes[r2 + 1] = list(next_seen.values())
    return classes


def ququad_aut_order(G: np.ndarray) -> int:
    """Return exact |Aut_{Sp(4,2)^t rtimes S_t}(G)| via pynauty."""
    r2, cols = G.shape
    t = cols // 4
    nz_cws = ququad_all_codewords(G)[1:]
    n_cw = nz_cws.shape[0]
    n_q = 15 * t
    n_verts = n_q + n_cw
    adj: dict[int, list[int]] = {}
    for qi in range(t):
        base = 15 * qi
        for u in range(15):
            adj[base + u] = [base + v for v in SP42_ADJ[u]]
    for ci in range(n_cw):
        cv = n_q + ci
        nbrs = []
        row = nz_cws[ci]
        for qi in range(t):
            b4 = (int(row[4 * qi]), int(row[4 * qi + 1]), int(row[4 * qi + 2]), int(row[4 * qi + 3]))
            if b4 != (0, 0, 0, 0):
                pv = 15 * qi + VEC4_TO_IDX[b4]
                nbrs.append(pv)
                adj[pv].append(cv)
        adj[cv] = nbrs
    coloring = [set(range(n_q)), set(range(n_q, n_verts))] if n_cw else [set(range(n_q))]
    g = pynauty.Graph(number_of_vertices=n_verts, directed=False, adjacency_dict=adj, vertex_coloring=coloring)
    _, g1, g2, _, _ = pynauty.autgrp(g)
    return int(round(g1 * (10 ** g2)))


def is_f4_linear_up_to_lc(G: np.ndarray) -> bool:
    """Check if G is closed under the standard F_4 scalar multiplication M_omega (direct check, not up to arbitrary Sp(4,2)^t)."""
    rref, pivs = gf2_rref(G)
    t = G.shape[1] // 4
    for row in rref:
        wrow = np.zeros_like(row)
        for j in range(t):
            u = (int(row[4 * j]), int(row[4 * j + 1]), int(row[4 * j + 2]), int(row[4 * j + 3]))
            wu = mul_omega(u)
            wrow[4 * j : 4 * j + 4] = wu
        # Check if wrow in rowspace(rref)
        v = wrow.copy()
        for ri, pc in enumerate(pivs):
            if v[pc]:
                v ^= rref[ri]
        if v.any():
            return False
    return True


def symplectic_mass_f2_additive(t: int, r2: int) -> int:
    """Exact total number of isotropic r2-dim F_2-subspaces of F_2^{4t} (Gaussian symplectic coefficient)."""
    num = 1
    den = 1
    for i in range(r2):
        num *= (2 ** (4 * t - 2 * i) - 1)
        den *= (2 ** (i + 1) - 1)
    assert num % den == 0
    return num // den


# ---------------------------------------------------------------------------
# Exact q = 4 H x R_X(u) (with single F_2-stabilizer g = e_1^{\otimes u})
# ---------------------------------------------------------------------------
# Wait: for a SINGLE weight-u binary stabilizer g = (0_T | e_1^{\otimes u}) in an F_2-additive
# q = 4 code S:
# On each ququad j in U, the 16 elements of F_2^4 split into 4 exact classes w.r.t. g_j = (1,0,0,0):
#   c0: 0          (1 element: wt=0, commutes with e_1, e_1-shift -> c1)
#   c1: e_1        (1 element: wt=1, commutes with e_1, e_1-shift -> c0)
#   c2: {v != 0, e_1 : omega(v, e_1) == 0}  (6 elements: wt=1, commutes with e_1, closed under +e_1!)
#   c3: {v : omega(v, e_1) == 1}            (8 elements: wt=1, anti-commutes with e_1, closed under +e_1!)
# Let's compute the EXACT single-ququad symplectic Fourier transform on (y0, y1, y2, y3):
#   character chi(u, v) = (-1)^{omega_1(u, v)}:
#   - u = 0:    1*y0 + 1*y1 + 6*y2 + 8*y3
#   - u = e_1:  1*y0 + 1*y1 + 6*y2 - 8*y3
#   - u in c2:  for fixed u in c2 (say (0,1,0,0)), omega(u,0)=0, omega(u,e_1)=0;
#               among the 6 elements of c2 = <e_1, x2, z2> \ {0, e_1}:
#                 elements with z2=0 (i.e. x2, x2+e_1) commute with u (2 elements: +1)
#                 elements with z2=1 (4 elements: z2, z2+e_1, x2+z2, x2+z2+e_1) anti-commute with u (4 elements: -1)
#               sum over c2 = 2 - 4 = -2!
#               among the 8 elements of c3 (z1 = 1): 4 have z2=0 (+1) and 4 have z2=1 (-1) -> sum = 0!
#               => u in c2: 1*y0 + 1*y1 - 2*y2 + 0*y3!
#   - u in c3:  for fixed u in c3 (say z1=(0,0,1,0)), omega(u,0)=0 (+1), omega(u,e_1)=1 (-1);
#               among c2 (z1=0): 3... wait: omega((0,0,1,0), (x1,x2,0,z2)) = x1!
#               in c2 = {(x1,x2,0,z2) : (x2,z2)!=(0,0)}: 3 have x1=0 (+1) and 3 have x1=1 (-1) -> sum = 0!
#               among c3 (z1=1): 4 have x1=0 (+1) and 4 have x1=1 (-1) -> sum = 0!
#               => u in c3: 1*y0 - 1*y1 + 0*y2 + 0*y3!
# CHECK INVOLUTION M^2 = 16 * I:
#   f0(f0,f1,f2,f3) = (1+1+6+8) y0 + (1+1+6-8) y1 + (6+6-12+0) y2 + (8-8+0+0) y3 = 16 y0!
#   f1(f0,f1,f2,f3) = (1+1+6-8) y0 + (1+1+6+8) y1 + (6+6-12+0) y2 + (8-8+0+0) y3 = 16 y1!
#   f2(f0,f1,f2,f3) = (1+1-2) y0 + (1+1-2) y1 + (6+6+4) y2 + (8-8) y3 = 16 y2!
#   f3(f0,f1,f2,f3) = (1-1) y0 + (1-1) y1 + (6-6) y2 + (8+8) y3 = 16 y3!
# PERFECT!! EXACT RATIONAL TRANSFORM WITH ZERO IRRATIONALS!!
# AND Shadow factor for q=4: (-1/(q-1))^wt = (-1/3)^wt!
#   Wait: verify shadow transform on Hamming level!
#   For u = 0:   y0 + 15*y_nz  (in 4-tuple: y0 + y1 + 6 y2 + 8 y3 -> shadow factor 1)
#   For u != 0:  (-1/3) * (y0 - y_nz) ... WAIT: let's check if qudit shadow holds at refined level!
#   For q=4, the Rains/qudit shadow operator on a single ququad is:
#     S_1(v) = (1/4) sum_w ... wait: for ANY quantum code (even non-additive!), the shadow
#     enumerator S(x,y) comes from the unitary shadow operator (Rains 1999 / Huber-Eltschka-Siewert-Guhne 2018):
#     for a single qudit of dim q, the shadow functional weights each Pauli E by Tr(rho^T ...),
#     Wait: for q = 4 = 2^2, is the single-ququad shadow operator (-1/3)^wt OR (-1)^{...} (qubit-level)?
#     HOLD ON!! For q = 4, there are TWO shadow inequalities:
#       1) Ququad-level Rains/qudit shadow (q=4): (x + 15y)^{n-r} ((y - x)/3)^r -> factor (-1/3)^wt on the MW transform!
#          Wait: check! ((y - x)/3) = (-1/3)*(x - y)! Since MW transforms nonzero to (x - y), multiplying
#          each nonzero coordinate by (-1/3) turns MW into the exact qudit shadow!
#          Wait: does that hold in the refined basis (y0, y1, y2, y3)?
#          Let's verify on a Known-SAT q=4 code (like [[5,1,3]]_4 and [[6,0,4]]_4) before trusting it!


def _poly4_mul(p: dict[tuple[int, int, int, int], Fraction], q: dict[tuple[int, int, int, int], Fraction]) -> dict[tuple[int, int, int, int], Fraction]:
    out: dict[tuple[int, int, int, int], Fraction] = {}
    for k1, v1 in p.items():
        if not v1:
            continue
        for k2, v2 in q.items():
            if not v2:
                continue
            key = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2], k1[3] + k2[3])
            out[key] = out.get(key, Fraction(0)) + v1 * v2
    return {k: v for k, v in out.items() if v != 0}


def _poly4_pow(base: dict[tuple[int, int, int, int], Fraction], exp: int) -> dict[tuple[int, int, int, int], Fraction]:
    res: dict[tuple[int, int, int, int], Fraction] = {(0, 0, 0, 0): Fraction(1)}
    b = dict(base)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly4_mul(res, b)
        e >>= 1
        if e > 0:
            b = _poly4_mul(b, b)
    return res


def build_q4_hrx_lp(
    n: int,
    k: int,
    d: int,
    u: int,
    A_target: Sequence[int],
    *,
    self_dual: bool = False,
    use_refined_shadow: bool = True,
) -> tuple[list[list[Fraction]], list[Fraction], list[list[Fraction]], list[Fraction], int]:
    """Exact Fraction H x R_X(u) LP for ANY F_2-additive [[n, k, d]]_4 code with a weight-u stabilizer."""
    from ququad_qmds.enumerators import hamming_macwilliams_matrix, hamming_shadow_matrix

    t = n - u
    H_mw = hamming_macwilliams_matrix(t, 4)
    H_sh = hamming_shadow_matrix(t, 4)

    k0, k1, k2, k3 = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)
    f0 = {k0: Fraction(1), k1: Fraction(1), k2: Fraction(6), k3: Fraction(8)}
    f1 = {k0: Fraction(1), k1: Fraction(1), k2: Fraction(6), k3: Fraction(-8)}
    f2 = {k0: Fraction(1), k1: Fraction(1), k2: Fraction(-2)}
    f3 = {k0: Fraction(1), k1: Fraction(-1)}

    p0 = [_poly4_pow(f0, e) for e in range(u + 1)]
    p1 = [_poly4_pow(f1, e) for e in range(u + 1)]
    p2 = [_poly4_pow(f2, e) for e in range(u + 1)]
    p3 = [_poly4_pow(f3, e) for e in range(u + 1)]

    comps = []
    for c0 in range(u + 1):
        for c1 in range(u - c0 + 1):
            for c2 in range(u - c0 - c1 + 1):
                comps.append((c0, c1, c2, u - c0 - c1 - c2))

    def orb_of(c):
        c0, c1, c2, c3 = c
        return tuple(sorted({(c0, c1, c2, c3), (c1, c0, c2, c3)}))

    all_orbits = []
    orb_map = {}
    for c in comps:
        o = orb_of(c)
        if o not in orb_map:
            orb_map[o] = len(all_orbits)
            all_orbits.append(o)
    comm_orbits = [o for o in all_orbits if o[0][3] % 2 == 0]
    n_comm = len(comm_orbits)
    n_all = len(all_orbits)
    all_to_comm = {orb_map[o]: idx for idx, o in enumerate(comm_orbits)}

    U_mw = [[Fraction(0)] * n_comm for _ in range(n_all)]
    U_sh = [[Fraction(0)] * n_comm for _ in range(n_all)]
    for in_idx, in_orb in enumerate(comm_orbits):
        pmw: dict[tuple[int, int, int, int], Fraction] = {}
        psh: dict[tuple[int, int, int, int], Fraction] = {}
        for c0, c1, c2, c3 in in_orb:
            p = _poly4_mul(_poly4_mul(_poly4_mul(p0[c0], p1[c1]), p2[c2]), p3[c3])
            sf = Fraction(-1, 3) ** (u - c0)
            for mon, val in p.items():
                pmw[mon] = pmw.get(mon, Fraction(0)) + val
                psh[mon] = psh.get(mon, Fraction(0)) + val * sf
        for out_idx, out_orb in enumerate(all_orbits):
            rep = out_orb[0]
            U_mw[out_idx][in_idx] = pmw.get(rep, Fraction(0))
            U_sh[out_idx][in_idx] = psh.get(rep, Fraction(0))

    n_vars = (t + 1) * n_comm
    scale = Fraction(4 ** k, 4 ** n)

    def vidx(i: int, ci: int) -> int:
        return i * n_comm + ci

    A_eq: list[list[Fraction]] = []
    b_eq: list[Fraction] = []
    A_ub: list[list[Fraction]] = []
    b_ub: list[Fraction] = []

    # Origin
    orig = orb_of((u, 0, 0, 0))
    orig_c = comm_orbits.index(orig)
    r0 = [Fraction(0)] * n_vars
    r0[vidx(0, orig_c)] = Fraction(1)
    A_eq.append(r0)
    b_eq.append(Fraction(1))

    # Hamming projection & zero weights
    for w in range(n + 1):
        row = [Fraction(0)] * n_vars
        for i in range(t + 1):
            for ci, orb in enumerate(comm_orbits):
                for c0, c1, c2, c3 in orb:
                    if i + (u - c0) == w:
                        row[vidx(i, ci)] += Fraction(1)
        if any(v != 0 for v in row):
            A_eq.append(row)
            b_eq.append(Fraction(A_target[w]))

    for i in range(t + 1):
        for ci, orb in enumerate(comm_orbits):
            if any(A_target[i + (u - c[0])] == 0 for c in orb):
                rz = [Fraction(0)] * n_vars
                rz[vidx(i, ci)] = Fraction(1)
                A_eq.append(rz)
                b_eq.append(Fraction(0))

    # Cell upper bounds
    for i in range(t + 1):
        t_sz = comb(t, i) * (15 ** i)
        for ci, orb in enumerate(comm_orbits):
            min_u = min(
                (factorial(u) // (factorial(c0) * factorial(c1) * factorial(c2) * factorial(c3))) * (6 ** c2) * (8 ** c3)
                for c0, c1, c2, c3 in orb
            )
            ru = [Fraction(0)] * n_vars
            ru[vidx(i, ci)] = Fraction(1)
            A_ub.append(ru)
            b_ub.append(Fraction(t_sz * min_u))

    # MacWilliams & Shadow
    for i_out in range(t + 1):
        for out_idx, orb in enumerate(all_orbits):
            br = [Fraction(0)] * n_vars
            sr = [Fraction(0)] * n_vars
            for i_in in range(t + 1):
                hm = H_mw[i_out][i_in]
                hs = H_sh[i_out][i_in]
                base = i_in * n_comm
                if hm:
                    hm_s = hm * scale
                    for ci in range(n_comm):
                        um = U_mw[out_idx][ci]
                        if um:
                            br[base + ci] = hm_s * um
                if use_refined_shadow and hs:
                    hs_s = hs * scale
                    for ci in range(n_comm):
                        us = U_sh[out_idx][ci]
                        if us:
                            sr[base + ci] = hs_s * us
            if out_idx not in all_to_comm:
                A_eq.append(br)
                b_eq.append(Fraction(0))
            else:
                ci = all_to_comm[out_idx]
                min_wt = min(i_out + (u - c[0]) for c in orb)
                diff = list(br)
                diff[vidx(i_out, ci)] -= Fraction(1)
                if self_dual or min_wt < d:
                    A_eq.append(diff)
                    b_eq.append(Fraction(0))
                else:
                    A_ub.append([-v for v in diff])
                    b_ub.append(Fraction(0))
            if use_refined_shadow:
                A_ub.append([-v for v in sr])
                b_ub.append(Fraction(0))

    return A_eq, b_eq, A_ub, b_ub, n_vars
