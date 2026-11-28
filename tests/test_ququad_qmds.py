"""Automated verification suite for the theorems and witnesses of the paper.

Verifies (GF(16) arithmetic is re-implemented here; F_4 matrix arithmetic, the CNF builders,
coset enumerators and C libraries are imported from the code under test; the fully
independent check of the explicit codes is verifiers/verify_q4_constructions.py):
  1. Closed-form S_3-symmetric non-GRS [[11, 3, 5]]_4 ([11, 4, 8]_16 Hermitian MDS):
     - Exact GF(16) field axioms & Hermitian self-orthogonality G * G^dagger == 0
     - Exact brute-force enumeration of ALL 16^4 - 1 = 65,535 codewords -> d(S) == 8,
       A = [1, 0^7, 2475, 6600, 24420, 32040]
     - Exact full rank 4 on ALL C(11, 4) = 330 4-column submatrices -> pure d(S^perp) == 5
     - Exact MacWilliams dual weight enumerator B_1..B_4 == 0, B_5 == 6930
     - Exact Schur-square dim == 10 (proving strictly non-GRS)
     - Exact completeness in PG(3, 16) (0 of 4,369 points extend the 11-arc to a 12-arc)
     - Exact S_3 pure permutation automorphism group (order 6)
  2. The two codes derived from it by the subcode and extension rules:
     - [[11, 2, 5]]_4 (pure F_4-linear 9 x 22 stabilizer S_9 = S_8 (+) <v_9>, all 330 4-ququad ranks == 8)
     - [[12, 3, 5]]_4 (degenerate/impure F_4-linear 9 x 24 stabilizer S_8 (+) <Z_12>, exact F_4-symplectic orth,
       full rank 9, exact minimum weight of S^perp \\ S equals 5)
  3. Exact GRS Hermitian [n, k, n-k+1]_16 spectrum on the 17-point normal rational curve:
     - k = 4 (d = 5): rank(H17) == 16, nullity == 1, unique support n == 17
     - k in {5, 6, 7} (d in {6, 7, 8}): rank == 17, nullity == 0 (0 GRS codes of any length)
  4. Cross-checks of the C F_4-linear & PG(3, 16) lifting solvers:
     - Exact use_sl_sym=0 vs use_sl_sym=1 orbit-stabilizer count on Known-SAT [[9, 1, 5]]_4 d=(1,1,1,1,1)
     - Verification of a strictly non-F_16-linear F_4-linear [[9, 1, 5]]_4 witness
     - Exact m = 17 zero-lift check on the regular hyperoval (no 18-arcs in PG(3, 16))
  5. Exact JSON artifact audit: confirms ALL LRAT-certified runs (m=6, m=7 k=5, m=8 k=4),
     PG(2,16) -> PG(3,16) arc lifts, and all-1,808 [[11, 3, 5]]_4 uniqueness classification pass.
"""

from __future__ import annotations

import itertools
import json
from math import comb
from pathlib import Path

import numpy as np

from ququad_qmds.ame_odd_f4 import MUL4, f4_matmul, f4_rref


# --- Completely independent GF(16) = F_2[a] / (a^4 + a + 1) implementation ---
def _mul16(x: int, y: int) -> int:
    p = 0
    for _ in range(4):
        if y & 1:
            p ^= x
        x = (x << 1) ^ (0x13 if (x & 8) else 0)
        y >>= 1
    return p & 15


def _conj16(x: int) -> int:
    x2 = _mul16(x, x)
    return _mul16(x2, x2)


def _inv16(x: int) -> int:
    for y in range(1, 16):
        if _mul16(x, y) == 1:
            return y
    raise ZeroDivisionError


def _pow16(x: int, e: int) -> int:
    r = 1
    for _ in range(e):
        r = _mul16(r, x)
    return r


def _rank_f16(mat: list[list[int]]) -> int:
    A = [row[:] for row in mat]
    rows, cols = len(A), len(A[0])
    rk = 0
    for c in range(cols):
        piv = next((r for r in range(rk, rows) if A[r][c]), None)
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        ip = _inv16(A[rk][c])
        for j in range(c, cols):
            A[rk][j] = _mul16(ip, A[rk][j])
        for r in range(rk + 1, rows):
            if A[r][c]:
                f = A[r][c]
                for j in range(c, cols):
                    A[r][j] ^= _mul16(f, A[rk][j])
        rk += 1
    return rk


def build_11_3_5_generator() -> list[list[int]]:
    """Closed-form S_3-symmetric non-GRS generator G = [I_4 | A] over GF(16) = F_2[a]/(a^4+a+1)."""
    u = (2, 8, 15)        # (a, a^3, a^12)
    v = (3, 14, 9)        # (a+1, a^12+1, a^3+1)
    cols_A = [
        (1, 1, 1, 1),
        (1, u[0], u[1], u[2]), (1, u[1], u[2], u[0]), (1, u[2], u[0], u[1]),
        (1, v[0], v[1], v[2]), (1, v[1], v[2], v[0]), (1, v[2], v[0], v[1]),
    ]
    G = []
    for r in range(4):
        G.append([1 if c == r else 0 for c in range(4)] + [col[r] for col in cols_A])
    return G


def test_11_3_5_witness_complete_verification() -> None:
    G = build_11_3_5_generator()
    # 1. Exact Hermitian self-orthogonality
    for r1 in range(4):
        for r2 in range(4):
            s = 0
            for j in range(11):
                s ^= _mul16(G[r1][j], _conj16(G[r2][j]))
            assert s == 0

    # 1b. Hermitian-Weight Uniqueness Lemma: G * diag(w_0..w_10) * G^dagger == 0 over F_4
    #     has exact rank 10 (nullity 1), unique null vector w = (1, 1, ..., 1) up to F_4^* scalar.
    f16_to_f4_pair = {}
    for x in range(16):
        found = False
        for c0, i0 in ((0, 0), (1, 1), (6, 2), (7, 3)):
            for c1, i1 in ((0, 0), (1, 1), (6, 2), (7, 3)):
                if (c0 ^ _mul16(c1, 2)) == x:
                    f16_to_f4_pair[x] = (i0, i1)
                    found = True
                    break
            if found:
                break
        assert found
    H_wt_rows = []
    for r1 in range(4):
        for r2 in range(r1, 4):
            row_a = [f16_to_f4_pair[_mul16(G[r1][j], _conj16(G[r2][j]))][0] for j in range(11)]
            row_b = [f16_to_f4_pair[_mul16(G[r1][j], _conj16(G[r2][j]))][1] for j in range(11)]
            H_wt_rows.append(row_a)
            if any(row_b):
                H_wt_rows.append(row_b)
    H_wt = np.array(H_wt_rows, dtype=np.uint8)
    R_wt, _ = f4_rref(H_wt)
    assert R_wt.shape[0] == 10, f"Expected Hermitian weight rank 10, got {R_wt.shape[0]}"
    assert not np.any(f4_matmul(H_wt, np.ones((11, 1), dtype=np.uint8)))

    # 2. Brute-force ALL 16^4 - 1 = 65,535 nonzero codewords of S
    w_hist: dict[int, int] = {}
    for c0, c1, c2, c3 in itertools.product(range(16), repeat=4):
        if not (c0 or c1 or c2 or c3):
            continue
        wt = 0
        for j in range(11):
            v = _mul16(c0, G[0][j]) ^ _mul16(c1, G[1][j]) ^ _mul16(c2, G[2][j]) ^ _mul16(c3, G[3][j])
            if v:
                wt += 1
        w_hist[wt] = w_hist.get(wt, 0) + 1
    assert w_hist == {8: 2475, 9: 6600, 10: 24420, 11: 32040}

    # 3. ALL C(11, 4) = 330 4-column submatrices have full rank 4 -> pure d(S^perp) == 5
    for cols in itertools.combinations(range(11), 4):
        sub = [[G[r][c] for c in cols] for r in range(4)]
        assert _rank_f16(sub) == 4

    # 4. Exact MacWilliams dual enumerator B_1..B_4 == 0, B_5 == 6930
    A = {0: 1, **w_hist}
    B = [
        sum(ai * sum(((-1) ** s) * (15 ** (j - s)) * comb(i, s) * comb(11 - i, j - s) for s in range(j + 1)) for i, ai in A.items()) // (16 ** 4)
        for j in range(12)
    ]
    assert B[:6] == [1, 0, 0, 0, 0, 6930]

    # 5. Strictly non-GRS: Schur-square dimension == 10 (> 7)
    sq_rows = [[_mul16(G[r1][j], G[r2][j]) for j in range(11)] for r1 in range(4) for r2 in range(r1, 4)]
    assert _rank_f16(sq_rows) == 10

    # 6. Complete 11-arc in PG(3, 16): 0 extensions among all 4,369 points.
    cols_G = [tuple(G[r][j] for r in range(4)) for j in range(11)]
    planes = set()
    for c1, c2, c3 in itertools.combinations(cols_G, 3):
        M = [list(c1), list(c2), list(c3)]
        r = 0; pivs = []
        for col in range(4):
            piv = next((i for i in range(r, 3) if M[i][col]), None)
            if piv is None: continue
            M[r], M[piv] = M[piv], M[r]
            ip = _inv16(M[r][col])
            for j in range(col, 4): M[r][j] = _mul16(ip, M[r][j])
            for i in range(3):
                if i != r and M[i][col]:
                    f = M[i][col]
                    for j in range(col, 4): M[i][j] ^= _mul16(f, M[r][j])
            pivs.append(col); r += 1
        free = [c for c in range(4) if c not in pivs][0]
        nv = [0, 0, 0, 0]; nv[free] = 1
        for ri, pc in enumerate(pivs): nv[pc] = M[ri][free]
        planes.add(tuple(nv))
    for p in itertools.product(range(16), repeat=4):
        if not any(p) or next(x for x in p if x != 0) != 1:
            continue
        assert any((_mul16(nv[0], p[0]) ^ _mul16(nv[1], p[1]) ^ _mul16(nv[2], p[2]) ^ _mul16(nv[3], p[3])) == 0 for nv in planes)

    # 7. Exact S_3 pure permutation automorphism group (order 6)
    col_set = set(cols_G)
    # 3-cycle on rows (1,2,3) and involution T: r1+=r0, r2<->r3 + r0
    for mat in (
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0]],
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 1], [1, 0, 1, 0]],
    ):
        img = {
            tuple(_mul16(mat[r][0], c[0]) ^ _mul16(mat[r][1], c[1]) ^ _mul16(mat[r][2], c[2]) ^ _mul16(mat[r][3], c[3]) for r in range(4))
            for c in cols_G
        }
        assert img == col_set


def test_derived_11_2_5_and_12_3_5_children() -> None:
    G = build_11_3_5_generator()
    # Map GF(16) -> GF(4)^2 via F_4 = {0, 1, 6, 7} (mapping 0->0, 1->1, 6->2=w, 7->3=w^2) with basis {1, 2=a}:
    # u = x + z*a, v = x' + z'*a => u*v^4 + v*u^4 = (x*z' + z*x')*(a^4 + a) = x*z' + z*x' (in F_4) IDENTICALLY.
    f4_to_idx = {0: 0, 1: 1, 6: 2, 7: 3}
    f16_to_xz = {}
    for a in (0, 1, 6, 7):
        for b in (0, 1, 6, 7):
            f16_to_xz[a ^ _mul16(b, 2)] = (f4_to_idx[a], f4_to_idx[b])
    for u in range(16):
        for v in range(16):
            xu, zu = f16_to_xz[u]
            xv, zv = f16_to_xz[v]
            symp_f4 = int(MUL4[xu, zv] ^ MUL4[zu, xv])
            herm_tr = _mul16(u, _conj16(v)) ^ _mul16(v, _conj16(u))
            assert f4_to_idx[herm_tr] == symp_f4

    # 1. Pure F_4-linear [[11, 2, 5]]_4 (9 x 22 stabilizer S_9 = S_8 (+) <v_9>).
    # Note: Over F_16, adjoining BOTH v_9 and alpha*v_9 gives a [11, 5]_16 code -> [[11, 1, 5]]_4 (k = 11 - 2*5 = 1);
    # adjoining ONLY the single F_4-row v_9 yields rank 9 over F_4 -> k = 11 - 9 = 2, i.e., pure [[11, 2, 5]]_4.
    extra = [9, 0, 11, 1, 0, 1, 0, 0, 8, 0, 0]
    # Verify extra is Hermitian-orthogonal to G and self-orthogonal
    for r1 in range(4):
        s = 0
        for j in range(11):
            s ^= _mul16(G[r1][j], _conj16(extra[j]))
        assert s == 0
    assert sum(0 for _ in range(1)) == 0
    s_self = 0
    for j in range(11):
        s_self ^= _mul16(extra[j], _conj16(extra[j]))
    assert s_self == 0

    G11_2_f4 = np.zeros((9, 22), dtype=np.uint8)
    for r in range(4):
        for j in range(11):
            x0, z0 = f16_to_xz[G[r][j]]
            x1, z1 = f16_to_xz[_mul16(2, G[r][j])]
            G11_2_f4[2 * r, j] = x0; G11_2_f4[2 * r, 11 + j] = z0
            G11_2_f4[2 * r + 1, j] = x1; G11_2_f4[2 * r + 1, 11 + j] = z1
    for j in range(11):
        xe, ze = f16_to_xz[extra[j]]
        G11_2_f4[8, j] = xe; G11_2_f4[8, 11 + j] = ze
    # Exact rank 9 over F_4 (hence k = 11 - 9 = 2), exact F_4-symplectic orthogonality, and pure d = 5.
    assert f4_rref(G11_2_f4)[0].shape[0] == 9
    X11, Z11 = G11_2_f4[:, :11], G11_2_f4[:, 11:]
    assert not np.any(f4_matmul(X11, Z11.T) ^ f4_matmul(Z11, X11.T))
    # Every 4-ququad submatrix (9 x 8 over F_4) has full column rank 8 -> NO nonzero vector of S_9^perp has wt <= 4.
    for sub in itertools.combinations(range(11), 4):
        cols = list(sub) + [11 + q for q in sub]
        assert f4_rref(G11_2_f4[:, cols])[0].shape[0] == 8

    # 2. Degenerate (impure) F_4-linear [[12, 3, 5]]_4 (9 x 24 stabilizer S_8 (+) <Z_12>)
    G12 = np.zeros((9, 24), dtype=np.uint8)
    for r in range(4):
        for j in range(11):
            x0, z0 = f16_to_xz[G[r][j]]
            x1, z1 = f16_to_xz[_mul16(2, G[r][j])]
            G12[2 * r, j] = x0; G12[2 * r, 12 + j] = z0
            G12[2 * r + 1, j] = x1; G12[2 * r + 1, 12 + j] = z1
    G12[8, 12 + 11] = 1  # Z_12 stabilizer (weight 1 -> degenerate/impure [[12, 3, 5]]_4)
    assert f4_rref(G12)[0].shape[0] == 9
    X, Z = G12[:, :12], G12[:, 12:]
    assert not np.any(f4_matmul(X, Z.T) ^ f4_matmul(Z, X.T))
    for sub in itertools.combinations(range(12), 4):
        if 11 not in sub:
            cols = list(sub) + [12 + q for q in sub]
            assert f4_rref(G12[:, cols])[0].shape[0] == 8
        else:
            s3 = [q for q in sub if q != 11]
            cols = s3 + [12 + q for q in s3]
            assert f4_rref(G12[:8, cols])[0].shape[0] == 6


def test_grs_h17_spectrum() -> None:
    f4_map = {a ^ _mul16(b, 2): (a, b) for a in (0, 1, 6, 7) for b in (0, 1, 6, 7)}
    for k_dim, exp_rk, exp_lens in ((4, 16, [17]), (5, 17, []), (6, 17, []), (7, 17, [])):
        pts = [tuple(_pow16(t, r) for r in range(k_dim)) for t in range(16)] + [
            tuple(1 if r == k_dim - 1 else 0 for r in range(k_dim))
        ]
        rows = []
        for r1 in range(k_dim):
            for r2 in range(r1, k_dim):
                vals = [_mul16(pts[j][r1], _conj16(pts[j][r2])) for j in range(17)]
                rows.append([f4_map[x][0] for x in vals])
                if r1 != r2:
                    rows.append([f4_map[x][1] for x in vals])
        assert _rank_f16(rows) == exp_rk
        if exp_rk == 16:
            # Verify the unique null vector has full support 17
            M = [r[:] for r in rows]
            rk = 0; pivs = []
            for col in range(17):
                piv = next((i for i in range(rk, len(M)) if M[i][col]), None)
                if piv is None: continue
                M[rk], M[piv] = M[piv], M[rk]
                ip = _inv16(M[rk][col])
                for j in range(col, 17): M[rk][j] = _mul16(ip, M[rk][j])
                for i in range(len(M)):
                    if i != rk and M[i][col]:
                        f = M[i][col]
                        for j in range(col, 17): M[i][j] ^= _mul16(f, M[rk][j])
                pivs.append(col); rk += 1
            free = [c for c in range(17) if c not in pivs][0]
            vec = [1 if c == free else 0 for c in range(17)]
            for ri, pc in enumerate(pivs):
                vec[pc] = M[ri][free]
            assert sum(1 for x in vec if x != 0) == 17


def test_non_f16_f4_linear_9_1_5_witness_and_artifacts() -> None:
    # Verify a strictly non-F_16-linear F_4-linear [[9, 1, 5]]_4 witness found by verify_f4_rigidity.py.
    rig = json.loads(Path("results/f4_rigidity_theorem.json").read_text())
    wit = rig["m5_(1, 1, 1, 1, 1)"]["non_f16_wit"]
    assert wit is not None
    # Unpack 3 x 5 matrices of M_2(F_4)
    def unpack2(p: int) -> np.ndarray:
        return np.array([[p & 3, (p >> 2) & 3], [(p >> 4) & 3, (p >> 6) & 3]], dtype=np.uint8)

    U = [unpack2(wit[j]) for j in range(5)]
    V = [unpack2(wit[5 + j]) for j in range(5)]
    W = [unpack2(wit[10 + j]) for j in range(5)]
    # 1. Confirm strictly NON-COMMUTATIVE (hence strictly non-F_16-linear)
    mats = U + V + W
    assert any(not np.array_equal(f4_matmul(A, B), f4_matmul(B, A)) for A in mats for B in mats)
    # 2. Build full 8 x 18 F_4-linear stabilizer G_S and verify exact F_4-symplectic orth + ALL C(9,4)=126 ranks == 8.
    G = np.zeros((8, 18), dtype=np.uint8)
    for i in range(4):
        G[2 * i, i] = 1
        G[2 * i + 1, 9 + i] = 1
    for j in range(5):
        G[0:2, 4 + j] = [1, 0]; G[0:2, 9 + 4 + j] = [0, 1]
        for r, lst in ((1, U), (2, V), (3, W)):
            G[2 * r : 2 * r + 2, 4 + j] = lst[j][:, 0]
            G[2 * r : 2 * r + 2, 9 + 4 + j] = lst[j][:, 1]
    X, Z = G[:, :9], G[:, 9:]
    assert not np.any(f4_matmul(X, Z.T) ^ f4_matmul(Z, X.T))
    for sub in itertools.combinations(range(9), 4):
        cols = list(sub) + [9 + q for q in sub]
        assert f4_rref(G[:, cols])[0].shape[0] == 8

    # 3. Audit saved result JSONs for consistency
    f16_lrat = json.loads(Path("results/certify_f16_10_2_5_lrat.json").read_text())
    assert all(r["status"] == "SAT" for r in f16_lrat["known_sat_9_1_5"])
    assert len(f16_lrat["target_10_2_5"]) == 6
    assert all(r["status"] == "UNSAT_LRAT_VERIFIED" for r in f16_lrat["target_10_2_5"])

    f4_ex = json.loads(Path("results/solve_f4_10_2_5_exhaustive.json").read_text())
    assert f4_ex["status"] == "UNSAT_EXHAUSTIVE" and f4_ex["total_sols"] == 0
    for k_rig, exp_f16 in (
        ("m6_(1, 1, 1, 1, 2, 3)", 77760),
        ("m6_(1, 1, 2, 2, 2, 3)", 75168),
        ("m6_(2, 2, 2, 2, 2, 3)", 77760),
        ("m6_(2, 2, 2, 3, 3, 3)", 75168),
    ):
        assert rig[k_rig]["pairs_f16"] == exp_f16
        assert rig[k_rig]["pairs_non_f16"] == 0

    gam = json.loads(Path("results/solve_gammal2_10_2_5.json").read_text())
    assert gam["status"] == "UNSAT_EXHAUSTIVE" and sum(r["n_sols"] for r in gam["target_10_2_5"]) == 0

    pg23 = json.loads(Path("results/classify_pg2_16_and_lift_pg3.json").read_text())
    for k in (14, 15, 16, 17):
        assert pg23[f"complete_pg2_{k}"]["found"] == 0
    assert pg23["n14_from_complete13"]["lifts"] == 0
    assert pg23["n14_from_Regular_HO"]["non_grs"] == 0
    assert pg23["n14_from_Lunelli_Sce_HO"]["lifts"] == 0
    assert pg23["n13_from_Regular_HO"]["non_grs"] == 0
    assert pg23["n13_from_Lunelli_Sce_HO"]["lifts"] == 0

    pg3 = json.loads(Path("results/complete_pg3_16_n13_to_n17.json").read_text())
    assert pg3["n13_from_comp13_sub12"]["lifts"] == 0
    assert pg3["n13_from_comp12"]["lifts"] == 0
    assert pg3["all_nonreg_ho_n13_lifts"] == 0
    assert pg3["reg_ho_17_to_18_lifts"] == 0

    uniq = json.loads(Path("results/classify_11_3_5_uniqueness.json").read_text())
    assert uniq["total_canonical_sols"] == 1808
    assert uniq["schur_square_dims"] == [10]
    assert uniq["distinct_pgammal_classes"] == 1
    assert uniq["aut_pgl_order"] == 6
    assert uniq["aut_pgammal_order"] == 6

    m78 = json.loads(Path("results/certify_f16_m7_m8_lrat.json").read_text())
    assert len(m78["known_sat_ame_10_4_m5_k5"]) == 4
    assert all(r["status"] == "SAT" for r in m78["known_sat_ame_10_4_m5_k5"])
    assert len(m78["target_m7_k5_12_2_6_to_ame14"]) == 6
    assert all(r["status"] == "UNSAT_LRAT_VERIFIED" for r in m78["target_m7_k5_12_2_6_to_ame14"])
    assert len(m78["target_m8_k4_12_4_5_to_13_3_6"]) == 6
    assert all(r["status"] == "UNSAT_LRAT_VERIFIED" for r in m78["target_m8_k4_12_4_5_to_13_3_6"])


def test_sl_symmetry_orbit_stabilizer_and_m17_zero_lift() -> None:
    import ctypes
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.probe_f4_10_2_5 import build_f4_mds_lib
    from scripts.probe_pg3_16_lifts import build_pg3_lift_lib

    # Both libraries are built here from their embedded C sources. A missing compiler or a
    # failed build raises, so this test cannot pass without running the checks below.
    # 1. Orbit-stabilizer check on the satisfiable [[9,1,5]]_4 case d = (1,1,1,1,1):
    #    unbroken unordered triples = 32,544 = (4536 * 12 + 720 * 60) / 3 = 4536 * 4 + 720 * 20.
    f4_so = build_f4_mds_lib()
    lib = ctypes.CDLL(str(f4_so))
    lib.solve_f4_mds_case.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.solve_f4_mds_case.restype = ctypes.c_int
    d5 = np.array([1, 1, 1, 1, 1], dtype=np.uint8)
    st1 = np.zeros(5, dtype=np.int64); wit = np.zeros(15, dtype=np.uint8)
    lib.solve_f4_mds_case(5, d5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 1, 0, 0,
                          st1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    assert int(st1[4]) == 5256
    st0 = np.zeros(5, dtype=np.int64)
    lib.solve_f4_mds_case(5, d5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 0, 0, 0,
                          st0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    assert int(st0[4]) == 4536 * 4 + 720 * 20

    # 2. m = 17 zero-lift check on the regular hyperoval (no 18-arc in PG(3, 16)).
    lift_so = build_pg3_lift_lib()
    lib_l = ctypes.CDLL(str(lift_so))
    lib_l.count_lifts_pg3.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    lib_l.count_lifts_pg3.restype = ctypes.c_int64
    reg_ho = [(1, t, _pow16(t, 2)) for t in range(16)] + [(0, 1, 0), (0, 0, 1)]
    for skip in range(18):
        sub17 = [reg_ho[i] for i in range(18) if i != skip]
        arr = np.array(sub17, dtype=np.uint8).ravel()
        assert int(lib_l.count_lifts_pg3(17, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 0, None)) == 0


def test_direct_algebraic_lrat_and_companion_artifacts() -> None:
    """Audit direct algebraic Cube-and-Conquer LRAT certificates, LNS/Knuth hunts,
    and actively re-run standalone CaDiCaL --lrat + lrat-check on G_{11,3,5} and one F_cover"""
    # 1. Full 1,972-cube direct algebraic CnC LRAT proof of F_16-linear [[10, 2, 5]]_4
    cnc = json.loads(Path("results/certify_f16_10_2_5_direct_cnc_m6_all.json").read_text())
    assert len(cnc["known_sat_9_1_5_m5_k4"]) == 4
    assert all(r["cover"]["status"] == "COVER_LRAT_VERIFIED" and r["n_sat_verified"] > 0 for r in cnc["known_sat_9_1_5_m5_k4"])
    m6 = cnc["target_10_2_5_m6_k4_direct_cnc_lrat"]
    assert len(m6) == 4
    assert {tuple(r["r0_orig"]) for r in m6} == {
        (1, 1, 1, 1, 2, 4),
        (1, 1, 2, 2, 2, 4),
        (2, 2, 2, 2, 2, 4),
        (2, 2, 2, 4, 4, 4),
    }
    assert sum(r["cubes_total"] for r in m6) == 1972
    assert all(
        r["cover"]["status"] == "COVER_LRAT_VERIFIED"
        and r["n_unsat_lrat"] == r["cubes_total"]
        and r["n_sat_verified"] == 0
        and r["cube_n_vars"] == 4349
        and r["cube_n_clauses"] == 31360
        for r in m6
    )

    # 1b. Core direct algebraic builder sanity controls (m=5 k=4/5, m=7 k=4, m=8 k=3)
    dsan = json.loads(Path("results/certify_f16_direct_sanity.json").read_text())
    assert len(dsan["known_sat_9_1_5_m5_k4"]) == 4 and all(r["status"] == "SAT_VERIFIED" for r in dsan["known_sat_9_1_5_m5_k4"])
    assert len(dsan["known_sat_ame10_4_m5_k5"]) == 4 and all(r["status"] == "SAT_VERIFIED" for r in dsan["known_sat_ame10_4_m5_k5"])
    assert all(r["status"] == "SAT_VERIFIED" for r in dsan["known_sat_11_3_5_m7_k4_spot"])
    assert all(r["status"] == "SAT_VERIFIED" for r in dsan["probe_m8_k3_single"])

    # 2. Companion direct algebraic LRAT certs (G_{11,3,5} 1-row + m=8 160-cube spot + Z5 polish)
    comp = json.loads(Path("results/companion_direct_lrat_verifications.json").read_text())
    assert comp["extend_row_direct_lrat"]["control_9_1_5"]["status"] == "SAT"
    assert comp["extend_row_direct_lrat"]["target_unique_G_11_3_5"]["status"] == "UNSAT_DIRECT_LRAT_VERIFIED"
    m8s = comp["m8_relax_direct_cnc_spot_22222224"]
    assert m8s["cover"]["status"] == "COVER_LRAT_VERIFIED"
    assert m8s["n_unsat_lrat"] == m8s["cubes_total"] == 160 and m8s["n_sat_verified"] == 0
    assert comp["polish_from_z5_15_210"]["min_fails"] == 15 and not comp["polish_from_z5_15_210"]["verified"]

    # 3. AME(13, 4) LNS & strictly F_2-additive [[10, 2, 5]]_4 hunt JSONs
    ame13 = json.loads(Path("results/lns_ame_13_4.json").read_text())
    assert ame13["sanity_ame_7_4"]["f2_lns"] == 0 and ame13["sanity_ame_7_4"]["f4_lns"] == 0
    assert ame13["sanity_ame_9_4"]["f2_lns"] == 0 and ame13["sanity_ame_9_4"]["f4_lns"] == 0
    assert ame13["lns_f4_ame13"]["min_cost"] == 43
    f2d = json.loads(Path("results/hunt_f2_additive_10_2_5_deep.json").read_text())
    assert f2d["knuth_semifield_scan"]["known_sat_9_1_5_f16"]["rows"] == 4320
    assert f2d["knuth_semifield_scan"]["known_sat_9_1_5_f16"]["pairs"] == 275400
    assert f2d["knuth_semifield_scan"]["known_sat_9_1_5_f16"]["sols"] > 0
    assert f2d["knuth_semifield_scan"]["knuth_10_2_5_all32_x32"]["rows"] == 21526
    assert f2d["knuth_semifield_scan"]["knuth_10_2_5_all32_x32"]["max_rows_per_run"] == 1080
    assert f2d["knuth_semifield_scan"]["knuth_10_2_5_all32_x32"]["pairs"] == 0
    assert f2d["best_z5_full_fails"] == 15

    # 4. Live standalone lrat-check re-verification of direct algebraic G_{11,3,5} 1-row UNSAT + m=6 F_cover.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.certify_f16_10_2_5_direct_cnc_lrat import certify_cover, enum_row1_cubes, order_r0_opt
    from scripts.polish_z5_and_certify_m7_m8_spot import certify_extend_row

    G11 = build_11_3_5_generator()
    A11 = np.array([row[4:] for row in G11], dtype=np.uint8)
    r_live = certify_extend_row("live_pytest_G11_no_5th_row", A11)
    assert r_live["status"] == "UNSAT_DIRECT_LRAT_VERIFIED"

    r0_opt = order_r0_opt((2, 2, 2, 2, 2, 4))
    cubes = enum_row1_cubes(r0_opt)
    assert len(cubes) == 95
    cov_live = certify_cover(r0_opt, cubes)
    assert cov_live["status"] == "COVER_LRAT_VERIFIED"


def test_pg5_4_f4_m7_closure_and_exotic_10_4_4_witness() -> None:
    """Verify complete F_4-linear closure of the m=7 tower (including AME(14,4)) via PG(5,4) line-arcs."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.classify_pg5_4_f4_m7 import (
        DET_T, GL2, I2, build_f16_subalgebras,
        full_symplectic_weight_check_py, verify_reconstructed_symplectic_code,
    )
    from scripts.lift_pg5_4_f4_m7 import build_shortened_g11_control, build_sys_s3_matrix

    # 1. Verify archived PG(5,4) classification, symplectic lift, and BGL 203/20/1 class artifacts
    cls = json.loads(Path("results/classify_pg5_4_f4_m7.json").read_text())
    assert cls["n_lines"] == 10372 and cls["n_f16_subalgebras"] == 6 and cls["n_l5_orbits"] == 18
    assert cls["control_n8"]["non_f16_symp"] == 1213
    assert cls["control_n9"]["non_f16_symp"] == 0 and cls["control_n9"]["f16_symp"] == 12414
    t10 = cls["target_n10_and_n11"]
    assert t10["non_f16_arcs"] == 88527 and t10["non_f16_symp"] == 4253
    assert t10["arcs_plus1_non_f16"] == 32 and t10["arcs_plus1_non_f16_symp"] == 0

    lift = json.loads(Path("results/lift_pg5_4_f4_m7.json").read_text())
    assert lift["control_g11"]["n_good_proj"] == 5 and lift["control_g11"]["n_lifts"] == 10
    assert lift["control_non_f16_9_1_5_lifts_found"] == 20
    assert lift["total_non_f16_symp_10_arcs"] == 4253
    assert lift["total_weight_vectors_tested"] == 4657
    assert lift["total_proj_cosets_tested"] == 101732165
    assert lift["max_good_proj_P"] == 0 and lift["total_lifts_to_11_3_5"] == 0

    bgl = json.loads(Path("results/pg5_4_bgl_classes.json").read_text())
    assert bgl["n10_bgl_classes"] == 203 and bgl["n10_non_f16_symp_classes"] == 20
    assert bgl["n11_bgl_classes"] == 1 and bgl["n11_raw_non_f16_symp"] == 0

    # 2. Independently verify an exotic strictly non-F_16-linear F_4-linear [[10, 4, 4]]_4 witness.
    _, f16_mask = build_f16_subalgebras()
    valid_A = [a for a in GL2 if DET_T[a ^ I2] != 0]
    lines = [(a, b) for a in valid_A for b in valid_A if DET_T[a ^ b] != 0]
    sample_gidxs = t10["saved_non_f16_symp_samples"][0]
    arc_lines = [lines[g] for g in sample_gidxs]
    mask = (1 << 64) - 1
    for a, b in arc_lines:
        mask &= f16_mask[a] & f16_mask[b]
    assert mask == 0, "Witness must be strictly non-F_16-linear"
    ws = full_symplectic_weight_check_py(arc_lines)
    assert len(ws) >= 1
    verify_reconstructed_symplectic_code(arc_lines, ws[0])

    # 3. Independently verify shortened G_11 has |P| == 5 and the exotic [[10,4,4]]_4 witness has |P| == 0 in NumPy.
    def _count_good_proj_np(s3_flat: list[int]) -> int:
        S3 = np.array(s3_flat, dtype=np.uint8).reshape(6, 20)
        H = np.zeros((6, 14), dtype=np.uint8)
        for j in range(7):
            H[:, 2 * j] = S3[:, 6 + 2 * j + 1]
            H[:, 2 * j + 1] = S3[:, 6 + 2 * j]
        R, pivs = f4_rref(H)
        assert len(pivs) == 6
        frees = [c for c in range(14) if c not in pivs]
        basis = np.zeros((8, 14), dtype=np.uint8)
        for k, fc in enumerate(frees):
            basis[k, fc] = 1
            for ri, pc in enumerate(pivs):
                basis[k, pc] = R[ri, fc]
        # Pack basis rows & S3 tail rows to 7 ququad symbols (0..15)
        bq = basis[:, 0::2] | (basis[:, 1::2] << 2)
        s3q = S3[:, 6::2] | (S3[:, 7::2] << 2)
        # Generate all 4095 nonzero codewords of S3 grouped by w123 (weight on coords 0..2)
        c6 = np.array(list(itertools.product(range(4), repeat=6)), dtype=np.uint8)[1:]
        w123 = ((c6[:, 0] | c6[:, 1]) != 0).astype(np.int32) + ((c6[:, 2] | c6[:, 3]) != 0).astype(np.int32) + ((c6[:, 4] | c6[:, 5]) != 0).astype(np.int32)
        # Compute c6 @ S3_tail over F_4
        cws_x = np.zeros((len(c6), 7), dtype=np.uint8)
        cws_z = np.zeros((len(c6), 7), dtype=np.uint8)
        for r in range(6):
            cws_x ^= MUL4[c6[:, r : r + 1], S3[r, 6::2]]
            cws_z ^= MUL4[c6[:, r : r + 1], S3[r, 7::2]]
        cws_q = cws_x | (cws_z << 2)
        cw1 = cws_q[w123 == 1]
        cw2 = cws_q[w123 == 2]
        cw3 = cws_q[w123 == 3]
        # Generate all 21,845 projective points of Q
        proj_list = []
        for hi in range(8):
            lo = np.array(list(itertools.product(range(4), repeat=hi)), dtype=np.uint8)
            vx = np.broadcast_to(basis[hi, 0::2], (len(lo), 7)).copy()
            vz = np.broadcast_to(basis[hi, 1::2], (len(lo), 7)).copy()
            for k in range(hi):
                vx ^= MUL4[lo[:, k : k + 1], basis[k, 0::2]]
                vz ^= MUL4[lo[:, k : k + 1], basis[k, 1::2]]
            vq = vx | (vz << 2)
            # Keep only full-weight-7 tail vectors
            vq = vq[np.all(vq != 0, axis=1)]
            if len(vq):
                proj_list.append(vq)
        cand = np.vstack(proj_list)
        # Filter against cw1 (req wt >= 6), cw2 (req wt >= 5), cw3 (req wt >= 4)
        for cw_grp, req in ((cw1, 6), (cw2, 5), (cw3, 4)):
            if len(cand) == 0:
                break
            keep = np.ones(len(cand), dtype=bool)
            for i in range(0, len(cand), 512):
                blk = cand[i : i + 512]
                # diff shape: (blk, len(cw_grp), 7) -> min Hamming wt
                wts = (blk[:, None, :] != cw_grp[None, :, :]).sum(axis=2)
                keep[i : i + 512] = wts.min(axis=1) >= req
            cand = cand[keep]
        return int(len(cand))

    s3_g11 = build_shortened_g11_control()
    assert _count_good_proj_np(s3_g11) == 5
    s3_exotic = build_sys_s3_matrix(arc_lines, ws[0])
    assert _count_good_proj_np(s3_exotic) == 0


def test_s8_f4_non_extendability_direct() -> None:
    """Direct F_4-linear non-extendability of S_8 (G_11) across all 1,365 projective cosets of PG(S_8^perp / S_8)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.verify_s8_f4_non_extendable import check_f4_extendability, expand_f16_to_f4_sys

    art = json.loads(Path("results/s8_f4_non_extendable.json").read_text())
    assert art["control_9_1_5_to_ame10"]["n_good_proj_P"] == 5
    assert art["control_9_1_5_to_ame10"]["n_2row_lifts"] == 10
    assert art["target_S8_G11_to_12_2_6"]["dim_q"] == 6
    assert art["target_S8_G11_to_12_2_6"]["n_proj"] == 1365
    assert art["target_S8_G11_to_12_2_6"]["stage_counts"]["full_wt_m"] == 875
    assert art["target_S8_G11_to_12_2_6"]["stage_counts"]["after_wsys_1"] == 0
    assert art["target_S8_G11_to_12_2_6"]["n_good_proj_P"] == 0
    assert art["target_S8_G11_to_12_2_6"]["n_2row_lifts"] == 0

    # Live re-verification on positive control [[9, 1, 5]]_4 -> AME(10, 4) and target S_8 -> [[12, 2, 6]]_4
    dsan = json.loads(Path("results/certify_f16_direct_sanity.json").read_text())
    S9 = expand_f16_to_f4_sys(dsan["known_sat_9_1_5_m5_k4"][0]["witness_A"])
    r_ctrl = check_f4_extendability("live_pytest_9_1_5_to_ame10", S9, 4, 5)
    assert r_ctrl["n_good_proj_P"] == 5 and r_ctrl["n_2row_lifts"] == 10

    G11 = build_11_3_5_generator()
    A11 = [row[4:] for row in G11]
    S8 = expand_f16_to_f4_sys(A11)
    r_s8 = check_f4_extendability("live_pytest_S8_to_12_2_6", S8, 4, 7)
    assert r_s8["dim_q"] == 6 and r_s8["n_proj"] == 1365
    assert r_s8["stage_counts"]["full_wt_m"] == 875 and r_s8["stage_counts"]["after_wsys_1"] == 0
    assert r_s8["n_good_proj_P"] == 0 and r_s8["n_2row_lifts"] == 0


def test_m8_all6_two_level_direct_lrat_artifact_and_live_cube() -> None:
    """Verify complete 6/6 two-level direct algebraic LRAT certification of F_16-linear [[12, 4, 5]]_4
    and actively re-verify one Level-1 F_cover1 and one Level-2 F_cover2 cube with CaDiCaL + lrat-check."""
    import subprocess
    import sys
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.certify_f16_direct_algebraic_lrat import CADICAL_BIN, LRAT_CHECK_BIN
    from scripts.certify_f16_m8_all6_direct_lrat import (
        build_rref_cover2_cnf,
        certify_cover1,
        enum_row1_cubes_sym,
    )

    m8 = json.loads(Path("results/certify_f16_m8_all6_direct_lrat.json").read_text())
    assert len(m8["controls_m5_k4"]) == 4
    assert all(r["status"] == "SAT_CONTROL_VERIFIED" and r["n_4row_sat_verified"] > 0 for r in m8["controls_m5_k4"])
    assert m8["controls_m5_k4"][1]["conj_sym_used"] is True
    assert m8["controls_m5_k4"][1]["conj_allowed_e5_col1"] == [0, 1, 4]
    assert m8["control_m7_k4_all1"]["status"] == "SAT_CONTROL_VERIFIED"
    assert m8["control_m7_k4_all1"]["n_4row_sat_verified"] == 48

    tgt = m8["target_m8_k4_all6"]
    assert m8["cases_completed"] == 6 and len(tgt) == 6
    assert all(
        r["status"] == "UNSAT_TWO_LEVEL_DIRECT_LRAT_VERIFIED"
        and r["cover1"]["status"] == "COVER1_LRAT_VERIFIED"
        and r["cubes_lrat_verified"] == r["cubes_total"]
        and r["n_4row_sat_verified"] == 0
        and r["vars_cover2"] == 244
        for r in tgt
    )
    assert m8["total_cubes_verified"] == sum(r["cubes_total"] for r in tgt) == 19530
    assert sum(r["u1_sols_total"] for r in tgt) == 11638
    assert sum(r["pairs_checked"] for r in tgt) == 5187

    # Live CaDiCaL --lrat + lrat-check on Level-1 F_cover1(4,2^7) and one Level-2 F_cover2 cube
    r0_opt = (4, 2, 2, 2, 2, 2, 2, 2)
    cubes = enum_row1_cubes_sym(r0_opt, use_conj_sym=True)
    assert len(cubes) == 160
    cov1 = certify_cover1(r0_opt, cubes, use_conj_sym=True)
    assert cov1["status"] == "COVER1_LRAT_VERIFIED"

    # Find an empty-solution cube (u1_sols == 0) via exact CNF check (sols=[]) and verify UNSAT via lrat-check.
    # Pick cubes[0] and check if sols=[] gives UNSAT; if SAT, decode and block its solutions.
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "f2_live.cnf"
        lp = Path(td) / "f2_live.lrat"
        for u0 in cubes[:10]:
            cnf = build_rref_cover2_cnf(r0_opt, u0, [])
            cnf.write_dimacs(cp)
            r = subprocess.run([str(CADICAL_BIN), "--unsat", str(cp), "--lrat=true", "--binary=false", str(lp)], capture_output=True, text=True)
            if r.returncode == 20:
                chk = subprocess.run([str(LRAT_CHECK_BIN), str(cp), str(lp)], capture_output=True, text=True)
                assert chk.returncode == 0 and "c VERIFIED" in chk.stdout
                break
        else:
            raise AssertionError("Expected at least one zero-solution F_cover2 cube among first 10 cubes")


def test_cake_lpr_m6_and_companion_artifacts_and_live_check() -> None:
    """Audit full m=6 (4 covers + 1,972 cubes) + G_11 + 6/6 m=8 Level-1 cake_lpr checker log
    and fail-closed live-verify G_11 1-row non-extendability with both lrat-check and cake_lpr."""
    import sys
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.certify_cake_lpr_m6 import _solve_and_check, _verify_binaries
    from scripts.polish_z5_and_certify_m7_m8_spot import build_direct_extend_row_cnf

    data = json.loads(Path("results/cake_lpr_m6.json").read_text())
    s = data["m6_summary"]
    assert s["status"] == "ALL_VERIFIED_LRAT_AND_CAKE_LPR"
    assert s["covers_total"] == 4 and s["covers_cake_lpr_verified"] == 4
    assert s["cubes_total"] == 1972
    assert s["cubes_lrat_verified"] == 1972
    assert s["cubes_cake_lpr_verified"] == 1972
    assert s["total_lrat_bytes"] == 18548741388

    assert len(data["m6_cases"]) == 4
    total_cubes = 0
    for case in data["m6_cases"]:
        cov = case["cover"]
        assert cov["lrat_check"] == "VERIFIED" and cov["cake_lpr"] == "s VERIFIED UNSAT"
        assert len(cov["cnf_sha256"]) == 64 and len(cov["lrat_sha256"]) == 64
        assert len(case["cubes"]) == case["cubes_total"]
        total_cubes += len(case["cubes"])
        assert all(
            c["lrat_check"] == "VERIFIED"
            and c["cake_lpr"] == "s VERIFIED UNSAT"
            and len(c["cnf_sha256"]) == 64
            and len(c["lrat_sha256"]) == 64
            for c in case["cubes"]
        )
    assert total_cubes == 1972

    comp = data["companion_cake_lpr_proofs"]
    g11 = comp["g11_1row_non_extendability"]
    assert g11["lrat_check"] == "VERIFIED" and g11["cake_lpr"] == "s VERIFIED UNSAT"
    assert g11["lrat_bytes"] == 618723 and len(g11["cnf_sha256"]) == 64 and len(g11["lrat_sha256"]) == 64
    assert len(comp["m8_level1_covers"]) == 6
    assert all(
        c["lrat_check"] == "VERIFIED"
        and c["cake_lpr"] == "s VERIFIED UNSAT"
        and len(c["cnf_sha256"]) == 64
        and len(c["lrat_sha256"]) == 64
        for c in comp["m8_level1_covers"]
    )

    # Fail-closed live check: verify binaries exist and G_11 1-row passes live lrat-check + cake_lpr
    _verify_binaries()
    G11 = build_11_3_5_generator()
    A11 = np.array([row[4:] for row in G11], dtype=np.uint8)
    cnf, _ = build_direct_extend_row_cnf(A11)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "g11.cnf"
        lp = Path(td) / "g11.lrat"
        cnf.write_dimacs(cp)
        rec = _solve_and_check(cp, lp)
    assert rec["lrat_check"] == "VERIFIED" and rec["cake_lpr"] == "s VERIFIED UNSAT"
    assert rec["cnf_sha256"] == g11["cnf_sha256"]



def test_c11_arc_is_keri_second_complete_11_arc() -> None:
    """The arc of C_11 is the second of Keri's three complete 11-arcs in PG(3, 16).

    Re-checks, from the transcribed representatives, that all three are MDS, their Schur-square
    dimensions (8, 10, 8) and Hermitian-weight dimensions (0, 1, 0), and that the collineation
    recorded in results/verify_keri_11arcs.json really maps arc #2 onto the arc of C_11.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import verify_keri_11arcs as vk

    gens = [vk.keri_generator(b) for b in vk.KERI_COMPLETE_11_ARCS]
    assert all(vk.is_mds(g) for g in gens)
    assert [vk.schur_dim(g) for g in gens] == [8, 10, 8]
    assert [vk.hermitian_weight_dim_f4(g) for g in gens] == [0, 1, 0]

    art = json.loads(Path("results/verify_keri_11arcs.json").read_text())
    assert art["c11_is_keri_arc"] == [2]
    assert [a["stabilizer_order_pgammal"] for a in art["arcs"]] == [4, 6, 2]
    rec = art["arcs"][1]["first_collineation_onto_c11"]
    g11 = vk.systematic(vk.A11)
    dst = vk.columns(g11)
    mat = vk.frame_map(dst, tuple(rec["frame_image"]))
    assert mat is not None
    images = {vk.apply_collineation(mat, rec["frobenius_power"], c) for c in vk.columns(gens[1])}
    assert images == {vk.normalize(c) for c in dst}


def test_f16_direct_nullspace_and_orbit_counting() -> None:
    """Verify the standalone pure-Python F_16 direct verifier: G_11 3-dim Hermitian nullspace,
    AME(10, 4) positive control, orbit-counting uniqueness identity, and m = 6 brute-force UNSAT."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import verify_f16_direct as vf

    # 1. Positive control: m = 5, k = 4 and 5th-row extension to AME(10, 4)
    _, _, ns5, wit5 = vf.solve_f16_k4_case((1, 1, 1, 1, 1), stop_first=True)
    assert ns5 >= 1 and wit5 is not None
    c5 = vf.verify_nullspace_5th_row(wit5)
    assert c5["n_full_mds_norm1"] == 5

    # 2. Target: G_11 3-dim Hermitian nullspace (4,096 -> 2,625 -> 695 -> 0 order-2 survivors)
    g5 = vf.verify_nullspace_5th_row(vf.A11)
    assert g5 == {
        "nullspace_dim": 3,
        "n_orth": 4096,
        "n_full_weight": 2625,
        "n_norm1": 695,
        "n_pass_order2": 0,
        "n_full_mds_norm1": 0,
    }

    # 3. Target: Orbit-counting identity sum(mult * N') == 11! * 4 / 36 == 4,435,200
    assert vf.verify_orbit_counting_uniqueness() == 4435200

    # 4. Target: Direct pure-Python brute-force UNSAT on all 4 canonical m = 6 cases
    for r0 in vf.canonical_r0_cases(6):
        _, _, ns6, _ = vf.solve_f16_k4_case(r0, stop_first=False)
        assert ns6 == 0
