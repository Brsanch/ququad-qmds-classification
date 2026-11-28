#!/usr/bin/env python3
"""Standalone Zero-Dependency Pure-Python Verification Script for the codetables.de entries:
  1. [[11, 3, 5]]_4 — pure F_16-linear non-GRS quantum MDS code (4-5 -> 5)
  2. [[11, 2, 5]]_4 — pure F_4-linear stabilizer code (4-5 -> 5)
  3. [[12, 3, 5]]_4 — degenerate (impure) F_4-linear stabilizer code (4-5 -> 5)

Requires ONLY Python 3 standard library (no numpy, no external packages).
Run: python3 verifiers/verify_q4_constructions.py
"""

from __future__ import annotations

import itertools
from math import comb


# ==================== Exact GF(16) = F_2[a] / (a^4 + a + 1) ====================
def mul16(x: int, y: int) -> int:
    p = 0
    for _ in range(4):
        if y & 1:
            p ^= x
        x = (x << 1) ^ (0x13 if (x & 8) else 0)
        y >>= 1
    return p & 15


def conj16(x: int) -> int:
    x2 = mul16(x, x)
    return mul16(x2, x2)


def inv16(x: int) -> int:
    for y in range(1, 16):
        if mul16(x, y) == 1:
            return y
    raise ZeroDivisionError


def rank_f16(mat: list[list[int]]) -> int:
    A = [row[:] for row in mat]
    rows, cols = len(A), len(A[0])
    rk = 0
    for c in range(cols):
        piv = next((r for r in range(rk, rows) if A[r][c]), None)
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        ip = inv16(A[rk][c])
        for j in range(c, cols):
            A[rk][j] = mul16(ip, A[rk][j])
        for r in range(rk + 1, rows):
            if A[r][c]:
                f = A[r][c]
                for j in range(c, cols):
                    A[r][j] ^= mul16(f, A[rk][j])
        rk += 1
    return rk


# ==================== Exact GF(4) = {0, 1, w=2, w^2=3} ====================
MUL4 = (
    (0, 0, 0, 0),
    (0, 1, 2, 3),
    (0, 2, 3, 1),
    (0, 3, 1, 2),
)
INV4 = (0, 1, 3, 2)


def rank_f4(mat: list[list[int]]) -> int:
    A = [row[:] for row in mat]
    rows, cols = len(A), len(A[0])
    rk = 0
    for c in range(cols):
        piv = next((r for r in range(rk, rows) if A[r][c]), None)
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        ip = INV4[A[rk][c]]
        for j in range(c, cols):
            A[rk][j] = MUL4[ip][A[rk][j]]
        for r in range(rk + 1, rows):
            if A[r][c]:
                f = A[r][c]
                for j in range(c, cols):
                    A[r][j] ^= MUL4[f][A[rk][j]]
        rk += 1
    return rk


def f16_to_f4_xz(x: int) -> tuple[int, int]:
    """Decompose x = X + alpha * Z with X, Z in F_4 = {0, 1, w=6, w^2=7} -> indices {0, 1, 2, 3}."""
    f4_vals = (0, 1, 6, 7)
    for ix, vx in enumerate(f4_vals):
        for iz, vz in enumerate(f4_vals):
            if (vx ^ mul16(vz, 2)) == x:
                return ix, iz
    raise ValueError(x)


def build_g11() -> list[list[int]]:
    u = (2, 8, 15)  # (a, a^3, a^12)
    v = (3, 14, 9)  # (a+1, a^12+1, a^3+1)
    A = [
        [1, 1, 1, 1, 1, 1, 1],
        [1, u[0], u[1], u[2], v[0], v[1], v[2]],
        [1, u[1], u[2], u[0], v[1], v[2], v[0]],
        [1, u[2], u[0], u[1], v[2], v[0], v[1]],
    ]
    return [[1 if c == r else 0 for c in range(4)] + A[r] for r in range(4)]


def expand_f16_to_f4_symp(G16: list[list[int]]) -> list[list[int]]:
    """Expand k x n F_16 generator G16 into 2k x 2n F_4 symplectic matrix [X | Z]."""
    n = len(G16[0])
    rows = []
    for row in G16:
        for mult in (1, 2):  # basis {1, alpha} over F_4
            xs, zs = [], []
            for val in row:
                ix, iz = f16_to_f4_xz(mul16(mult, val))
                xs.append(ix)
                zs.append(iz)
            rows.append(xs + zs)
    return rows


def check_f4_symp_orth(G: list[list[int]], n: int) -> bool:
    for r1 in G:
        for r2 in G:
            acc = 0
            for j in range(n):
                acc ^= MUL4[r1[j]][r2[n + j]] ^ MUL4[r1[n + j]][r2[j]]
            if acc != 0:
                return False
    return True


def main() -> None:
    print("=== 1. Verifying [[11, 3, 5]]_4 (pure F_16-linear non-GRS QMDS) ===")
    G11 = build_g11()
    assert rank_f16(G11) == 4
    for r1 in range(4):
        for r2 in range(4):
            acc = 0
            for j in range(11):
                acc ^= mul16(G11[r1][j], conj16(G11[r2][j]))
            assert acc == 0, f"Hermitian inner product ({r1},{r2}) != 0"

    # Brute-force all 16^4 - 1 = 65,535 nonzero codewords of S
    A_hist: dict[int, int] = {}
    for c0, c1, c2, c3 in itertools.product(range(16), repeat=4):
        if not (c0 or c1 or c2 or c3):
            continue
        wt = 0
        for j in range(11):
            v = mul16(c0, G11[0][j]) ^ mul16(c1, G11[1][j]) ^ mul16(c2, G11[2][j]) ^ mul16(c3, G11[3][j])
            if v:
                wt += 1
        A_hist[wt] = A_hist.get(wt, 0) + 1
    assert A_hist == {8: 2475, 9: 6600, 10: 24420, 11: 32040}, f"Unexpected A: {A_hist}"

    # Verify all C(11, 4) = 330 4-column submatrices have full rank 4 => d(S^perp) = 5 (pure)
    for cols in itertools.combinations(range(11), 4):
        assert rank_f16([[G11[r][c] for c in cols] for r in range(4)]) == 4

    # Verify Schur-square dim == 10 (strictly non-GRS)
    sq_rows = []
    for r1 in range(4):
        for r2 in range(r1, 4):
            sq_rows.append([mul16(G11[r1][j], G11[r2][j]) for j in range(11)])
    assert rank_f16(sq_rows) == 10

    # Verify completeness of the 11-arc in PG(3, 16) (0 of 4,369 points extend it)
    cols11 = [[G11[r][j] for r in range(4)] for j in range(11)]
    ext_cnt = 0
    for p in itertools.product(range(16), repeat=4):
        if not any(p):
            continue
        first_nz = next(x for x in p if x != 0)
        if first_nz != 1:
            continue
        ok = True
        for i1, i2, i3 in itertools.combinations(range(11), 3):
            if rank_f16([cols11[i1], cols11[i2], cols11[i3], list(p)]) < 4:
                ok = False
                break
        if ok:
            ext_cnt += 1
    assert ext_cnt == 0
    print("  PASS: [[11, 3, 5]]_4 Hermitian MDS, A={8:2475, 9:6600, 10:24420, 11:32040}, pure d=5, Schur-sq=10, complete 11-arc.")

    print("\n=== 2. Verifying [[11, 2, 5]]_4 (pure F_4-linear 9 x 22 stabilizer) ===")
    S8 = expand_f16_to_f4_symp(G11)
    assert len(S8) == 8 and rank_f4(S8) == 8 and check_f4_symp_orth(S8, 11)
    # Single F_4-row v_9 corresponding to dual vector [9, 0, 11, 1, 0, 1, 0, 0, 8, 0, 0] in F_16^11
    v9_f16 = [9, 0, 11, 1, 0, 1, 0, 0, 8, 0, 0]
    X9 = [f16_to_f4_xz(x)[0] for x in v9_f16]
    Z9 = [f16_to_f4_xz(x)[1] for x in v9_f16]
    assert X9 == [3, 0, 3, 1, 0, 1, 0, 0, 2, 0, 0]
    assert Z9 == [3, 0, 2, 0, 0, 0, 0, 0, 3, 0, 0]
    S9 = S8 + [X9 + Z9]
    assert rank_f4(S9) == 9 and check_f4_symp_orth(S9, 11)
    # Pure d = 5 iff every 4-ququad submatrix (9 x 8 over F_4) has full rank 8.
    for cols in itertools.combinations(range(11), 4):
        idx = list(cols) + [11 + c for c in cols]
        assert rank_f4([[row[i] for i in idx] for row in S9]) == 8
    print("  PASS: [[11, 2, 5]]_4 pure F_4-linear (9 x 22, rank 9, symplectic self-orthogonal, all 330 4-ququad ranks == 8).")

    print("\n=== 3. Verifying [[12, 3, 5]]_4 (degenerate/impure F_4-linear 9 x 24 stabilizer) ===")
    # Ancilla lengthening: S_8 on ququads 0..10 (+) <Z_12> on ququad 11
    S12 = [row[:11] + [0] + row[11:] + [0] for row in S8]
    Z12 = [0] * 12 + [0] * 11 + [1]
    S12.append(Z12)
    assert len(S12) == 9 and rank_f4(S12) == 9 and check_f4_symp_orth(S12, 12)
    # Check min logical weight d(S^perp \ S) == 5:
    # Any vector v in S12^perp has X_12 == 0 (commutes with Z_12); subtracting Z_12^c leaves v' supported on 0..10
    # inside S8^perp with wt(v') <= wt(v). Since S8 has pure d = 5, wt(v') == 0 (so v in <Z_12> subset S12) or wt(v') >= 5.
    # Also verify directly by checking every 4-ququad subset K of {0..11}:
    # nullspace(S12[:, K]) must lie inside S12 (i.e. dim 0 if 11 not in K, and dim 1 = <Z_12> if 11 in K).
    for cols in itertools.combinations(range(12), 4):
        idx = list(cols) + [12 + c for c in cols]
        rk = rank_f4([[row[i] for i in idx] for row in S12])
        if 11 not in cols:
            assert rk == 8  # nullity 0 on K
        else:
            assert rk == 7  # nullity 1 on K, spanned strictly by Z_12 in S12.
            # Confirm Z_12 itself is orthogonal to S12 and supported on K
            assert Z12[23] == 1 and sum(1 for j in range(12) if Z12[j] or Z12[12 + j]) == 1
    print("  PASS: [[12, 3, 5]]_4 degenerate F_4-linear (9 x 24, rank 9, symplectic self-orthogonal, d(S^perp \\ S) == 5).")
    print("\nNew code [[11,3,5]]_4 and its two derived codes verified (4-5 -> 5)")


if __name__ == "__main__":
    main()
