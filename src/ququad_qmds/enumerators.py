"""Exact MacWilliams, Rains quantum shadow, and MDS/self-dual weight enumerators."""

from __future__ import annotations

from fractions import Fraction
from math import comb
from typing import Optional

def _poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] += ai * bj
    return out


def _poly_pow(base: list[Fraction], exp: int) -> list[Fraction]:
    res = [Fraction(1)]
    b = list(base)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mul(res, b)
        b = _poly_mul(b, b)
        e >>= 1
    return res


def hamming_macwilliams_matrix(n: int, q: int) -> list[list[Fraction]]:
    p_id = [Fraction(1), Fraction(q * q - 1)]
    p_nz = [Fraction(1), Fraction(-1)]
    pows_id = [_poly_pow(p_id, e) for e in range(n + 1)]
    pows_nz = [_poly_pow(p_nz, e) for e in range(n + 1)]
    K = [[Fraction(0)] * (n + 1) for _ in range(n + 1)]
    for r in range(n + 1):
        poly = _poly_mul(pows_id[n - r], pows_nz[r])
        for j in range(n + 1):
            K[j][r] = poly[j]
    return K


def hamming_shadow_matrix(n: int, q: int) -> list[list[Fraction]]:
    p_id = [Fraction(1), Fraction(q * q - 1)]
    p_sh = [Fraction(-1, q - 1), Fraction(1, q - 1)]
    pows_id = [_poly_pow(p_id, e) for e in range(n + 1)]
    pows_sh = [_poly_pow(p_sh, e) for e in range(n + 1)]
    S = [[Fraction(0)] * (n + 1) for _ in range(n + 1)]
    for r in range(n + 1):
        poly = _poly_mul(pows_id[n - r], pows_sh[r])
        for j in range(n + 1):
            S[j][r] = poly[j]
    return S


def mds_weight_enumerators(n: int, k: int, d: int, q: int) -> tuple[list[int], list[int]]:
    """Exact unique (A, B) for a quantum MDS code [[n, k, d]]_q (k = n - 2d + 2)."""
    if k != n - 2 * d + 2:
        raise ValueError(f"[[{n},{k},{d}]]_{q} is not MDS (expected k={n - 2 * d + 2})")
    q2 = q * q
    A = [0] * (n + 1)
    B = [0] * (n + 1)
    A[0] = 1
    B[0] = 1
    d_perp = n - d + 2
    for j in range(d_perp, n + 1):
        s = 0
        for ell in range(j - d_perp + 1):
            s += ((-1) ** ell) * comb(j - 1, ell) * (q2 ** (j - d_perp - ell))
        A[j] = comb(n, j) * (q2 - 1) * s
    for j in range(d, n + 1):
        s = 0
        for ell in range(j - d + 1):
            s += ((-1) ** ell) * comb(j - 1, ell) * (q2 ** (j - d - ell))
        B[j] = comb(n, j) * (q2 - 1) * s
    return A, B


def solve_unique_self_dual_enumerator(n: int, d: int, q: int, even_only: bool = False) -> Optional[list[int]]:
    """Solve B_j = A_j for a self-dual [[n, 0, d]]_q code by exact Fraction elimination."""
    K = hamming_macwilliams_matrix(n, q)
    scale = Fraction(1, q ** n)
    if even_only:
        unknowns = [r for r in range(d, n + 1) if r % 2 == 0]
        eq_js = [j for j in range(0, n + 1) if j % 2 == 0][: len(unknowns)]
    else:
        unknowns = list(range(d, n + 1))
        eq_js = list(range(len(unknowns)))
    m = len(unknowns)
    M = [[K[j][r] * scale - (Fraction(1) if j == r else Fraction(0)) for r in unknowns] for j in eq_js]
    rhs = [(Fraction(1) if j == 0 else Fraction(0)) - K[j][0] * scale for j in eq_js]
    aug = [M[i] + [rhs[i]] for i in range(m)]
    for col in range(m):
        piv = None
        for r in range(col, m):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(m):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(m + 1)]
    A = [Fraction(0)] * (n + 1)
    A[0] = Fraction(1)
    for idx, r in enumerate(unknowns):
        A[r] = aug[idx][m]
    B = [sum(K[j][r] * A[r] for r in range(n + 1)) * scale for j in range(n + 1)]
    if B != A:
        return None
    if not all(v.denominator == 1 and v >= 0 for v in A):
        return None
    return [int(v) for v in A]

