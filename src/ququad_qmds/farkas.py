"""Exact arbitrary-precision integer Farkas infeasibility certificates.

Given a linear feasibility system over x >= 0:
    A_eq @ x == b_eq
    A_ub @ x <= b_ub
where every entry is an exact Python int or Fraction, a Farkas certificate
consists of exact integer vectors (y_eq, y_ub) with y_ub >= 0 such that:
    (y_eq^T A_eq + y_ub^T A_ub)_j >= 0   for all columns j,
    y_eq^T b_eq + y_ub^T b_ub < 0.

Verification uses ONLY Python arbitrary-precision integers/Fractions
(zero floating-point arithmetic and zero solver trust).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from typing import Sequence

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class FarkasCertificate:
    """Verified exact integer Farkas certificate of LP infeasibility."""

    y_eq: tuple[int, ...]
    y_ub: tuple[int, ...]
    rhs_dot: int
    min_col_dot: int
    nnz_eq: int
    nnz_ub: int


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // gcd(a, b) if a and b else abs(a or b)


def _to_fraction_matrix(rows: Sequence[Sequence[int | Fraction]]) -> list[list[Fraction]]:
    return [[v if isinstance(v, Fraction) else Fraction(v) for v in row] for row in rows]


def _to_fraction_vec(vec: Sequence[int | Fraction]) -> list[Fraction]:
    return [v if isinstance(v, Fraction) else Fraction(v) for v in vec]


def verify_farkas_exact(
    A_eq: Sequence[Sequence[int | Fraction]],
    b_eq: Sequence[int | Fraction],
    A_ub: Sequence[Sequence[int | Fraction]],
    b_ub: Sequence[int | Fraction],
    y_eq: Sequence[int],
    y_ub: Sequence[int],
    n_vars: int,
) -> tuple[bool, int, int]:
    """Verify a Farkas certificate in exact rational/integer arithmetic."""
    if len(y_eq) != len(A_eq) or len(y_ub) != len(A_ub):
        return False, 0, 0
    if any(v < 0 for v in y_ub):
        return False, 0, 0

    rhs = Fraction(0)
    for y, b in zip(y_eq, b_eq):
        if y:
            rhs += y * (b if isinstance(b, Fraction) else Fraction(b))
    for y, b in zip(y_ub, b_ub):
        if y:
            rhs += y * (b if isinstance(b, Fraction) else Fraction(b))
    if rhs >= 0:
        return False, int(rhs.numerator), 0

    col_sums = [Fraction(0)] * n_vars
    for y, row in zip(y_eq, A_eq):
        if y:
            for j, a in enumerate(row):
                if a:
                    col_sums[j] += y * (a if isinstance(a, Fraction) else Fraction(a))
    for y, row in zip(y_ub, A_ub):
        if y:
            for j, a in enumerate(row):
                if a:
                    col_sums[j] += y * (a if isinstance(a, Fraction) else Fraction(a))

    min_col = min(col_sums) if col_sums else Fraction(0)
    if min_col < 0:
        return False, int(rhs.numerator), int(min_col.numerator)

    denom = rhs.denominator
    for c in col_sums:
        denom = _lcm(denom, c.denominator)
    rhs_int = int(rhs * denom)
    min_col_int = int(min_col * denom)
    return (rhs_int < 0 and min_col_int >= 0), rhs_int, min_col_int


def _rationalize_to_ints(
    y_eq_f: np.ndarray,
    y_ub_f: np.ndarray,
    max_denom: int,
    zero_tol: float = 1e-11,
) -> tuple[list[int], list[int]]:
    fracs_eq = [
        Fraction(0) if abs(float(v)) < zero_tol else Fraction(float(v)).limit_denominator(max_denom)
        for v in y_eq_f
    ]
    fracs_ub = [
        Fraction(0) if float(v) <= zero_tol else Fraction(float(v)).limit_denominator(max_denom)
        for v in y_ub_f
    ]
    denom = 1
    for f in fracs_eq:
        denom = _lcm(denom, f.denominator)
    for f in fracs_ub:
        denom = _lcm(denom, f.denominator)
    ints_eq = [int(f * denom) for f in fracs_eq]
    ints_ub = [int(f * denom) for f in fracs_ub]
    g = 0
    for v in ints_eq:
        g = gcd(g, abs(v))
    for v in ints_ub:
        g = gcd(g, abs(v))
    if g > 1:
        ints_eq = [v // g for v in ints_eq]
        ints_ub = [v // g for v in ints_ub]
    return ints_eq, ints_ub


def find_farkas_certificate(
    A_eq: Sequence[Sequence[int | Fraction]],
    b_eq: Sequence[int | Fraction],
    A_ub: Sequence[Sequence[int | Fraction]],
    b_ub: Sequence[int | Fraction],
    n_vars: int,
    *,
    strict_margin_tries: Sequence[float] = (0.0, 1e-7, 1e-6, 1e-5, 1e-4),
    row_scale: bool = True,
) -> tuple[str, FarkasCertificate | None]:
    """Check primal LP feasibility and extract an exact integer Farkas certificate if infeasible.

    Note: row_scale=True scales float rows for HiGHS numerical conditioning while ALWAYS
    verifying the final unscaled certificate against the original exact Fraction system!
    """
    m_eq = len(A_eq)
    m_ub = len(A_ub)

    A_eq_f = _to_fraction_matrix(A_eq)
    b_eq_f = _to_fraction_vec(b_eq)
    A_ub_f = _to_fraction_matrix(A_ub)
    b_ub_f = _to_fraction_vec(b_ub)

    eq_scales = np.ones(m_eq, dtype=np.float64)
    ub_scales = np.ones(m_ub, dtype=np.float64)

    A_eq_np = np.array([[float(v) for v in r] for r in A_eq_f], dtype=np.float64) if m_eq else np.zeros((0, n_vars))
    b_eq_np = np.array([float(v) for v in b_eq_f], dtype=np.float64) if m_eq else np.zeros((0,))
    A_ub_np = np.array([[float(v) for v in r] for r in A_ub_f], dtype=np.float64) if m_ub else np.zeros((0, n_vars))
    b_ub_np = np.array([float(v) for v in b_ub_f], dtype=np.float64) if m_ub else np.zeros((0,))

    if row_scale:
        for i in range(m_eq):
            s = max(float(np.max(np.abs(A_eq_np[i]))), abs(float(b_eq_np[i])))
            if s > 0.0:
                eq_scales[i] = 1.0 / s
                A_eq_np[i] *= eq_scales[i]
                b_eq_np[i] *= eq_scales[i]
        for i in range(m_ub):
            s = max(float(np.max(np.abs(A_ub_np[i]))), abs(float(b_ub_np[i])))
            if s > 0.0:
                ub_scales[i] = 1.0 / s
                A_ub_np[i] *= ub_scales[i]
                b_ub_np[i] *= ub_scales[i]

    primal_res = linprog(
        c=np.zeros(n_vars),
        A_ub=A_ub_np if m_ub else None,
        b_ub=b_ub_np if m_ub else None,
        A_eq=A_eq_np if m_eq else None,
        b_eq=b_eq_np if m_eq else None,
        bounds=(0, None),
        method="highs",
    )
    if primal_res.status == 0:
        return "FEASIBLE", None

    A_eq_T = A_eq_np.T
    A_ub_T = A_ub_np.T
    n_dual = 2 * m_eq + m_ub
    c_dual = np.ones(n_dual, dtype=np.float64)
    norm_eq = np.concatenate([b_eq_np, -b_eq_np, b_ub_np])[None, :]
    norm_rhs = np.array([-1.0], dtype=np.float64)
    dual_ub_mat = np.hstack([-A_eq_T, A_eq_T, -A_ub_T])

    for eps in strict_margin_tries:
        dual_ub_rhs = np.full(n_vars, -eps, dtype=np.float64)
        dres = linprog(
            c=c_dual,
            A_ub=dual_ub_mat,
            b_ub=dual_ub_rhs,
            A_eq=norm_eq,
            b_eq=norm_rhs,
            bounds=(0, None),
            method="highs",
        )
        if dres.status != 0 or dres.x is None:
            continue
        # Undo row scaling on dual multipliers
        y_eq_f = (dres.x[:m_eq] - dres.x[m_eq : 2 * m_eq]) * eq_scales
        y_ub_f = dres.x[2 * m_eq :] * ub_scales
        for max_denom in (100, 1_000, 10_000, 100_000, 10_000_000, 1_000_000_000):
            y_eq_i, y_ub_i = _rationalize_to_ints(y_eq_f, y_ub_f, max_denom)
            ok, rhs_i, min_c_i = verify_farkas_exact(
                A_eq_f, b_eq_f, A_ub_f, b_ub_f, y_eq_i, y_ub_i, n_vars
            )
            if ok:
                return "INFEASIBLE_CERTIFIED", FarkasCertificate(
                    y_eq=tuple(y_eq_i),
                    y_ub=tuple(y_ub_i),
                    rhs_dot=rhs_i,
                    min_col_dot=min_c_i,
                    nnz_eq=sum(1 for v in y_eq_i if v != 0),
                    nnz_ub=sum(1 for v in y_ub_i if v != 0),
                )

    for eps in (0.0, 1e-8, 1e-6):
        c_box = np.concatenate([b_eq_np, -b_eq_np, b_ub_np])
        dual_ub_rhs = np.full(n_vars, -eps, dtype=np.float64)
        dres = linprog(
            c=c_box,
            A_ub=dual_ub_mat,
            b_ub=dual_ub_rhs,
            bounds=(0, 1.0),
            method="highs",
        )
        if dres.status != 0 or dres.x is None or dres.fun >= -1e-9:
            continue
        y_eq_f = (dres.x[:m_eq] - dres.x[m_eq : 2 * m_eq]) * eq_scales
        y_ub_f = dres.x[2 * m_eq :] * ub_scales
        for max_denom in (1_000, 100_000, 10_000_000, 1_000_000_000):
            y_eq_i, y_ub_i = _rationalize_to_ints(y_eq_f, y_ub_f, max_denom)
            ok, rhs_i, min_c_i = verify_farkas_exact(
                A_eq_f, b_eq_f, A_ub_f, b_ub_f, y_eq_i, y_ub_i, n_vars
            )
            if ok:
                return "INFEASIBLE_CERTIFIED", FarkasCertificate(
                    y_eq=tuple(y_eq_i),
                    y_ub=tuple(y_ub_i),
                    rhs_dot=rhs_i,
                    min_col_dot=min_c_i,
                    nnz_eq=sum(1 for v in y_eq_i if v != 0),
                    nnz_ub=sum(1 for v in y_ub_i if v != 0),
                )

    return "INFEASIBLE_UNCERTIFIED", None
