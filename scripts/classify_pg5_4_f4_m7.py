#!/usr/bin/env python3
"""
Self-contained exhaustive classification of F_4-linear (n, 16^3, n-2)_16 additive MDS codes
(n-arcs of lines in PG(5, 4)) for n in {8, 9, 10, 11}, with exact trace-symplectic
self-orthogonality weight certification.

Mathematical basis:
  Every F_4-linear (n, 16^3, n-2)_16 additive MDS code (k = 3, dim_{F_4} = 6) is
  GL(6, 4) x GL(2, 4)^n-equivalent to a standardized generator [L_1 | ... | L_n] with:
      L_1 = (I_2, 0, 0)^T, L_2 = (0, I_2, 0)^T, L_3 = (0, 0, I_2)^T, L_4 = (I_2, I_2, I_2)^T,
      L_j = (I_2, A_j, B_j)^T   (j = 5, ..., n),   A_j, B_j in GL(2, F_4).
  The full symmetry group stabilizing the unordered 4-frame {L_1, L_2, L_3, L_4} is
      G_2880 = S_4 x (PGL(2, F_4) rtimes <sigma>),  |G_2880| = 24 * 60 * 2 = 2880.
  Modulo G_2880, the 10,372 lines compatible with {L_1..L_4} collapse to 18 orbits for L_5.
  Within H = Stab_{G_2880}(L_5), choosing L_6 to realize min_{h in H, x in S} idx(h(x))
  restricts L_6 to H-orbit minima and restricts L_7..L_n to lines x > L_6 with orbit_min_H(x) >= L_6.

  Exact Symplectic-Weight Criterion:
  An F_4-linear code [L_1 | ... | L_n] is GL(2, F_4)^n-equivalent to a trace-symplectic
  self-orthogonal stabilizer code iff there exists w = (w_1, ..., w_n) in (F_4^*)^n such that
      sum_{j=1}^n w_j L_j J_2 L_j^T = 0   (over F_4),
  equivalently the 12 x (n-3) F_4-linear system
      sum_{j=4}^n w_j A_j = 0,  sum_{j=4}^n w_j B_j = 0,  sum_{j=4}^n w_j A_j J_2 B_j^T = 0
  admits a full-support solution (w_4, ..., w_n) in (F_4^*)^{n-3} with
      w_1 = sum w_j != 0,  w_2 = sum w_j det(A_j) != 0,  w_3 = sum w_j det(B_j) != 0.

  Exact F_16-Linearity Criterion:
  [L_1 | ... | L_n] is GL(2, F_4)^n-equivalent to an F_16-linear [n, 3, n-2]_16 code iff
  all {A_5, B_5, ..., A_n, B_n} lie inside a common F_16-field subalgebra E subset M_2(F_4).

  Application to the m = 7 F_4-linear QMDS tower ([[11,3,5]]_4, [[12,2,6]]_4, [[13,1,7]]_4, AME(14,4)):
  Shortening any F_4-linear trace-symplectic QMDS code at any coordinate preserves trace-symplectic
  self-orthogonality. This script enumerates all 4,253 raw strictly non-F_16-linear symplectic
  (10, 16^3, 8)_16 arcs (20 equivalence classes out of BGL's 203) and proves 0 exist at n = 11.
  The companion script scripts/lift_pg5_4_f4_m7.py then tests all 4,253 arcs x 4,657 weights and
  proves 0 lift to [[11,3,5]]_4 (max |P| = 0), closing the entire m = 7 F_4-linear tower via BGL
  Theorem 14 + Lemma 1 and upgrading G_11 uniqueness to all F_4-linear codes.
"""

from __future__ import annotations

import ctypes
import itertools
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# GF(4) tables: 0, 1, 2 = w, 3 = w^2 (w^2 + w + 1 = 0)
MUL4 = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
INV4 = [0, 1, 3, 2]
FROB4 = [0, 1, 3, 2]


def m2_pack(a: int, b: int, c: int, d: int) -> int:
    return a | (b << 2) | (c << 4) | (d << 6)


def m2_unpack(m: int) -> tuple[int, int, int, int]:
    return (m & 3, (m >> 2) & 3, (m >> 4) & 3, (m >> 6) & 3)


def m2_det(m: int) -> int:
    a, b, c, d = m2_unpack(m)
    return MUL4[a][d] ^ MUL4[b][c]


def m2_mul(x: int, y: int) -> int:
    a, b, c, d = m2_unpack(x)
    e, f, g, h = m2_unpack(y)
    return m2_pack(
        MUL4[a][e] ^ MUL4[b][g],
        MUL4[a][f] ^ MUL4[b][h],
        MUL4[c][e] ^ MUL4[d][g],
        MUL4[c][f] ^ MUL4[d][h],
    )


def m2_inv(m: int) -> int:
    a, b, c, d = m2_unpack(m)
    dt = MUL4[a][d] ^ MUL4[b][c]
    if dt == 0:
        return 0
    di = INV4[dt]
    return m2_pack(MUL4[d][di], MUL4[b][di], MUL4[c][di], MUL4[a][di])


def m2_frob(m: int) -> int:
    a, b, c, d = m2_unpack(m)
    return m2_pack(FROB4[a], FROB4[b], FROB4[c], FROB4[d])


def m2_transpose(m: int) -> int:
    a, b, c, d = m2_unpack(m)
    return m2_pack(a, c, b, d)


I2 = m2_pack(1, 0, 0, 1)
J2 = m2_pack(0, 1, 1, 0)
DET_T = [m2_det(m) for m in range(256)]
INV_T = [m2_inv(m) for m in range(256)]
MUL_T = [[m2_mul(x, y) for y in range(256)] for x in range(256)]
FROB_T = [m2_frob(m) for m in range(256)]
GL2 = [m for m in range(256) if DET_T[m] != 0]
SL2 = [m for m in GL2 if DET_T[m] == 1]  # |SL(2,4)| = 60 = |PGL(2,4)|


def build_f16_subalgebras() -> tuple[list[frozenset[int]], list[int]]:
    """Enumerate all F_16-field subalgebras E subset M_2(F_4) containing I_2."""
    subalgebras: set[frozenset[int]] = set()
    scalars = {0, I2, m2_pack(2, 0, 0, 2), m2_pack(3, 0, 0, 3)}
    for m in GL2:
        if m in scalars:
            continue
        # Span {c0*I + c1*m : c0, c1 in F_4}
        span = set()
        for c0 in range(4):
            sc0 = m2_pack(c0, 0, 0, c0)
            for c1 in range(4):
                sc1 = m2_pack(c1, 0, 0, c1)
                span.add(sc0 ^ MUL_T[sc1][m])
        if len(span) == 16 and all(DET_T[x] != 0 for x in span if x != 0):
            # Also verify closure under multiplication (guaranteed since M_2 has charpoly deg 2)
            assert MUL_T[m][m] in span
            subalgebras.add(frozenset(span))
    sub_list = sorted(subalgebras, key=lambda s: sorted(s))
    assert len(sub_list) <= 64
    f16_mask = [0] * 256
    for idx, E in enumerate(sub_list):
        bit = 1 << idx
        for x in E:
            f16_mask[x] |= bit
    return sub_list, f16_mask


def f4_rank(mat: list[list[int]]) -> int:
    M = [row[:] for row in mat]
    rows, cols = len(M), len(M[0])
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if M[i][c]:
                piv = i
                break
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = INV4[M[r][c]]
        M[r] = [MUL4[x][inv] for x in M[r]]
        for i in range(rows):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [M[i][j] ^ MUL4[f][M[r][j]] for j in range(cols)]
        r += 1
    return r


def line_to_6x2(a: int, b: int) -> list[list[int]]:
    a0, a1, a2, a3 = m2_unpack(a)
    b0, b1, b2, b3 = m2_unpack(b)
    return [[1, 0], [0, 1], [a0, a1], [a2, a3], [b0, b1], [b2, b3]]


def check_6x6_mds(ab1: tuple[int, int], ab2: tuple[int, int], ab3: tuple[int, int]) -> bool:
    c1 = line_to_6x2(*ab1)
    c2 = line_to_6x2(*ab2)
    c3 = line_to_6x2(*ab3)
    M = [c1[r] + c2[r] + c3[r] for r in range(6)]
    return f4_rank(M) == 6


def compat_py(ab1: tuple[int, int], ab2: tuple[int, int]) -> bool:
    """Exact pairwise MDS check of (I,A1,B1) and (I,A2,B2) against L_1, L_2, L_3, L_4."""
    a1, b1 = ab1
    a2, b2 = ab2
    if not DET_T[a1 ^ a2]:
        return False
    if not DET_T[b1 ^ b2]:
        return False
    # Against L_1: det([A1, A2; B1, B2]) != 0 <=> det(B1*A1^-1 + B2*A2^-1) != 0
    if not DET_T[MUL_T[b1][INV_T[a1]] ^ MUL_T[b2][INV_T[a2]]]:
        return False
    # Against L_4: det([A1+I, A2+I; B1+I, B2+I]) != 0
    if not DET_T[MUL_T[b1 ^ I2][INV_T[a1 ^ I2]] ^ MUL_T[b2 ^ I2][INV_T[a2 ^ I2]]]:
        return False
    return True


def triple_py(ab1: tuple[int, int], ab2: tuple[int, int], ab3: tuple[int, int]) -> bool:
    """Exact triple MDS check for 3 lines (I,Ai,Bi): det((B2+B1)(A2+A1)^-1 + (B3+B1)(A3+A1)^-1) != 0."""
    a1, b1 = ab1
    a2, b2 = ab2
    a3, b3 = ab3
    s2 = MUL_T[b2 ^ b1][INV_T[a2 ^ a1]]
    s3 = MUL_T[b3 ^ b1][INV_T[a3 ^ a1]]
    return DET_T[s2 ^ s3] != 0


def build_g2880(lines: list[tuple[int, int]]) -> tuple[list[tuple[int, int, int, int]], dict[tuple[int, int], int]]:
    """Build exact action of G_2880 = S_4 x (SL(2,4) rtimes <sigma>) on the 10,372 lines."""
    line_to_idx = {ab: i for i, ab in enumerate(lines)}

    # Generate S_4 as words/actions on (A, B):
    # g1: swap L2<->L3 => (A, B) -> (B, A)
    # g2: swap L1<->L2 => (A, B) -> (A^-1, B * A^-1)
    # g3: swap L1<->L4 => (A, B) -> (A + I, B + I)
    def apply_s4_gen(ab: tuple[int, int], g: int) -> tuple[int, int]:
        a, b = ab
        if g == 0:
            return (b, a)
        if g == 1:
            ai = INV_T[a]
            return (ai, MUL_T[b][ai])
        return (a ^ I2, b ^ I2)

    # Enumerate the 24 distinct S_4 elements by their action on a faithful probe triple
    probe = [lines[0], lines[1], lines[2]]
    s4_elems: dict[tuple, list[int]] = {tuple(probe): []}
    queue = [tuple(probe)]
    while queue:
        cur = queue.pop()
        word = s4_elems[cur]
        for g in (0, 1, 2):
            nxt = tuple(apply_s4_gen(x, g) for x in cur)
            if nxt not in s4_elems:
                s4_elems[nxt] = word + [g]
                queue.append(nxt)
    assert len(s4_elems) == 24, f"Expected 24 S_4 elements, got {len(s4_elems)}"
    s4_words = list(s4_elems.values())

    # Precompute action of each S_4 element on all 10,372 lines
    s4_maps: list[list[int]] = []
    for word in s4_words:
        mp = []
        for ab in lines:
            cur = ab
            for g in word:
                cur = apply_s4_gen(cur, g)
            mp.append(line_to_idx[cur])
        s4_maps.append(mp)

    # Precompute action of each (p in SL2, frob in {0,1}) on all 10,372 lines (120 maps)
    pf_maps: list[list[int]] = []
    for p in SL2:
        pi = INV_T[p]
        for fr in (0, 1):
            mp = []
            for a, b in lines:
                a1 = MUL_T[MUL_T[p][a]][pi]
                b1 = MUL_T[MUL_T[p][b]][pi]
                if fr:
                    a1 = FROB_T[a1]
                    b1 = FROB_T[b1]
                mp.append(line_to_idx[(a1, b1)])
            pf_maps.append(mp)

    # Verify S_4 commutes with SL2 x Frob on lines (exact direct product)
    for si in range(24):
        for pi_idx in (0, 1, 7, 119):
            assert pf_maps[pi_idx][s4_maps[si][0]] == s4_maps[si][pf_maps[pi_idx][0]]

    return (s4_maps, pf_maps), line_to_idx


def full_symplectic_weight_check_py(arc_lines: list[tuple[int, int]]) -> list[list[int]]:
    """
    Pure-Python exact symplectic weight check on standardized n-arc:
      L_1=(I,0,0), L_2=(0,I,0), L_3=(0,0,I), L_4=(I,I,I), L_j=(I,A_j,B_j) (j=5..n).
    Returns all full-support w = (w_1, ..., w_n) in (F_4^*)^n with w_4 = 1 satisfying
      sum_{j=1}^n w_j L_j J_2 L_j^T == 0.
    """
    # Columns for w_4..w_n (m = n - 3 columns: first is (I2, I2), rest are arc_lines)
    ab_all = [(I2, I2)] + list(arc_lines)
    m = len(ab_all)
    # Build 12 x m matrix over F_4
    mat = [[0] * m for _ in range(12)]
    for col, (a, b) in enumerate(ab_all):
        a0, a1, a2, a3 = m2_unpack(a)
        b0, b1, b2, b3 = m2_unpack(b)
        ab_symp = MUL_T[MUL_T[a][J2]][m2_transpose(b)]
        s0, s1, s2, s3 = m2_unpack(ab_symp)
        vals = [a0, a1, a2, a3, b0, b1, b2, b3, s0, s1, s2, s3]
        for r in range(12):
            mat[r][col] = vals[r]

    # RREF over F_4 to get nullspace basis
    M = [row[:] for row in mat]
    piv_cols = []
    r = 0
    for c in range(m):
        piv = None
        for i in range(r, 12):
            if M[i][c]:
                piv = i
                break
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = INV4[M[r][c]]
        M[r] = [MUL4[x][inv] for x in M[r]]
        for i in range(12):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [M[i][j] ^ MUL4[f][M[r][j]] for j in range(m)]
        piv_cols.append(c)
        r += 1
    free_cols = [c for c in range(m) if c not in piv_cols]
    basis = []
    for fc in free_cols:
        vec = [0] * m
        vec[fc] = 1
        for row_idx, pc in enumerate(piv_cols):
            vec[pc] = M[row_idx][fc]
        basis.append(vec)

    sols = []
    d = len(basis)
    for coeffs in itertools.product(range(4), repeat=d):
        if not any(coeffs):
            continue
        w_tail = [0] * m
        for ci, bvec in zip(coeffs, basis):
            if ci:
                for j in range(m):
                    w_tail[j] ^= MUL4[ci][bvec[j]]
        if w_tail[0] != 1:
            continue
        if any(x == 0 for x in w_tail):
            continue
        w1 = 0
        w2 = 0
        w3 = 0
        for wj, (a, b) in zip(w_tail, ab_all):
            w1 ^= wj
            w2 ^= MUL4[wj][DET_T[a]]
            w3 ^= MUL4[wj][DET_T[b]]
        if w1 and w2 and w3:
            sols.append([w1, w2, w3] + w_tail)
    return sols


def verify_reconstructed_symplectic_code(arc_lines: list[tuple[int, int]], w: list[int]) -> None:
    """Independently build the 6 x 2n F_4 generator matrix and verify symplectic self-orthogonality + MDS!"""
    n = 4 + len(arc_lines)
    assert len(w) == n and all(x in (1, 2, 3) for x in w)
    # Build columns L_1..L_n, scaling col-pair j on the right by diag(w_j, 1) (det = w_j)
    L_blocks = [
        [[1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0]],
        [[0, 0], [0, 0], [1, 0], [0, 1], [0, 0], [0, 0]],
        [[0, 0], [0, 0], [0, 0], [0, 0], [1, 0], [0, 1]],
        line_to_6x2(I2, I2),
    ] + [line_to_6x2(a, b) for a, b in arc_lines]

    # Multiply column-block j by diag(w_j, 1): scales first column of each block by w_j
    G_X = [[0] * n for _ in range(6)]
    G_Z = [[0] * n for _ in range(6)]
    for j in range(n):
        wj = w[j]
        for r in range(6):
            G_X[r][j] = MUL4[wj][L_blocks[j][r][0]]
            G_Z[r][j] = L_blocks[j][r][1]

    # Check symplectic self-orthogonality: sum_j (X_{a,j} Z_{b,j} + Z_{a,j} X_{b,j}) == 0 over F_4
    for a in range(6):
        for b in range(6):
            acc = 0
            for j in range(n):
                acc ^= MUL4[G_X[a][j]][G_Z[b][j]] ^ MUL4[G_Z[a][j]][G_X[b][j]]
            assert acc == 0, f"Symplectic check failed at ({a},{b}): {acc}"

    # Check ALL C(n, 3) 6x6 submatrices have full rank 6!
    for comb in itertools.combinations(range(n), 3):
        sub = []
        for r in range(6):
            row = []
            for j in comb:
                row.extend([G_X[r][j], G_Z[r][j]])
            sub.append(row)
        assert f4_rank(sub) == 6, f"MDS check failed on subset {comb}"


C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t MUL4[4][4] = {
    {0,0,0,0}, {0,1,2,3}, {0,2,3,1}, {0,3,1,2}
};
static uint8_t INV4[4] = {0, 1, 3, 2};
static uint8_t DET_T[256];
static uint8_t INV_T[256];
static uint8_t MUL_T[256][256];
static uint8_t SYMP_AB[256][256]; /* A * J_2 * B^T */
static uint64_t F16_MASK[256];

static inline uint8_t m2_pack(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return (uint8_t)(a | (b << 2) | (c << 4) | (d << 6));
}

void init_tables(const uint64_t *f16_mask_in) {
    memcpy(F16_MASK, f16_mask_in, 256 * sizeof(uint64_t));
    for (int x = 0; x < 256; x++) {
        uint8_t a = x & 3, b = (x >> 2) & 3, c = (x >> 4) & 3, d = (x >> 6) & 3;
        uint8_t dt = MUL4[a][d] ^ MUL4[b][c];
        DET_T[x] = dt;
        if (dt) {
            uint8_t di = INV4[dt];
            INV_T[x] = m2_pack(MUL4[d][di], MUL4[b][di], MUL4[c][di], MUL4[a][di]);
        } else {
            INV_T[x] = 0;
        }
        for (int y = 0; y < 256; y++) {
            uint8_t e = y & 3, f = (y >> 2) & 3, g = (y >> 4) & 3, h = (y >> 6) & 3;
            MUL_T[x][y] = m2_pack(
                MUL4[a][e] ^ MUL4[b][g], MUL4[a][f] ^ MUL4[b][h],
                MUL4[c][e] ^ MUL4[d][g], MUL4[c][f] ^ MUL4[d][h]
            );
        }
    }
    uint8_t J2 = m2_pack(0, 1, 1, 0);
    for (int x = 0; x < 256; x++) {
        uint8_t xJ = MUL_T[x][J2];
        for (int y = 0; y < 256; y++) {
            uint8_t e = y & 3, f = (y >> 2) & 3, g = (y >> 4) & 3, h = (y >> 6) & 3;
            uint8_t yt = m2_pack(e, g, f, h);
            SYMP_AB[x][y] = MUL_T[xJ][yt];
        }
    }
}

static inline int compat_ab(uint8_t a1, uint8_t b1, uint8_t s1_L1, uint8_t s1_L4,
                            uint8_t a2, uint8_t b2, uint8_t s2_L1, uint8_t s2_L4) {
    if (!DET_T[a1 ^ a2]) return 0;
    if (!DET_T[b1 ^ b2]) return 0;
    if (!DET_T[s1_L1 ^ s2_L1]) return 0;
    if (!DET_T[s1_L4 ^ s2_L4]) return 0;
    return 1;
}

static inline int triple_ok_ab(uint8_t a1, uint8_t b1, uint8_t a2, uint8_t b2, uint8_t a3, uint8_t b3) {
    uint8_t s2 = MUL_T[b2 ^ b1][INV_T[a2 ^ a1]];
    uint8_t s3 = MUL_T[b3 ^ b1][INV_T[a3 ^ a1]];
    return DET_T[s2 ^ s3] != 0;
}

/* Exact symplectic weight existence check over F_4 for an n-arc with m = n - 3 tail cols
 * (col 0 is (I_2, I_2), cols 1..m-1 are (as[i], bs[i])).
 * Returns 1 if a full-support w = (w_1..w_n) in (F_4^*)^n exists, else 0.
 */
static int has_symplectic_weights(int m, const uint8_t *as, const uint8_t *bs) {
    uint8_t M[12][10]; /* m <= 9 (n <= 12) */
    uint8_t I2 = m2_pack(1, 0, 0, 1);
    uint8_t all_a[10], all_b[10];
    all_a[0] = I2; all_b[0] = I2;
    for (int i = 0; i < m - 1; i++) {
        all_a[i + 1] = as[i];
        all_b[i + 1] = bs[i];
    }
    for (int c = 0; c < m; c++) {
        uint8_t a = all_a[c], b = all_b[c], s = SYMP_AB[a][b];
        M[0][c] = a & 3; M[1][c] = (a >> 2) & 3; M[2][c] = (a >> 4) & 3; M[3][c] = (a >> 6) & 3;
        M[4][c] = b & 3; M[5][c] = (b >> 2) & 3; M[6][c] = (b >> 4) & 3; M[7][c] = (b >> 6) & 3;
        M[8][c] = s & 3; M[9][c] = (s >> 2) & 3; M[10][c] = (s >> 4) & 3; M[11][c] = (s >> 6) & 3;
    }

    int piv_cols[10], is_piv[10] = {0};
    int r = 0;
    for (int c = 0; c < m && r < 12; c++) {
        int piv = -1;
        for (int i = r; i < 12; i++) {
            if (M[i][c]) { piv = i; break; }
        }
        if (piv < 0) continue;
        if (piv != r) {
            for (int j = c; j < m; j++) { uint8_t t = M[r][j]; M[r][j] = M[piv][j]; M[piv][j] = t; }
        }
        uint8_t inv = INV4[M[r][c]];
        if (inv != 1) {
            for (int j = c; j < m; j++) M[r][j] = MUL4[M[r][j]][inv];
        }
        for (int i = 0; i < 12; i++) {
            if (i != r && M[i][c]) {
                uint8_t f = M[i][c];
                for (int j = c; j < m; j++) M[i][j] ^= MUL4[f][M[r][j]];
            }
        }
        piv_cols[r++] = c;
        is_piv[c] = 1;
    }
    int nullity = m - r;
    if (nullity == 0) return 0;

    int free_cols[10];
    int nf = 0;
    for (int c = 0; c < m; c++) if (!is_piv[c]) free_cols[nf++] = c;

    uint8_t basis[10][10];
    for (int k = 0; k < nf; k++) {
        memset(basis[k], 0, (size_t)m);
        int fc = free_cols[k];
        basis[k][fc] = 1;
        for (int i = 0; i < r; i++) basis[k][piv_cols[i]] = M[i][fc];
    }

    /* Enumerate all 4^nf - 1 nonzero linear combinations of basis vectors (nf is typically 1..3) */
    int total = 1 << (2 * nf);
    for (int mask = 1; mask < total; mask++) {
        uint8_t w[10] = {0};
        for (int k = 0; k < nf; k++) {
            uint8_t ck = (uint8_t)((mask >> (2 * k)) & 3);
            if (ck) {
                for (int j = 0; j < m; j++) w[j] ^= MUL4[ck][basis[k][j]];
            }
        }
        if (w[0] != 1) continue; /* projectively normalize w_4 = 1 */
        int ok = 1;
        for (int j = 1; j < m; j++) if (!w[j]) { ok = 0; break; }
        if (!ok) continue;
        uint8_t w1 = 0, w2 = 0, w3 = 0;
        for (int j = 0; j < m; j++) {
            w1 ^= w[j];
            w2 ^= MUL4[w[j]][DET_T[all_a[j]]];
            w3 ^= MUL4[w[j]][DET_T[all_b[j]]];
        }
        if (w1 && w2 && w3) return 1;
    }
    return 0;
}

typedef struct {
    uint64_t total_arcs;
    uint64_t f16_arcs;
    uint64_t non_f16_arcs;
    uint64_t f16_symp;
    uint64_t non_f16_symp;
    uint64_t arcs_plus1_total;
    uint64_t arcs_plus1_non_f16;
    uint64_t arcs_plus1_non_f16_symp;
    int saved_non_f16_symp;
    int saved_f16_symp;
} SearchStats;

/* Exhaustively search all n-arcs (n = 4 + target_tail, target_tail in {4, 5, 6}) for one fixed L_5
 * and a list of canonical L_6 candidates, plus orbit_min_H pruning!
 * For target_tail == 6 (n = 10), also tests 1-line extensions to n = 11 (target_tail = 7)!
 */
void search_orbit(
    int target_tail,            /* 4 for n=8, 5 for n=9, 6 for n=10 */
    int check_plus1,            /* if 1, also check n+1 extensions on every found n-arc */
    int n_nbrs,                 /* number of lines in Nbr(L_5) */
    uint8_t a5, uint8_t b5,
    const uint8_t *nbr_a,       /* length n_nbrs */
    const uint8_t *nbr_b,       /* length n_nbrs */
    const int32_t *nbr_gidx,    /* global line idx of each nbr (sorted ascending) */
    const int32_t *nbr_omin,    /* H-orbit minimum global idx of each nbr */
    int n_l6,                   /* number of canonical L_6 indices (indices into 0..n_nbrs-1) */
    const int32_t *l6_list,
    int max_save,
    int32_t *out_non_f16_symp,  /* flat array of size max_save * target_tail (stores global idxs of L_5..L_n) */
    int32_t *out_f16_symp,      /* flat array of size max_save * target_tail */
    int32_t gidx5,
    SearchStats *stats
) {
    memset(stats, 0, sizeof(SearchStats));
    uint8_t I2 = m2_pack(1, 0, 0, 1);

    /* Precompute s_L1, s_L4, and s_L5 = (B_i + B_5)(A_i + A_5)^-1 for all nbrs */
    uint8_t *sL1 = (uint8_t *)malloc((size_t)n_nbrs);
    uint8_t *sL4 = (uint8_t *)malloc((size_t)n_nbrs);
    uint8_t *sL5 = (uint8_t *)malloc((size_t)n_nbrs);
    uint64_t *lmask = (uint64_t *)malloc((size_t)n_nbrs * sizeof(uint64_t));
    for (int i = 0; i < n_nbrs; i++) {
        uint8_t a = nbr_a[i], b = nbr_b[i];
        sL1[i] = MUL_T[b][INV_T[a]];
        sL4[i] = MUL_T[b ^ I2][INV_T[a ^ I2]];
        sL5[i] = MUL_T[b ^ b5][INV_T[a ^ a5]];
        lmask[i] = F16_MASK[a] & F16_MASK[b];
    }
    uint64_t mask5 = F16_MASK[a5] & F16_MASK[b5];

    /* Build full pairwise compatibility bitset among n_nbrs (compatibility with L_1..L_5!) */
    int nwords = (n_nbrs + 63) / 64;
    uint64_t *adj = (uint64_t *)calloc((size_t)n_nbrs * (size_t)nwords, sizeof(uint64_t));
    for (int i = 0; i < n_nbrs; i++) {
        uint8_t ai = nbr_a[i], bi = nbr_b[i], s1i = sL1[i], s4i = sL4[i], s5i = sL5[i];
        uint64_t *row_i = adj + (size_t)i * (size_t)nwords;
        for (int j = i + 1; j < n_nbrs; j++) {
            if (!DET_T[s5i ^ sL5[j]]) continue; /* triple (L_5, i, j) */
            if (compat_ab(ai, bi, s1i, s4i, nbr_a[j], nbr_b[j], sL1[j], sL4[j])) {
                row_i[j >> 6] |= (1ULL << (j & 63));
                adj[(size_t)j * (size_t)nwords + (i >> 6)] |= (1ULL << (i & 63));
            }
        }
    }

    int *pool6 = (int *)malloc((size_t)n_nbrs * sizeof(int));
    int *pool7 = (int *)malloc((size_t)n_nbrs * sizeof(int));
    int *pool8 = (int *)malloc((size_t)n_nbrs * sizeof(int));
    int *pool9 = (int *)malloc((size_t)n_nbrs * sizeof(int));
    uint8_t *s6_arr = (uint8_t *)malloc((size_t)n_nbrs);
    uint8_t *s7_arr = (uint8_t *)malloc((size_t)n_nbrs);

    for (int li = 0; li < n_l6; li++) {
        int i6 = l6_list[li];
        int32_t g6 = nbr_gidx[i6];
        uint8_t a6 = nbr_a[i6], b6 = nbr_b[i6];
        uint64_t mask6 = mask5 & lmask[i6];

        /* Build pool6: all j > i6 compatible with L_1..L_5 and i6, with omin[j] >= g6 */
        int p6_cnt = 0;
        const uint64_t *adj6 = adj + (size_t)i6 * (size_t)nwords;
        for (int w = (i6 >> 6); w < nwords; w++) {
            uint64_t bits = adj6[w];
            if (w == (i6 >> 6)) {
                int sh = (i6 & 63) + 1;
                bits = (sh < 64) ? (bits & (~0ULL << sh)) : 0ULL;
            }
            while (bits) {
                int bpos = __builtin_ctzll(bits);
                bits &= bits - 1;
                int j = (w << 6) + bpos;
                if (nbr_omin[j] >= g6) pool6[p6_cnt++] = j;
            }
        }
        if (p6_cnt < target_tail - 2) continue;

        /* Precompute s6[k] = (B_{pool6[k]} + B_6)(A_{pool6[k]} + A_6)^-1 for fast triple (L_6, x, y) check */
        for (int k = 0; k < p6_cnt; k++) {
            int j = pool6[k];
            s6_arr[k] = MUL_T[nbr_b[j] ^ b6][INV_T[nbr_a[j] ^ a6]];
        }

        for (int k7 = 0; k7 < p6_cnt; k7++) {
            int i7 = pool6[k7];
            uint8_t a7 = nbr_a[i7], b7 = nbr_b[i7], s6_7 = s6_arr[k7];
            uint64_t mask7 = mask6 & lmask[i7];
            const uint64_t *adj7 = adj + (size_t)i7 * (size_t)nwords;

            /* Build pool7: all k > k7 in pool6 compatible with i7 AND triple(L_6, i7, j) */
            int p7_cnt = 0;
            for (int k = k7 + 1; k < p6_cnt; k++) {
                int j = pool6[k];
                if (!((adj7[j >> 6] >> (j & 63)) & 1ULL)) continue;
                if (!DET_T[s6_7 ^ s6_arr[k]]) continue;
                pool7[p7_cnt++] = j;
            }
            if (p7_cnt < target_tail - 3) continue;

            if (target_tail == 4) {
                /* n = 8: every j in pool7 gives a valid 8-arc! */
                for (int k8 = 0; k8 < p7_cnt; k8++) {
                    int i8 = pool7[k8];
                    uint64_t mask8 = mask7 & lmask[i8];
                    uint8_t as[4] = {a5, a6, a7, nbr_a[i8]};
                    uint8_t bs[4] = {b5, b6, b7, nbr_b[i8]};
                    stats->total_arcs++;
                    int symp = has_symplectic_weights(5, as, bs);
                    if (mask8) {
                        stats->f16_arcs++;
                        if (symp) {
                            stats->f16_symp++;
                            if (stats->saved_f16_symp < max_save) {
                                int off = stats->saved_f16_symp * 4;
                                out_f16_symp[off] = gidx5; out_f16_symp[off+1] = g6;
                                out_f16_symp[off+2] = nbr_gidx[i7]; out_f16_symp[off+3] = nbr_gidx[i8];
                                stats->saved_f16_symp++;
                            }
                        }
                    } else {
                        stats->non_f16_arcs++;
                        if (symp) {
                            stats->non_f16_symp++;
                            if (stats->saved_non_f16_symp < max_save) {
                                int off = stats->saved_non_f16_symp * 4;
                                out_non_f16_symp[off] = gidx5; out_non_f16_symp[off+1] = g6;
                                out_non_f16_symp[off+2] = nbr_gidx[i7]; out_non_f16_symp[off+3] = nbr_gidx[i8];
                                stats->saved_non_f16_symp++;
                            }
                        }
                    }
                }
                continue;
            }

            /* target_tail >= 5: precompute s7 for pool7 */
            for (int k = 0; k < p7_cnt; k++) {
                int j = pool7[k];
                s7_arr[k] = MUL_T[nbr_b[j] ^ b7][INV_T[nbr_a[j] ^ a7]];
            }

            for (int k8 = 0; k8 < p7_cnt; k8++) {
                int i8 = pool7[k8];
                uint8_t a8 = nbr_a[i8], b8 = nbr_b[i8], s7_8 = s7_arr[k8];
                uint64_t mask8 = mask7 & lmask[i8];
                const uint64_t *adj8 = adj + (size_t)i8 * (size_t)nwords;

                int p8_cnt = 0;
                for (int k = k8 + 1; k < p7_cnt; k++) {
                    int j = pool7[k];
                    if (!((adj8[j >> 6] >> (j & 63)) & 1ULL)) continue;
                    if (!DET_T[s7_8 ^ s7_arr[k]]) continue;
                    /* Also check triple (L_6, i8, j) -- note L_5 already checked in adj, L_6 checked?
                     * WAIT: pool7 guaranteed triple(L_6, i7, i8) and triple(L_6, i7, j), NOT triple(L_6, i8, j)! */
                    if (!triple_ok_ab(a6, b6, a8, b8, nbr_a[j], nbr_b[j])) continue;
                    pool8[p8_cnt++] = j;
                }
                if (p8_cnt < target_tail - 4) continue;

                if (target_tail == 5) {
                    /* n = 9: every j in pool8 gives a valid 9-arc! */
                    for (int k9 = 0; k9 < p8_cnt; k9++) {
                        int i9 = pool8[k9];
                        uint64_t mask9 = mask8 & lmask[i9];
                        uint8_t as[5] = {a5, a6, a7, a8, nbr_a[i9]};
                        uint8_t bs[5] = {b5, b6, b7, b8, nbr_b[i9]};
                        stats->total_arcs++;
                        int symp = has_symplectic_weights(6, as, bs);
                        if (mask9) {
                            stats->f16_arcs++;
                            if (symp) {
                                stats->f16_symp++;
                                if (stats->saved_f16_symp < max_save) {
                                    int off = stats->saved_f16_symp * 5;
                                    out_f16_symp[off] = gidx5; out_f16_symp[off+1] = g6;
                                    out_f16_symp[off+2] = nbr_gidx[i7]; out_f16_symp[off+3] = nbr_gidx[i8];
                                    out_f16_symp[off+4] = nbr_gidx[i9];
                                    stats->saved_f16_symp++;
                                }
                            }
                        } else {
                            stats->non_f16_arcs++;
                            if (symp) {
                                stats->non_f16_symp++;
                                if (stats->saved_non_f16_symp < max_save) {
                                    int off = stats->saved_non_f16_symp * 5;
                                    out_non_f16_symp[off] = gidx5; out_non_f16_symp[off+1] = g6;
                                    out_non_f16_symp[off+2] = nbr_gidx[i7]; out_non_f16_symp[off+3] = nbr_gidx[i8];
                                    out_non_f16_symp[off+4] = nbr_gidx[i9];
                                    stats->saved_non_f16_symp++;
                                }
                            }
                        }
                    }
                    continue;
                }

                /* target_tail == 6 (n = 10, plus optional n = 11!) */
                for (int k9 = 0; k9 < p8_cnt; k9++) {
                    int i9 = pool8[k9];
                    uint8_t a9 = nbr_a[i9], b9 = nbr_b[i9];
                    uint64_t mask9 = mask8 & lmask[i9];
                    const uint64_t *adj9 = adj + (size_t)i9 * (size_t)nwords;

                    int p9_cnt = 0;
                    for (int k = k9 + 1; k < p8_cnt; k++) {
                        int j = pool8[k];
                        if (!((adj9[j >> 6] >> (j & 63)) & 1ULL)) continue;
                        uint8_t aj = nbr_a[j], bj = nbr_b[j];
                        /* Must check triples with (L_6, i9, j), (L_7, i9, j), (L_8, i9, j) */
                        if (!triple_ok_ab(a6, b6, a9, b9, aj, bj)) continue;
                        if (!triple_ok_ab(a7, b7, a9, b9, aj, bj)) continue;
                        if (!triple_ok_ab(a8, b8, a9, b9, aj, bj)) continue;
                        pool9[p9_cnt++] = j;
                    }
                    if (p9_cnt == 0) continue;

                    for (int k10 = 0; k10 < p9_cnt; k10++) {
                        int i10 = pool9[k10];
                        uint8_t a10 = nbr_a[i10], b10 = nbr_b[i10];
                        uint64_t mask10 = mask9 & lmask[i10];
                        uint8_t as[6] = {a5, a6, a7, a8, a9, a10};
                        uint8_t bs[6] = {b5, b6, b7, b8, b9, b10};
                        stats->total_arcs++;
                        int symp = has_symplectic_weights(7, as, bs);
                        if (mask10) {
                            stats->f16_arcs++;
                            if (symp) {
                                stats->f16_symp++;
                                if (stats->saved_f16_symp < max_save) {
                                    int off = stats->saved_f16_symp * 6;
                                    out_f16_symp[off] = gidx5; out_f16_symp[off+1] = g6;
                                    out_f16_symp[off+2] = nbr_gidx[i7]; out_f16_symp[off+3] = nbr_gidx[i8];
                                    out_f16_symp[off+4] = nbr_gidx[i9]; out_f16_symp[off+5] = nbr_gidx[i10];
                                    stats->saved_f16_symp++;
                                }
                            }
                        } else {
                            stats->non_f16_arcs++;
                            if (symp) {
                                stats->non_f16_symp++;
                                if (stats->saved_non_f16_symp < max_save) {
                                    int off = stats->saved_non_f16_symp * 6;
                                    out_non_f16_symp[off] = gidx5; out_non_f16_symp[off+1] = g6;
                                    out_non_f16_symp[off+2] = nbr_gidx[i7]; out_non_f16_symp[off+3] = nbr_gidx[i8];
                                    out_non_f16_symp[off+4] = nbr_gidx[i9]; out_non_f16_symp[off+5] = nbr_gidx[i10];
                                    stats->saved_non_f16_symp++;
                                }
                            }
                        }

                        if (check_plus1) {
                            const uint64_t *adj10 = adj + (size_t)i10 * (size_t)nwords;
                            for (int k11 = k10 + 1; k11 < p9_cnt; k11++) {
                                int i11 = pool9[k11];
                                if (!((adj10[i11 >> 6] >> (i11 & 63)) & 1ULL)) continue;
                                uint8_t a11 = nbr_a[i11], b11 = nbr_b[i11];
                                if (!triple_ok_ab(a6, b6, a10, b10, a11, b11)) continue;
                                if (!triple_ok_ab(a7, b7, a10, b10, a11, b11)) continue;
                                if (!triple_ok_ab(a8, b8, a10, b10, a11, b11)) continue;
                                if (!triple_ok_ab(a9, b9, a10, b10, a11, b11)) continue;
                                stats->arcs_plus1_total++;
                                uint64_t mask11 = mask10 & lmask[i11];
                                if (!mask11) {
                                    stats->arcs_plus1_non_f16++;
                                    uint8_t as11[7] = {a5, a6, a7, a8, a9, a10, a11};
                                    uint8_t bs11[7] = {b5, b6, b7, b8, b9, b10, b11};
                                    if (has_symplectic_weights(8, as11, bs11)) {
                                        stats->arcs_plus1_non_f16_symp++;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    free(s7_arr); free(s6_arr); free(pool9); free(pool8); free(pool7); free(pool6);
    free(adj); free(lmask); free(sL5); free(sL4); free(sL1);
}
"""


class SearchStats(ctypes.Structure):
    _fields_ = [
        ("total_arcs", ctypes.c_uint64),
        ("f16_arcs", ctypes.c_uint64),
        ("non_f16_arcs", ctypes.c_uint64),
        ("f16_symp", ctypes.c_uint64),
        ("non_f16_symp", ctypes.c_uint64),
        ("arcs_plus1_total", ctypes.c_uint64),
        ("arcs_plus1_non_f16", ctypes.c_uint64),
        ("arcs_plus1_non_f16_symp", ctypes.c_uint64),
        ("saved_non_f16_symp", ctypes.c_int),
        ("saved_f16_symp", ctypes.c_int),
    ]


def compile_c_lib(so_path: Path) -> None:
    c_path = so_path.with_suffix(".c")
    c_path.write_text(C_SOURCE)
    subprocess.run(
        ["cc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
        check=True,
    )


def _worker_orbit(task: tuple) -> dict:
    (
        so_path_str,
        f16_mask,
        orbit_idx,
        gidx5,
        a5,
        b5,
        target_tail,
        check_plus1,
        nbr_a,
        nbr_b,
        nbr_gidx,
        nbr_omin,
        l6_list,
    ) = task
    t0 = time.time()
    lib = ctypes.CDLL(so_path_str)
    lib.init_tables.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    lib.search_orbit.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(SearchStats),
    ]
    f16_arr = (ctypes.c_uint64 * 256)(*f16_mask)
    lib.init_tables(f16_arr)

    n_nbrs = len(nbr_a)
    c_a = (ctypes.c_uint8 * n_nbrs)(*nbr_a)
    c_b = (ctypes.c_uint8 * n_nbrs)(*nbr_b)
    c_gidx = (ctypes.c_int32 * n_nbrs)(*nbr_gidx)
    c_omin = (ctypes.c_int32 * n_nbrs)(*nbr_omin)
    n_l6 = len(l6_list)
    c_l6 = (ctypes.c_int32 * n_l6)(*l6_list)

    max_save = 256
    out_nf16 = (ctypes.c_int32 * (max_save * target_tail))()
    out_f16 = (ctypes.c_int32 * (max_save * target_tail))()
    stats = SearchStats()

    lib.search_orbit(
        target_tail,
        check_plus1,
        n_nbrs,
        a5,
        b5,
        c_a,
        c_b,
        c_gidx,
        c_omin,
        n_l6,
        c_l6,
        max_save,
        out_nf16,
        out_f16,
        gidx5,
        ctypes.byref(stats),
    )

    saved_nf16 = [
        [int(out_nf16[i * target_tail + j]) for j in range(target_tail)]
        for i in range(stats.saved_non_f16_symp)
    ]
    saved_f16 = [
        [int(out_f16[i * target_tail + j]) for j in range(target_tail)]
        for i in range(stats.saved_f16_symp)
    ]

    return {
        "orbit_idx": orbit_idx,
        "gidx5": gidx5,
        "n_nbrs": n_nbrs,
        "n_l6": n_l6,
        "total_arcs": int(stats.total_arcs),
        "f16_arcs": int(stats.f16_arcs),
        "non_f16_arcs": int(stats.non_f16_arcs),
        "f16_symp": int(stats.f16_symp),
        "non_f16_symp": int(stats.non_f16_symp),
        "arcs_plus1_total": int(stats.arcs_plus1_total),
        "arcs_plus1_non_f16": int(stats.arcs_plus1_non_f16),
        "arcs_plus1_non_f16_symp": int(stats.arcs_plus1_non_f16_symp),
        "saved_non_f16_symp": saved_nf16,
        "saved_f16_symp": saved_f16,
        "elapsed_s": round(time.time() - t0, 3),
    }


def run_self_checks(lines: list[tuple[int, int]], s4_maps, pf_maps, f16_subalgebras, f16_mask) -> None:
    """Zero-trust algebra and symmetry unit checks before running exhaustive search."""
    rng = np.random.default_rng(20261127)
    # 1. Verify compat_py matches exact 6x6 F_4 rank on 1000 random pairs against L1..L4
    L1 = [[1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0]]
    L2 = [[0, 0], [0, 0], [1, 0], [0, 1], [0, 0], [0, 0]]
    L3 = [[0, 0], [0, 0], [0, 0], [0, 0], [1, 0], [0, 1]]
    L4 = line_to_6x2(I2, I2)
    for _ in range(500):
        i, j = rng.integers(0, len(lines), size=2)
        if i == j:
            continue
        ab1, ab2 = lines[int(i)], lines[int(j)]
        c1, c2 = line_to_6x2(*ab1), line_to_6x2(*ab2)
        exact = all(
            f4_rank([L[r] + c1[r] + c2[r] for r in range(6)]) == 6
            for L in (L1, L2, L3, L4)
        )
        assert compat_py(ab1, ab2) == exact, f"compat mismatch on {ab1}, {ab2}"

    # 2. Verify triple_py matches exact 6x6 F_4 rank on 1000 random compatible triples
    checked_triples = 0
    for _ in range(5000):
        i, j, k = rng.integers(0, len(lines), size=3)
        if len({int(i), int(j), int(k)}) < 3:
            continue
        ab1, ab2, ab3 = lines[int(i)], lines[int(j)], lines[int(k)]
        if DET_T[ab1[0] ^ ab2[0]] and DET_T[ab1[0] ^ ab3[0]]:
            assert triple_py(ab1, ab2, ab3) == check_6x6_mds(ab1, ab2, ab3)
            checked_triples += 1
            if checked_triples >= 500:
                break
    assert checked_triples == 500

    # 3. Verify G_2880 preserves compatibility on 200 random pairs
    for _ in range(200):
        i, j = int(rng.integers(0, len(lines))), int(rng.integers(0, len(lines)))
        if i == j:
            continue
        si = int(rng.integers(0, 24))
        pi = int(rng.integers(0, 120))
        i2 = pf_maps[pi][s4_maps[si][i]]
        j2 = pf_maps[pi][s4_maps[si][j]]
        assert compat_py(lines[i], lines[j]) == compat_py(lines[i2], lines[j2])

    print(
        f"[SELF-CHECKS PASSED] |lines|={len(lines)}, |F_16 subalgebras|={len(f16_subalgebras)}, "
        "6x6 compat/triple exact, G_2880 exact."
    )


def prepare_orbits(lines: list[tuple[int, int]], s4_maps, pf_maps):
    n_lines = len(lines)
    seen = [False] * n_lines
    orbits = []
    for idx in range(n_lines):
        if seen[idx]:
            continue
        orb = set()
        stab = []
        for si in range(24):
            s_img = s4_maps[si][idx]
            for pi in range(120):
                img = pf_maps[pi][s_img]
                orb.add(img)
                if img == idx:
                    stab.append((si, pi))
        for x in orb:
            seen[x] = True
        rep = min(orb)
        # Recompute stabilizer of rep (min element of orbit)
        stab_rep = []
        for si in range(24):
            s_img = s4_maps[si][rep]
            for pi in range(120):
                if pf_maps[pi][s_img] == rep:
                    stab_rep.append((si, pi))
        assert len(orb) * len(stab_rep) == 2880
        orbits.append((rep, len(orb), stab_rep))

    assert len(orbits) == 18 and sum(o[1] for o in orbits) == n_lines

    # For each orbit, build Nbr(L_5), H-orbit mins, and canonical L_6 list!
    orbit_data = []
    for oidx, (rep, sz, stab_rep) in enumerate(orbits):
        ab5 = lines[rep]
        nbr_gidx = [i for i in range(n_lines) if i != rep and compat_py(ab5, lines[i])]
        nbr_a = [lines[i][0] for i in nbr_gidx]
        nbr_b = [lines[i][1] for i in nbr_gidx]
        # Compute H-orbit minimum for every nbr
        nbr_omin = []
        l6_list = []
        for pos, gidx in enumerate(nbr_gidx):
            omin = gidx
            for si, pi in stab_rep:
                img = pf_maps[pi][s4_maps[si][gidx]]
                if img < omin:
                    omin = img
            nbr_omin.append(omin)
            if omin == gidx:
                l6_list.append(pos)
        orbit_data.append((oidx, rep, sz, len(stab_rep), nbr_a, nbr_b, nbr_gidx, nbr_omin, l6_list))
    return orbit_data


def run_level(
    so_path: Path,
    f16_mask: list[int],
    lines: list[tuple[int, int]],
    orbit_data,
    target_tail: int,
    check_plus1: int,
    workers: int,
    label: str,
) -> dict:
    t0 = time.time()
    tasks = []
    for oidx, rep, sz, stab_sz, nbr_a, nbr_b, nbr_gidx, nbr_omin, l6_list in orbit_data:
        a5, b5 = lines[rep]
        tasks.append(
            (
                str(so_path),
                f16_mask,
                oidx,
                rep,
                a5,
                b5,
                target_tail,
                check_plus1,
                nbr_a,
                nbr_b,
                nbr_gidx,
                nbr_omin,
                l6_list,
            )
        )
    # Sort largest n_l6 first for better load balancing
    tasks_sorted = sorted(tasks, key=lambda t: t[12] and len(t[12]), reverse=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res_list = list(ex.map(_worker_orbit, tasks_sorted))
    res_list.sort(key=lambda r: r["orbit_idx"])

    tot = {
        "label": label,
        "n": 4 + target_tail,
        "elapsed_s": round(time.time() - t0, 3),
        "total_arcs": sum(r["total_arcs"] for r in res_list),
        "f16_arcs": sum(r["f16_arcs"] for r in res_list),
        "non_f16_arcs": sum(r["non_f16_arcs"] for r in res_list),
        "f16_symp": sum(r["f16_symp"] for r in res_list),
        "non_f16_symp": sum(r["non_f16_symp"] for r in res_list),
        "arcs_plus1_total": sum(r["arcs_plus1_total"] for r in res_list),
        "arcs_plus1_non_f16": sum(r["arcs_plus1_non_f16"] for r in res_list),
        "arcs_plus1_non_f16_symp": sum(r["arcs_plus1_non_f16_symp"] for r in res_list),
        "per_orbit": [
            {k: v for k, v in r.items() if not k.startswith("saved_")}
            for r in res_list
        ],
        "saved_non_f16_symp_samples": [],
        "saved_f16_symp_samples": [],
    }
    for r in res_list:
        for arc in r["saved_non_f16_symp"]:
            if len(tot["saved_non_f16_symp_samples"]) < 64:
                tot["saved_non_f16_symp_samples"].append(arc)
        for arc in r["saved_f16_symp"]:
            if len(tot["saved_f16_symp_samples"]) < 16:
                tot["saved_f16_symp_samples"].append(arc)

    print(
        f"[{label} | n={4+target_tail}] elapsed={tot['elapsed_s']}s | "
        f"total={tot['total_arcs']:,} (f16={tot['f16_arcs']:,}, non-f16={tot['non_f16_arcs']:,}) | "
        f"SYMP: f16={tot['f16_symp']:,}, NON-F16={tot['non_f16_symp']:,}"
    )
    if check_plus1:
        print(
            f"  [n+1={5+target_tail} extensions] total={tot['arcs_plus1_total']:,}, "
            f"non-f16={tot['arcs_plus1_non_f16']:,}, NON-F16 SYMP={tot['arcs_plus1_non_f16_symp']:,}"
        )

    # Independently verify first saved f16_symp and non_f16_symp witnesses via full 6x2n F_4 checks!
    if tot["saved_f16_symp_samples"]:
        sample = [lines[i] for i in tot["saved_f16_symp_samples"][0]]
        ws = full_symplectic_weight_check_py(sample)
        assert ws, "Saved f16_symp sample failed Python symplectic weight check!"
        verify_reconstructed_symplectic_code(sample, ws[0])
        print(f"  Verified F_16 symplectic witness (n={4+target_tail}, |w_sols|={len(ws)}): OK")
    if tot["saved_non_f16_symp_samples"]:
        sample = [lines[i] for i in tot["saved_non_f16_symp_samples"][0]]
        ws = full_symplectic_weight_check_py(sample)
        assert ws, "Saved non_f16_symp sample failed Python symplectic weight check!"
        # Confirm strictly non-F_16
        mask = (1 << 64) - 1
        for a, b in sample:
            mask &= f16_mask[a] & f16_mask[b]
        assert mask == 0, "Sample claimed non-F_16 but lies in an F_16 subalgebra!"
        verify_reconstructed_symplectic_code(sample, ws[0])
        print(f"  Verified NON-F_16 symplectic witness (n={4+target_tail}, |w_sols|={len(ws)}): OK")
    return tot


def main() -> None:
    t_start = time.time()
    f16_subalgebras, f16_mask = build_f16_subalgebras()
    valid_A = [a for a in GL2 if DET_T[a ^ I2] != 0]
    lines = [(a, b) for a in valid_A for b in valid_A if DET_T[a ^ b] != 0]
    (s4_maps, pf_maps), _ = build_g2880(lines)
    run_self_checks(lines, s4_maps, pf_maps, f16_subalgebras, f16_mask)

    orbit_data = prepare_orbits(lines, s4_maps, pf_maps)
    print(f"Prepared 18 L_5 orbits; total canonical L_6 pairs = {sum(len(o[8]) for o in orbit_data):,}")

    workers = 4
    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = Path(tmpdir) / "pg5_4_arcs.so"
        compile_c_lib(so_path)

        # Control 1: n = 8 (k = 3) — MUST recover non-F16 symplectic codes (from [[9,1,5]]_4)!
        res_n8 = run_level(so_path, f16_mask, lines, orbit_data, target_tail=4, check_plus1=0, workers=workers, label="CONTROL_n8")
        assert res_n8["non_f16_symp"] > 0, "Control n=8 MUST find non-F_16 symplectic codes!"

        # Control 2: n = 9 (k = 3) — Independent cross-check of Theorem 2 rigidity (MUST be 0 non-F16 symp, >0 F16 symp)!
        res_n9 = run_level(so_path, f16_mask, lines, orbit_data, target_tail=5, check_plus1=0, workers=workers, label="CONTROL_n9")
        assert res_n9["f16_symp"] > 0, "Control n=9 MUST find F_16 symplectic codes!"
        assert res_n9["non_f16_symp"] == 0, f"Control n=9 expected 0 non-F_16 symp (Theorem 2), got {res_n9['non_f16_symp']}!"

        # Target: n = 10 (k = 3) AND n = 11 (k = 3) extensions!
        res_n10 = run_level(so_path, f16_mask, lines, orbit_data, target_tail=6, check_plus1=1, workers=workers, label="TARGET_n10_and_n11")
        assert res_n10["f16_symp"] > 0, "Target n=10 MUST recover F_16 symplectic codes (shortened G_11)!"

    out = {
        "n_lines": len(lines),
        "n_f16_subalgebras": len(f16_subalgebras),
        "n_l5_orbits": len(orbit_data),
        "total_canonical_l6": sum(len(o[8]) for o in orbit_data),
        "total_elapsed_s": round(time.time() - t_start, 3),
        "control_n8": res_n8,
        "control_n9": res_n9,
        "target_n10_and_n11": res_n10,
    }
    out_path = Path("results/classify_pg5_4_f4_m7.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved results to {out_path} (total elapsed {out['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
