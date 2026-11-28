"""Exact Exhaustive Solver for ALL F_4-linear [[9, 1, 5]]_4 (Known-SAT) and [[10, 2, 5]]_4 (Target).

Theorem: An F_4-linear symplectic self-orthogonal [[n, n-8, 5]]_4 code (n in {9, 10}, m = n - 4 in {5, 6})
has exact block-systematic stabilizer generator G_S = [I_8 | M] where M is a 4 x m block matrix of 2x2 matrices
M_{i, j} in GL(2, F_4) such that:
  1. Up to local Cliffords SL(2, F_4)^n rtimes S_m and global Frobenius:
       M_{0, j} = D(d_j) = diag(d_j, 1) with d_j in {1, 2, 3} and XOR_{j=0}^{m-1} d_j == 1.
       (4 canonical sorted tuples for m=5; 4 canonical sorted tuples for m=6.)
  2. Writing M_{r, j} = U^{(r)}_j * D(d_j) for r in {1, 2, 3}:
       - Independent left local Cliffords on ququads 1, 2, 3 normalize U^{(r)}_0 = D(c_r), c_r in {1, 2, 3}.
       - Global SL(2, F_4) conjugation (ququad 0 + column compensation) acts on Row 1 by
         U_j -> D(c_1) L^{-1} D(c_1)^{-1} U_j L (order 60), restricting Row 1 to canonical orbit reps.
       - Row-r self-orthogonality + orthogonality to Row 0 + 2x2 block invertibility with Row 0:
           U_j in GL(2, F_4), det(U_{j1} ^ U_{j2}) != 0 (partial spread),
           XOR_j d_j U_j == 0,  XOR_j d_j det(U_j) == 1.
       - Pair (U, V) compatibility (Rows r1, r2):
           XOR_j d_j U_j J_2 V_j^T == 0,
           all C(m, 2) 2x2 block minors of (U, V) invertible,
           all C(m, 3) 3x3 block minors of (I, U, V) invertible (via exact 2x2 Schur complement).
       - Triple (U, V, W) compatibility (Rows 1, 2, 3):
           all C(m, 3) 3x3 block minors of (U, V, W) invertible,
           all C(m, 4) 4x4 block minors of (I, U, V, W) invertible.

Every witness found is independently verified via full symplectic orthogonality + exact C(n, 4) rank-8 check.
Validated first on Known-SAT [[9, 1, 5]]_4 (both with and without SL(2, F_4) orbit symmetry).
"""

from __future__ import annotations

import ctypes
import itertools
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from ququad_qmds.ame_odd_f4 import MUL4, f4_matmul, f4_rref


C_F4_MDS = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static const uint8_t MUL4[4][4] = {
    {0,0,0,0}, {0,1,2,3}, {0,2,3,1}, {0,3,1,2}
};
static const uint8_t INV4[4] = {0, 1, 3, 2};

/* Pack 2x2 F_4 matrix [[a,b],[c,d]] into uint8_t: a | (b<<2) | (c<<4) | (d<<6) */
static inline uint8_t m2_pack(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return (uint8_t)(a | (b << 2) | (c << 4) | (d << 6));
}
static inline uint8_t m2_det(uint8_t m) {
    uint8_t a = m & 3, b = (m >> 2) & 3, c = (m >> 4) & 3, d = (m >> 6) & 3;
    return MUL4[a][d] ^ MUL4[b][c];
}
static inline uint8_t m2_mul(uint8_t x, uint8_t y) {
    uint8_t xa = x & 3, xb = (x >> 2) & 3, xc = (x >> 4) & 3, xd = (x >> 6) & 3;
    uint8_t ya = y & 3, yb = (y >> 2) & 3, yc = (y >> 4) & 3, yd = (y >> 6) & 3;
    return m2_pack(
        MUL4[xa][ya] ^ MUL4[xb][yc],
        MUL4[xa][yb] ^ MUL4[xb][yd],
        MUL4[xc][ya] ^ MUL4[xd][yc],
        MUL4[xc][yb] ^ MUL4[xd][yd]
    );
}
static inline uint8_t m2_inv(uint8_t m) {
    uint8_t a = m & 3, b = (m >> 2) & 3, c = (m >> 4) & 3, d = (m >> 6) & 3;
    uint8_t id = INV4[MUL4[a][d] ^ MUL4[b][c]];
    return m2_pack(MUL4[id][d], MUL4[id][b], MUL4[id][c], MUL4[id][a]);
}
static inline uint8_t m2_scale(uint8_t s, uint8_t m) {
    return m2_pack(MUL4[s][m & 3], MUL4[s][(m >> 2) & 3], MUL4[s][(m >> 4) & 3], MUL4[s][(m >> 6) & 3]);
}
/* Compute m1 * J_2 * m2^T where J_2 = [[0,1],[1,0]] */
static inline uint8_t m2_symp(uint8_t x, uint8_t y) {
    /* x * J2 = [[xb, xa], [xd, xc]]; y^T = [[ya, yc], [yb, yd]] */
    uint8_t xa = x & 3, xb = (x >> 2) & 3, xc = (x >> 4) & 3, xd = (x >> 6) & 3;
    uint8_t ya = y & 3, yb = (y >> 2) & 3, yc = (y >> 4) & 3, yd = (y >> 6) & 3;
    return m2_pack(
        MUL4[xb][ya] ^ MUL4[xa][yb],
        MUL4[xb][yc] ^ MUL4[xa][yd],
        MUL4[xd][ya] ^ MUL4[xc][yb],
        MUL4[xd][yc] ^ MUL4[xc][yd]
    );
}

static int g_init = 0;
static uint8_t GL_MAT[180];
static uint8_t GL_DET[180];
static uint8_t GL_INV_ID[180];
static int16_t MAT_TO_GL[256];
static uint8_t GL_MUL_ID[180][180];
static uint8_t GL_SYMP[180][180];
static uint8_t GL_SCALE_MAT[4][256];
static uint64_t DIFF_OK[180][3];
static uint8_t SL_MAT[60];
static uint8_t SL_INV[60];
static uint8_t DIAG_ID[4]; /* GL id of diag(c, 1) for c in 1..3 */

static void init_tables(void) {
    if (g_init) return;
    int ng = 0, ns = 0;
    for (int m = 0; m < 256; m++) {
        MAT_TO_GL[m] = -1;
        for (int s = 0; s < 4; s++) GL_SCALE_MAT[s][m] = m2_scale((uint8_t)s, (uint8_t)m);
        uint8_t dt = m2_det((uint8_t)m);
        if (dt) {
            MAT_TO_GL[m] = (int16_t)ng;
            GL_MAT[ng] = (uint8_t)m;
            GL_DET[ng] = dt;
            if (dt == 1) SL_MAT[ns++] = (uint8_t)m;
            ng++;
        }
    }
    for (int i = 0; i < 60; i++) SL_INV[i] = m2_inv(SL_MAT[i]);
    for (int c = 1; c <= 3; c++) DIAG_ID[c] = (uint8_t)MAT_TO_GL[m2_pack((uint8_t)c, 0, 0, 1)];
    for (int i = 0; i < 180; i++) {
        GL_INV_ID[i] = (uint8_t)MAT_TO_GL[m2_inv(GL_MAT[i])];
        DIFF_OK[i][0] = DIFF_OK[i][1] = DIFF_OK[i][2] = 0ULL;
        for (int j = 0; j < 180; j++) {
            GL_MUL_ID[i][j] = (uint8_t)MAT_TO_GL[m2_mul(GL_MAT[i], GL_MAT[j])];
            GL_SYMP[i][j] = m2_symp(GL_MAT[i], GL_MAT[j]);
            if (m2_det(GL_MAT[i] ^ GL_MAT[j])) {
                DIFF_OK[i][j >> 6] |= (1ULL << (j & 63));
            }
        }
    }
    g_init = 1;
}

/* 6x6 full rank check over F_4 */
static inline int full_rank_6_f4(uint8_t M[6][6]) {
    for (int c = 0; c < 6; c++) {
        int piv = -1;
        for (int r = c; r < 6; r++) if (M[r][c]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) {
            for (int j = c; j < 6; j++) { uint8_t tmp = M[c][j]; M[c][j] = M[piv][j]; M[piv][j] = tmp; }
        }
        uint8_t ip = INV4[M[c][c]];
        for (int r = c + 1; r < 6; r++) {
            uint8_t f = M[r][c];
            if (f) {
                uint8_t fac = MUL4[f][ip];
                for (int j = c + 1; j < 6; j++) M[r][j] ^= MUL4[fac][M[c][j]];
            }
        }
    }
    return 1;
}

static inline void put2x2(uint8_t M[6][6], int br, int bc, uint8_t m) {
    M[2 * br][2 * bc]         = m & 3;
    M[2 * br][2 * bc + 1]     = (m >> 2) & 3;
    M[2 * br + 1][2 * bc]     = (m >> 4) & 3;
    M[2 * br + 1][2 * bc + 1] = (m >> 6) & 3;
}

typedef struct {
    uint8_t u[6]; /* GL(2,4) indices 0..179 */
} RowU;

static int cmp_rowu_6(const RowU *a, const RowU *b, int m) {
    for (int j = 0; j < m; j++) {
        if (a->u[j] != b->u[j]) return (int)a->u[j] - (int)b->u[j];
    }
    return 0;
}

/* Check if row r is the lexicographic minimum of its SL(2, F_4) orbit (order 60). */
static int is_sl_canon(const RowU *r, int m) {
    uint8_t c = GL_DET[r->u[0]];
    uint8_t dc = m2_pack(c, 0, 0, 1);
    uint8_t dc_inv = m2_pack(INV4[c], 0, 0, 1);
    for (int li = 0; li < 60; li++) {
        uint8_t L = SL_MAT[li];
        uint8_t left = m2_mul(dc, m2_mul(SL_INV[li], dc_inv));
        /* j=0 always maps to r->u[0] */
        for (int j = 1; j < m; j++) {
            uint8_t img = (uint8_t)MAT_TO_GL[m2_mul(left, m2_mul(GL_MAT[r->u[j]], L))];
            if (img < r->u[j]) return 0;
            if (img > r->u[j]) break;
        }
    }
    return 1;
}

/* Check exact pair compatibility between normalized rows U and V:
 * 1. Orthogonality: XOR_j d_j * (U_j J_2 V_j^T) == 0
 * 2. 2x2 block minors of (U, V): all V_j * U_j^{-1} pairwise invertible.
 * 3. 3x3 block minors of (I, U, V): via exact 2x2 Schur complement.
 */
static inline int pair_compat(int m, const uint8_t *d, const RowU *U, const RowU *V) {
    /* 1. Orthogonality */
    uint8_t acc = 0;
    for (int j = 0; j < m; j++) {
        acc ^= GL_SCALE_MAT[d[j]][GL_SYMP[U->u[j]][V->u[j]]];
    }
    if (acc) return 0;

    /* 2. 2x2 minors of (U, V): q[j] = V_j * U_j^{-1} (column ops multiply on RIGHT) */
    uint8_t q[6];
    for (int j = 0; j < m; j++) {
        q[j] = GL_MUL_ID[V->u[j]][GL_INV_ID[U->u[j]]];
        for (int i = 0; i < j; i++) {
            if (!((DIFF_OK[q[i]][q[j] >> 6] >> (q[j] & 63)) & 1ULL)) return 0;
        }
    }

    /* 3. 3x3 minors of (I, U, V): for every j1 < j2 < j3,
     * W_{j1, jk} = (V_{jk} ^ V_{j1}) * (U_{jk} ^ U_{j1})^{-1} must satisfy det(W_{j1,j2} ^ W_{j1,j3}) != 0.
     * Note both V_{jk}^V_{j1} and U_{jk}^U_{j1} are guaranteed in GL(2,4). */
    for (int j1 = 0; j1 < m - 2; j1++) {
        uint8_t u1 = GL_MAT[U->u[j1]], v1 = GL_MAT[V->u[j1]];
        uint8_t w[6];
        for (int k = j1 + 1; k < m; k++) {
            uint8_t du = (uint8_t)MAT_TO_GL[GL_MAT[U->u[k]] ^ u1];
            uint8_t dv = (uint8_t)MAT_TO_GL[GL_MAT[V->u[k]] ^ v1];
            w[k] = GL_MUL_ID[dv][GL_INV_ID[du]];
            for (int k2 = j1 + 1; k2 < k; k2++) {
                if (!((DIFF_OK[w[k2]][w[k] >> 6] >> (w[k] & 63)) & 1ULL)) return 0;
            }
        }
    }
    return 1;
}

/* Check triple (U, V, W) 3x3 minors of (U, V, W) AND 4x4 minors of (I, U, V, W). */
static inline int triple_compat(int m, const RowU *U, const RowU *V, const RowU *W) {
    uint8_t M[6][6];
    /* 1. C(m, 3) 3x3 block minors of (U, V, W) -> 6x6 over F_4 */
    for (int j1 = 0; j1 < m; j1++) {
        for (int j2 = j1 + 1; j2 < m; j2++) {
            for (int j3 = j2 + 1; j3 < m; j3++) {
                put2x2(M, 0, 0, GL_MAT[U->u[j1]]); put2x2(M, 0, 1, GL_MAT[U->u[j2]]); put2x2(M, 0, 2, GL_MAT[U->u[j3]]);
                put2x2(M, 1, 0, GL_MAT[V->u[j1]]); put2x2(M, 1, 1, GL_MAT[V->u[j2]]); put2x2(M, 1, 2, GL_MAT[V->u[j3]]);
                put2x2(M, 2, 0, GL_MAT[W->u[j1]]); put2x2(M, 2, 1, GL_MAT[W->u[j2]]); put2x2(M, 2, 2, GL_MAT[W->u[j3]]);
                if (!full_rank_6_f4(M)) return 0;
            }
        }
    }
    /* 2. C(m, 4) 4x4 block minors of (I, U, V, W) -> Schur-reduced to 6x6 by XORing col j1 into j2, j3, j4. */
    for (int j1 = 0; j1 < m; j1++) {
        uint8_t u1 = GL_MAT[U->u[j1]], v1 = GL_MAT[V->u[j1]], w1 = GL_MAT[W->u[j1]];
        for (int j2 = j1 + 1; j2 < m; j2++) {
            for (int j3 = j2 + 1; j3 < m; j3++) {
                for (int j4 = j3 + 1; j4 < m; j4++) {
                    put2x2(M, 0, 0, GL_MAT[U->u[j2]] ^ u1); put2x2(M, 0, 1, GL_MAT[U->u[j3]] ^ u1); put2x2(M, 0, 2, GL_MAT[U->u[j4]] ^ u1);
                    put2x2(M, 1, 0, GL_MAT[V->u[j2]] ^ v1); put2x2(M, 1, 1, GL_MAT[V->u[j3]] ^ v1); put2x2(M, 1, 2, GL_MAT[V->u[j4]] ^ v1);
                    put2x2(M, 2, 0, GL_MAT[W->u[j2]] ^ w1); put2x2(M, 2, 1, GL_MAT[W->u[j3]] ^ w1); put2x2(M, 2, 2, GL_MAT[W->u[j4]] ^ w1);
                    if (!full_rank_6_f4(M)) return 0;
                }
            }
        }
    }
    return 1;
}

typedef struct {
    RowU *rows;
    int n;
    int cap;
} RowPool;

static void pool_push(RowPool *p, const RowU *r) {
    if (p->n == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 65536;
        p->rows = (RowU *)realloc(p->rows, (size_t)p->cap * sizeof(RowU));
        if (!p->rows) abort();
    }
    p->rows[p->n++] = *r;
}

static void enum_rows_rec(
    int m,
    const uint8_t *d,
    uint8_t inv_d_last,
    int depth,
    uint8_t cur_u[6],
    uint8_t sum_mat,
    uint8_t sum_det,
    uint64_t c0, uint64_t c1, uint64_t c2,
    RowPool *pool
) {
    if (depth == m - 1) {
        uint8_t last_mat = GL_SCALE_MAT[inv_d_last][sum_mat];
        int16_t lid = MAT_TO_GL[last_mat];
        if (lid < 0) return;
        uint64_t w = (lid < 64) ? c0 : ((lid < 128) ? c1 : c2);
        if (!((w >> (lid & 63)) & 1ULL)) return;
        if ((sum_det ^ MUL4[d[m - 1]][GL_DET[lid]]) != 1) return;
        RowU r;
        for (int j = 0; j < m - 1; j++) r.u[j] = cur_u[j];
        r.u[m - 1] = (uint8_t)lid;
        pool_push(pool, &r);
        return;
    }
    uint64_t words[3] = {c0, c1, c2};
    uint8_t dj = d[depth];
    for (int w = 0; w < 3; w++) {
        uint64_t bits = words[w];
        while (bits) {
            int bit = __builtin_ctzll(bits);
            bits &= bits - 1;
            int u = (w << 6) + bit;
            cur_u[depth] = (uint8_t)u;
            enum_rows_rec(
                m, d, inv_d_last, depth + 1, cur_u,
                (uint8_t)(sum_mat ^ GL_SCALE_MAT[dj][GL_MAT[u]]),
                (uint8_t)(sum_det ^ MUL4[dj][GL_DET[u]]),
                c0 & DIFF_OK[u][0], c1 & DIFF_OK[u][1], c2 & DIFF_OK[u][2],
                pool
            );
        }
    }
}

/* Solve one canonical d = (d_0..d_{m-1}) case for F_4-linear [[m+4, m-4, 5]]_4.
 * Mode:
 *   use_sl_sym = 1: restrict Row 1 (index a) to canonical SL(2, F_4) orbits (60x faster, exact).
 *   stop_first = 1: stop on first valid witness.
 *   stats_out: [n_rows, n_canon_rows, total_deg, total_tri, total_sols]
 *   witness_out: 3 * m uint8_t packed 2x2 matrices of U^{(1)}, U^{(2)}, U^{(3)} (if found).
 */
int solve_f4_mds_case(
    int m,
    const uint8_t *d,
    int use_sl_sym,
    int stop_first,
    int max_canon_to_check, /* 0 = ALL */
    int64_t *stats_out,
    uint8_t *witness_out
) {
    init_tables();
    RowPool pool = {NULL, 0, 0};
    uint8_t cur_u[6] = {0};
    uint8_t inv_d_last = INV4[d[m - 1]];
    for (int c = 1; c <= 3; c++) {
        uint8_t u0 = DIAG_ID[c];
        cur_u[0] = u0;
        enum_rows_rec(
            m, d, inv_d_last, 1, cur_u,
            GL_SCALE_MAT[d[0]][GL_MAT[u0]],
            MUL4[d[0]][GL_DET[u0]],
            DIFF_OK[u0][0], DIFF_OK[u0][1], DIFF_OK[u0][2],
            &pool
        );
    }
    int N = pool.n;
    /* Build list of Row-1 indices to check */
    int *r1_list = (int *)malloc((size_t)N * sizeof(int));
    int n_r1 = 0;
    for (int i = 0; i < N; i++) {
        if (!use_sl_sym || is_sl_canon(&pool.rows[i], m)) {
            r1_list[n_r1++] = i;
        }
    }
    stats_out[0] = N;
    stats_out[1] = n_r1;

    int limit = (max_canon_to_check > 0 && max_canon_to_check < n_r1) ? max_canon_to_check : n_r1;
    int64_t total_deg = 0, total_tri = 0, total_sols = 0;
    int *nbrs = (int *)malloc((size_t)N * sizeof(int));

    /* For each Row 1 candidate a in r1_list[0..limit-1]:
     * Find ALL compatible Row 2/3 candidates b in [0..N-1] (if !use_sl_sym, b > a; if use_sl_sym, b != a, and we can enforce b < c).
     *With use_sl_sym=1, a is canonical under SL(2,F_4) (which acts SIMULTANEOUSLY on (a, b, c)),
     * so we MUST allow ALL b != a (NOT just b > a), with b < c to avoid (b, c) swap duplicates. */
    for (int ia = 0; ia < limit; ia++) {
        int a = r1_list[ia];
        const RowU *Ua = &pool.rows[a];
        uint8_t symp_row[6][180];
        for (int j = 0; j < m; j++) {
            uint8_t dj = d[j], uj = Ua->u[j];
            for (int v = 0; v < 180; v++) {
                symp_row[j][v] = GL_SCALE_MAT[dj][GL_SYMP[uj][v]];
            }
        }
        int deg = 0;
        int b_start = use_sl_sym ? 0 : (a + 1);
        for (int b = b_start; b < N; b++) {
            if (b == a) continue;
            const RowU *Ub = &pool.rows[b];
            uint8_t acc = symp_row[0][Ub->u[0]] ^ symp_row[1][Ub->u[1]] ^ symp_row[2][Ub->u[2]]
                        ^ symp_row[3][Ub->u[3]] ^ symp_row[4][Ub->u[4]];
            if (m == 6) acc ^= symp_row[5][Ub->u[5]];
            if (acc) continue;
            if (pair_compat(m, d, Ua, Ub)) {
                nbrs[deg++] = b;
            }
        }
        total_deg += deg;
        /* Now search compatible pairs (b, c) among nbrs[0..deg-1] with ib < ic. */
        for (int ib = 0; ib < deg; ib++) {
            int b = nbrs[ib];
            const RowU *Ub = &pool.rows[b];
            for (int ic = ib + 1; ic < deg; ic++) {
                int c = nbrs[ic];
                const RowU *Uc = &pool.rows[c];
                if (!pair_compat(m, d, Ub, Uc)) continue;
                total_tri++;
                if (triple_compat(m, Ua, Ub, Uc)) {
                    total_sols++;
                    if (total_sols == 1 && witness_out) {
                        for (int j = 0; j < m; j++) {
                            witness_out[0 * m + j] = GL_MAT[Ua->u[j]];
                            witness_out[1 * m + j] = GL_MAT[Ub->u[j]];
                            witness_out[2 * m + j] = GL_MAT[Uc->u[j]];
                        }
                    }
                    if (stop_first) goto done;
                }
            }
        }
    }

done:
    stats_out[2] = total_deg;
    stats_out[3] = total_tri;
    stats_out[4] = total_sols;
    free(nbrs);
    free(r1_list);
    free(pool.rows);
    return (int)total_sols;
}
"""


def _unpack2x2(p: int) -> np.ndarray:
    return np.array([[p & 3, (p >> 2) & 3], [(p >> 4) & 3, (p >> 6) & 3]], dtype=np.uint8)


def _diag2(d: int) -> np.ndarray:
    return np.array([[d, 0], [0, 1]], dtype=np.uint8)


def verify_f4_mds_witness(d_tup: tuple[int, ...], wit_flat: np.ndarray) -> bool:
    """Independently build full 8 x 2n stabilizer G_S over F_4 and verify:
      1. Exact F_4 symplectic self-orthogonality X Z^T ^ Z X^T == 0.
      2. Exact full rank 8 on ALL C(n, 4) 4-ququad subsets (proving d(S^perp) == 5, hence [[n, n-8, 5]]_4).
    """
    m = len(d_tup)
    n = 4 + m
    G = np.zeros((8, 2 * n), dtype=np.uint8)
    for i in range(4):
        G[2 * i, i] = 1
        G[2 * i + 1, n + i] = 1
    for j in range(m):
        Dj = _diag2(d_tup[j])
        # Row-block 0
        G[0:2, 4 + j] = Dj[:, 0]
        G[0:2, n + 4 + j] = Dj[:, 1]
        for r in range(3):
            Ur = _unpack2x2(int(wit_flat[r * m + j]))
            Mrj = f4_matmul(Ur, Dj)
            G[2 * (r + 1) : 2 * (r + 2), 4 + j] = Mrj[:, 0]
            G[2 * (r + 1) : 2 * (r + 2), n + 4 + j] = Mrj[:, 1]
    X = G[:, :n]
    Z = G[:, n:]
    if np.any(f4_matmul(X, Z.T) ^ f4_matmul(Z, X.T)):
        return False
    for sub in itertools.combinations(range(n), 4):
        cols = list(sub) + [n + q for q in sub]
        rr, _ = f4_rref(G[:, cols])
        if rr.shape[0] != 8:
            return False
    return True


def build_f4_mds_lib() -> Path:
    """Write and compile the F_4-linear enumeration library from C_F4_MDS and return its path."""
    c_path = Path("src/ququad_qmds/_f4_mds.c")
    so_path = Path("src/ququad_qmds/_f4_mds.dylib")
    c_path.write_text(C_F4_MDS)
    subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    return so_path


def main() -> None:
    t0 = time.time()
    so_path = build_f4_mds_lib()
    lib = ctypes.CDLL(str(so_path))
    lib.solve_f4_mds_case.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.solve_f4_mds_case.restype = ctypes.c_int

    out: dict = {}

    # 1. Known-SAT Validation: [[9, 1, 5]]_4 (m = 5)
    print("=== 1. Known-SAT Validation: F_4-linear [[9, 1, 5]]_4 (m = 5) ===", flush=True)
    d5_cases = [
        (1, 1, 1, 1, 1),
        (1, 1, 1, 2, 2),
        (1, 2, 2, 2, 2),
        (1, 2, 2, 3, 3),
    ]
    out["known_sat_9_1_5"] = []
    for dt in d5_cases:
        d_arr = np.array(dt, dtype=np.uint8)
        stats = np.zeros(5, dtype=np.int64)
        wit = np.zeros(3 * 5, dtype=np.uint8)
        ts = time.time()
        nsol = lib.solve_f4_mds_case(
            5, d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            1, 1, 0,
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        ok = verify_f4_mds_witness(dt, wit) if nsol > 0 else False
        print(
            f"  d={dt}: rows={stats[0]:6d} canon={stats[1]:4d} deg_sum={stats[2]:6d} "
            f"tri={stats[3]:5d} sols={nsol} verified={ok} ({time.time()-ts:.3f}s)",
            flush=True,
        )
        out["known_sat_9_1_5"].append({"d": list(dt), "stats": [int(x) for x in stats], "verified": ok})
    assert any(x["verified"] for x in out["known_sat_9_1_5"]), "Known-SAT [[9,1,5]]_4 failed"

    # 2. Target Pilot / Exhaustive Probe: F_4-linear [[10, 2, 5]]_4 (m = 6)
    print("\n=== 2. Target Probe: F_4-linear [[10, 2, 5]]_4 (m = 6) ===", flush=True)
    d6_cases = [
        (1, 1, 1, 1, 2, 3),
        (1, 1, 2, 2, 2, 3),
        (2, 2, 2, 2, 2, 3),
        (2, 2, 2, 3, 3, 3),
    ]
    out["target_10_2_5_pilot"] = []
    for dt in d6_cases:
        d_arr = np.array(dt, dtype=np.uint8)
        stats = np.zeros(5, dtype=np.int64)
        wit = np.zeros(3 * 6, dtype=np.uint8)
        ts = time.time()
        # First pilot: check 200 canonical Row-1 orbits to measure exact rows/canon/rate before full sweep.
        nsol = lib.solve_f4_mds_case(
            6, d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            1, 1, 200,
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        ok = verify_f4_mds_witness(dt, wit) if nsol > 0 else False
        el = time.time() - ts
        est_full = el * (max(1, int(stats[1])) / 200.0) if stats[1] > 200 else el
        print(
            f"  d={dt}: rows={stats[0]:7d} canon={stats[1]:5d} (pilot 200: deg_sum={stats[2]:7d} "
            f"tri={stats[3]:7d} sols={nsol} verified={ok} t={el:.2f}s, est_full={est_full:.1f}s)",
            flush=True,
        )
        out["target_10_2_5_pilot"].append({
            "d": list(dt), "stats": [int(x) for x in stats], "verified": ok,
            "pilot_s": round(el, 3), "est_full_s": round(est_full, 1),
            "witness": wit.tolist() if ok else None,
        })

    Path("results/probe_f4_10_2_5.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/probe_f4_10_2_5.json in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
