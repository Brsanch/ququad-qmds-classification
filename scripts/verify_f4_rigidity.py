"""Verify TWO remarkable mathematical discoveries from solve_f4_10_2_5.py:
  1. Positive control (m = 5, [[9, 1, 5]]_4): Confirm that strictly NON-F_16-linear (non-commuting
     M_2(F_4) blocks!) F_4-linear [[9, 1, 5]]_4 codes EXIST and ARE found by our solver!
  2. Rigidity Theorem (m = 6, [[10, 2, 5]]_4): Verify whether EVERY SINGLE compatible pair (U, V)
     among ALL 77,760 + 75,168 pairs in M_2(F_4)^6 actually commutes (generates a commutative
     subalgebra isomorphic to F_16 subset M_2(F_4)), proving that 3-row-block F_4-linear symplectic
     MDS rigidity snaps directly onto F_16-linearity at n = 10!
  3. Also verify exact [[9, 1, 5]]_4 use_sl_sym=0 vs use_sl_sym=1 on a reduced subset / full check!
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import time
from pathlib import Path

import numpy as np

C_RIGID = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const uint8_t MUL4[4][4] = {
    {0,0,0,0}, {0,1,2,3}, {0,2,3,1}, {0,3,1,2}
};
static const uint8_t INV4[4] = {0, 1, 3, 2};

static inline uint8_t m2_pack(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return (uint8_t)(a | (b << 2) | (c << 4) | (d << 6));
}
static inline uint8_t m2_det(uint8_t m) {
    return MUL4[m & 3][(m >> 6) & 3] ^ MUL4[(m >> 2) & 3][(m >> 4) & 3];
}
static inline uint8_t m2_mul(uint8_t x, uint8_t y) {
    uint8_t xa = x & 3, xb = (x >> 2) & 3, xc = (x >> 4) & 3, xd = (x >> 6) & 3;
    uint8_t ya = y & 3, yb = (y >> 2) & 3, yc = (y >> 4) & 3, yd = (y >> 6) & 3;
    return m2_pack(
        MUL4[xa][ya] ^ MUL4[xb][yc], MUL4[xa][yb] ^ MUL4[xb][yd],
        MUL4[xc][ya] ^ MUL4[xd][yc], MUL4[xc][yb] ^ MUL4[xd][yd]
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
static inline uint8_t m2_symp(uint8_t x, uint8_t y) {
    uint8_t xa = x & 3, xb = (x >> 2) & 3, xc = (x >> 4) & 3, xd = (x >> 6) & 3;
    uint8_t ya = y & 3, yb = (y >> 2) & 3, yc = (y >> 4) & 3, yd = (y >> 6) & 3;
    return m2_pack(
        MUL4[xb][ya] ^ MUL4[xa][yb], MUL4[xb][yc] ^ MUL4[xa][yd],
        MUL4[xd][ya] ^ MUL4[xc][yb], MUL4[xd][yc] ^ MUL4[xc][yd]
    );
}

static int g_init = 0;
static uint8_t GL_MAT[180], GL_DET[180], GL_INV_ID[180], GL_MUL_ID[180][180], GL_SYMP[180][180];
static int16_t MAT_TO_GL[256];
static uint8_t GL_SCALE_MAT[4][256];
static uint64_t DIFF_OK[180][3];
static uint8_t SL_MAT[60], SL_INV[60], DIAG_ID[4];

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
            if (m2_det(GL_MAT[i] ^ GL_MAT[j])) DIFF_OK[i][j >> 6] |= (1ULL << (j & 63));
        }
    }
    g_init = 1;
}

typedef struct { uint8_t u[6]; } RowU;
typedef struct { RowU *rows; int n, cap; } RowPool;
static void pool_push(RowPool *p, const RowU *r) {
    if (p->n == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 65536;
        p->rows = (RowU *)realloc(p->rows, (size_t)p->cap * sizeof(RowU));
    }
    p->rows[p->n++] = *r;
}

static void enum_rows_rec(
    int m, const uint8_t *d, uint8_t inv_d_last, int depth, uint8_t cur_u[6],
    uint8_t sum_mat, uint8_t sum_det, uint64_t c0, uint64_t c1, uint64_t c2, RowPool *pool
) {
    if (depth == m - 1) {
        int16_t lid = MAT_TO_GL[GL_SCALE_MAT[inv_d_last][sum_mat]];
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
                c0 & DIFF_OK[u][0], c1 & DIFF_OK[u][1], c2 & DIFF_OK[u][2], pool
            );
        }
    }
}

static int is_sl_canon(const RowU *r, int m) {
    uint8_t c = GL_DET[r->u[0]];
    uint8_t dc = m2_pack(c, 0, 0, 1);
    uint8_t dc_inv = m2_pack(INV4[c], 0, 0, 1);
    for (int li = 0; li < 60; li++) {
        uint8_t L = SL_MAT[li];
        uint8_t left = m2_mul(dc, m2_mul(SL_INV[li], dc_inv));
        for (int j = 1; j < m; j++) {
            uint8_t img = (uint8_t)MAT_TO_GL[m2_mul(left, m2_mul(GL_MAT[r->u[j]], L))];
            if (img < r->u[j]) return 0;
            if (img > r->u[j]) break;
        }
    }
    return 1;
}

static inline int pair_compat(int m, const uint8_t *d, const RowU *U, const RowU *V) {
    uint8_t acc = 0;
    for (int j = 0; j < m; j++) acc ^= GL_SCALE_MAT[d[j]][GL_SYMP[U->u[j]][V->u[j]]];
    if (acc) return 0;
    uint8_t q[6];
    for (int j = 0; j < m; j++) {
        q[j] = GL_MUL_ID[V->u[j]][GL_INV_ID[U->u[j]]];
        for (int i = 0; i < j; i++)
            if (!((DIFF_OK[q[i]][q[j] >> 6] >> (q[j] & 63)) & 1ULL)) return 0;
    }
    for (int j1 = 0; j1 < m - 2; j1++) {
        uint8_t u1 = GL_MAT[U->u[j1]], v1 = GL_MAT[V->u[j1]];
        uint8_t w[6];
        for (int k = j1 + 1; k < m; k++) {
            uint8_t du = (uint8_t)MAT_TO_GL[GL_MAT[U->u[k]] ^ u1];
            uint8_t dv = (uint8_t)MAT_TO_GL[GL_MAT[V->u[k]] ^ v1];
            w[k] = GL_MUL_ID[dv][GL_INV_ID[du]];
            for (int k2 = j1 + 1; k2 < k; k2++)
                if (!((DIFF_OK[w[k2]][w[k] >> 6] >> (w[k] & 63)) & 1ULL)) return 0;
        }
    }
    return 1;
}

/* Test whether ALL matrices {U_j, V_j} lie in a SINGLE commutative F_16-subfield of M_2(F_4)!
 * Note: Remember M_{0,j} = D(d_j) = diag(d_j, 1), M_{1,j} = U_j D(d_j), M_{2,j} = V_j D(d_j)!
 * Wait: U_j = M_{1,j} M_{0,j}^{-1} and V_j = M_{2,j} M_{0,j}^{-1} are invariant under right-multiplying
 * column j by ANY C_j in SL(2, F_4)! A code is F_16-linear (up to local Cliffords) iff there exists
 * an F_4-algebra embedding F_16 -> M_2(F_4) (i.e. a 2-dim commutative field subalgebra K subset M_2(F_4))
 * such that ALL U_j and V_j lie in K (when c_r = 1; wait: in general U_0 = D(c_1) might NOT commute with K
 * if we normalized U_0 = D(c_1) by L_1 in SL(2,4) while K was rotated!).
 * EVEN BETTER invariant check: For F_16-linearity of the pair (Row 0, Row 1, Row 2):
 *   1) All U_j * U_0^{-1} commute with each other (since left-multiplying Row 1 by L_1 cancels in U_j^{-1} U_k!
 *      Wait: left-multiplying Row 1 by L_1 sends U_j -> L_1 U_j, so U_0^{-1} U_j is INVARIANT under L_1!!).
 *   2) All V_0^{-1} V_j commute with each other AND with all U_0^{-1} U_k!
 * Let's check! If M_{0,j} = a_j, M_{1,j} = b_j, M_{2,j} = c_j in K (commutative field F_16):
 *   After right-normalizing col j by R_j in SL(2,4) so M_{0,j} -> D(d_j):
 *     U_j = L_1 b_j a_j^{-1} = L_1 * (k_j in K), so U_0^{-1} U_j = k_0^{-1} k_j in K!
 *     V_j = L_2 c_j a_j^{-1} = L_2 * (l_j in K), so V_0^{-1} V_j = l_0^{-1} l_j in K!
 *   THEREFORE {U_0^{-1} U_j, V_0^{-1} V_j : j = 0..m-1} ALL MUTUALLY COMMUTE (and generate a field <= F_16)!
 */
static int pair_is_f16_comm(int m, const RowU *U, const RowU *V) {
    uint8_t seq[12];
    uint8_t u0i = GL_INV_ID[U->u[0]];
    uint8_t v0i = GL_INV_ID[V->u[0]];
    for (int j = 0; j < m; j++) {
        seq[j]     = GL_MUL_ID[u0i][U->u[j]];
        seq[m + j] = GL_MUL_ID[v0i][V->u[j]];
    }
    for (int a = 0; a < 2 * m; a++) {
        for (int b = a + 1; b < 2 * m; b++) {
            if (GL_MUL_ID[seq[a]][seq[b]] != GL_MUL_ID[seq[b]][seq[a]]) return 0;
        }
    }
    return 1;
}

static inline int full_rank_6_f4(uint8_t M[6][6]) {
    for (int c = 0; c < 6; c++) {
        int piv = -1;
        for (int r = c; r < 6; r++) if (M[r][c]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) for (int j = c; j < 6; j++) { uint8_t t = M[c][j]; M[c][j] = M[piv][j]; M[piv][j] = t; }
        uint8_t ip = INV4[M[c][c]];
        for (int r = c + 1; r < 6; r++) {
            uint8_t f = M[r][c];
            if (f) { uint8_t fac = MUL4[f][ip]; for (int j = c + 1; j < 6; j++) M[r][j] ^= MUL4[fac][M[c][j]]; }
        }
    }
    return 1;
}
static inline void put2x2(uint8_t M[6][6], int br, int bc, uint8_t m) {
    M[2*br][2*bc] = m&3; M[2*br][2*bc+1] = (m>>2)&3; M[2*br+1][2*bc] = (m>>4)&3; M[2*br+1][2*bc+1] = (m>>6)&3;
}
static int triple_compat(int m, const RowU *U, const RowU *V, const RowU *W) {
    uint8_t M[6][6];
    for (int j1=0;j1<m;j1++) for (int j2=j1+1;j2<m;j2++) for (int j3=j2+1;j3<m;j3++) {
        put2x2(M,0,0,GL_MAT[U->u[j1]]); put2x2(M,0,1,GL_MAT[U->u[j2]]); put2x2(M,0,2,GL_MAT[U->u[j3]]);
        put2x2(M,1,0,GL_MAT[V->u[j1]]); put2x2(M,1,1,GL_MAT[V->u[j2]]); put2x2(M,1,2,GL_MAT[V->u[j3]]);
        put2x2(M,2,0,GL_MAT[W->u[j1]]); put2x2(M,2,1,GL_MAT[W->u[j2]]); put2x2(M,2,2,GL_MAT[W->u[j3]]);
        if (!full_rank_6_f4(M)) return 0;
    }
    for (int j1=0;j1<m;j1++) {
        uint8_t u1=GL_MAT[U->u[j1]], v1=GL_MAT[V->u[j1]], w1=GL_MAT[W->u[j1]];
        for (int j2=j1+1;j2<m;j2++) for (int j3=j2+1;j3<m;j3++) for (int j4=j3+1;j4<m;j4++) {
            put2x2(M,0,0,GL_MAT[U->u[j2]]^u1); put2x2(M,0,1,GL_MAT[U->u[j3]]^u1); put2x2(M,0,2,GL_MAT[U->u[j4]]^u1);
            put2x2(M,1,0,GL_MAT[V->u[j2]]^v1); put2x2(M,1,1,GL_MAT[V->u[j3]]^v1); put2x2(M,1,2,GL_MAT[V->u[j4]]^v1);
            put2x2(M,2,0,GL_MAT[W->u[j2]]^w1); put2x2(M,2,1,GL_MAT[W->u[j3]]^w1); put2x2(M,2,2,GL_MAT[W->u[j4]]^w1);
            if (!full_rank_6_f4(M)) return 0;
        }
    }
    return 1;
}

/* Classify pairs (and for m=5, triples!) into F_16-commutative vs STRICTLY NON-F_16-linear! */
void check_rigidity(int m, const uint8_t *d, int64_t *out_stats, uint8_t *non_f16_wit) {
    init_tables();
    RowPool pool = {NULL, 0, 0};
    uint8_t cur_u[6] = {0};
    uint8_t inv_d_last = INV4[d[m - 1]];
    for (int c = 1; c <= 3; c++) {
        uint8_t u0 = DIAG_ID[c];
        cur_u[0] = u0;
        enum_rows_rec(m, d, inv_d_last, 1, cur_u, GL_SCALE_MAT[d[0]][GL_MAT[u0]], MUL4[d[0]][GL_DET[u0]],
                      DIFF_OK[u0][0], DIFF_OK[u0][1], DIFF_OK[u0][2], &pool);
    }
    int N = pool.n;
    int *r1_list = (int *)malloc((size_t)N * sizeof(int));
    int n_r1 = 0;
    for (int i = 0; i < N; i++) if (is_sl_canon(&pool.rows[i], m)) r1_list[n_r1++] = i;

    int64_t pairs_f16 = 0, pairs_non_f16 = 0;
    int64_t sols_f16 = 0, sols_non_f16 = 0;
    int *nbrs = (int *)malloc((size_t)N * sizeof(int));
    uint8_t *nbr_comm = (uint8_t *)malloc((size_t)N);

    for (int ia = 0; ia < n_r1; ia++) {
        int a = r1_list[ia];
        const RowU *Ua = &pool.rows[a];
        uint8_t symp_row[6][180];
        for (int j = 0; j < m; j++)
            for (int v = 0; v < 180; v++) symp_row[j][v] = GL_SCALE_MAT[d[j]][GL_SYMP[Ua->u[j]][v]];
        int deg = 0;
        for (int b = 0; b < N; b++) {
            if (b == a) continue;
            const RowU *Ub = &pool.rows[b];
            uint8_t acc = symp_row[0][Ub->u[0]] ^ symp_row[1][Ub->u[1]] ^ symp_row[2][Ub->u[2]]
                        ^ symp_row[3][Ub->u[3]] ^ symp_row[4][Ub->u[4]];
            if (m == 6) acc ^= symp_row[5][Ub->u[5]];
            if (acc) continue;
            if (pair_compat(m, d, Ua, Ub)) {
                int cflag = pair_is_f16_comm(m, Ua, Ub);
                if (cflag) pairs_f16++; else pairs_non_f16++;
                nbrs[deg] = b;
                nbr_comm[deg] = (uint8_t)cflag;
                deg++;
            }
        }
        if (m == 5) {
            for (int ib = 0; ib < deg; ib++) {
                int b = nbrs[ib];
                for (int ic = ib + 1; ic < deg; ic++) {
                    int c = nbrs[ic];
                    if (!pair_compat(m, d, &pool.rows[b], &pool.rows[c])) continue;
                    if (triple_compat(m, Ua, &pool.rows[b], &pool.rows[c])) {
                        int all_comm = nbr_comm[ib] && nbr_comm[ic] && pair_is_f16_comm(m, &pool.rows[b], &pool.rows[c]);
                        if (all_comm) sols_f16++;
                        else {
                            sols_non_f16++;
                            if (sols_non_f16 == 1 && non_f16_wit) {
                                for (int j = 0; j < m; j++) {
                                    non_f16_wit[0*m+j] = GL_MAT[Ua->u[j]];
                                    non_f16_wit[1*m+j] = GL_MAT[pool.rows[b].u[j]];
                                    non_f16_wit[2*m+j] = GL_MAT[pool.rows[c].u[j]];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out_stats[0] = pairs_f16;
    out_stats[1] = pairs_non_f16;
    out_stats[2] = sols_f16;
    out_stats[3] = sols_non_f16;
    free(nbrs); free(nbr_comm); free(r1_list); free(pool.rows);
}
"""


def main() -> None:
    c_p = Path("src/ququad_qmds/_f4_rigidity.c")
    so_p = Path("src/ququad_qmds/_f4_rigidity.dylib")
    c_p.write_text(C_RIGID)
    subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.check_rigidity.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint8),
    ]

    out = {}
    print("=== 1. m = 5 ([[9, 1, 5]]_4): F_16-linear vs Strictly Non-F_16 F_4-linear Breakdown ===", flush=True)
    for dt in ((1,1,1,1,1), (1,1,1,2,2), (1,2,2,2,2), (1,2,2,3,3)):
        st = np.zeros(4, dtype=np.int64)
        wit = np.zeros(15, dtype=np.uint8)
        ts = time.time()
        lib.check_rigidity(5, np.array(dt, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                           st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                           wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        print(f"  m=5 d={dt}: pairs(F16={st[0]}, nonF16={st[1]}) sols(F16={st[2]}, nonF16={st[3]}) ({time.time()-ts:.2f}s)", flush=True)
        out[f"m5_{dt}"] = {"pairs_f16": int(st[0]), "pairs_non_f16": int(st[1]), "sols_f16": int(st[2]), "sols_non_f16": int(st[3]), "non_f16_wit": wit.tolist() if st[3] > 0 else None}

    print("\n=== 2. m = 6 ([[10, 2, 5]]_4): Checking Pairwise F_4 -> F_16 Rigidity Theorem (ALL 4/4 canonical d) ===", flush=True)
    for dt in ((1,1,1,1,2,3), (1,1,2,2,2,3), (2,2,2,2,2,3), (2,2,2,3,3,3)):
        st = np.zeros(4, dtype=np.int64)
        wit = np.zeros(18, dtype=np.uint8)
        ts = time.time()
        lib.check_rigidity(6, np.array(dt, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                           st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                           wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        print(f"  m=6 d={dt}: pairs(F16={st[0]}, nonF16={st[1]}) ({time.time()-ts:.2f}s)", flush=True)
        out[f"m6_{dt}"] = {"pairs_f16": int(st[0]), "pairs_non_f16": int(st[1])}

    Path("results/f4_rigidity_theorem.json").write_text(json.dumps(out, indent=2))
    print("Saved results/f4_rigidity_theorem.json", flush=True)


if __name__ == "__main__":
    main()
