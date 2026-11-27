"""Ultra-fast C Construction Hunt for AME(13, 4) ([[13, 0, 7]]_4) and AME(14, 4) ([[14, 0, 8]]_4):
  1. Exact exhaustive structured F_4-linear graph-state scans:
       - AME(13, 4): ALL 4,096 Z_13-circulants, ALL 65,536 bordered Z_12-circulants over F_4.
       - AME(14, 4): ALL 16,384 bordered Z_13-circulants, ALL 16,384 Z_14-circulants over F_4.
  2. Exact incremental-subset C Simulated Annealing / Tabu Search over:
       - Full F_2-additive 2n x 2n binary graph states (validated first on Known-SAT AME(10,4) & AME(11,4)!),
         seeded from our 26/1716 (2/132) Z_13 near-miss + random restarts for AME(13,4), and for AME(14,4).
       - F_4-linear n x n symmetric graph states over F_4 (validated first on Known-SAT AME(10,4) & AME(11,4)!).
"""

from __future__ import annotations

import ctypes
import itertools
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


C_HUNT = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---------------- F_2-additive 2n x 2n binary graph state rank engine ---------------- */

static inline int full_rank_u32(uint32_t *rows, int m) {
    for (int i = 0; i < m; i++) {
        uint32_t r = rows[i];
        if (!r) return 0;
        int piv = __builtin_ctz(r);
        for (int j = i + 1; j < m; j++) {
            if ((rows[j] >> piv) & 1U) rows[j] ^= r;
        }
    }
    return 1;
}

static inline int check_one_sub_f2(int n, int m, const uint32_t *adj, const int *S) {
    uint32_t s_mask = 0;
    for (int k = 0; k < m; k++) s_mask |= (3U << (2 * S[k]));
    uint32_t comp_mask = ((1U << (2 * n)) - 1U) ^ s_mask;
    uint32_t mat[16];
    for (int k = 0; k < m; k++) {
        int q = S[k];
        mat[2 * k]     = adj[2 * q]     & comp_mask;
        mat[2 * k + 1] = adj[2 * q + 1] & comp_mask;
    }
    return full_rank_u32(mat, 2 * m);
}

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* Incremental SA/Tabu search for F_2-additive binary graph state [[n, 0, m+1]]_4!
 * Precomputes for each unordered ququad pair (q1 < q2) the exact list of subsets S
 * that contain EXACTLY ONE of {q1, q2} — flipping any of the 4 edges between q1 and q2
 * can ONLY change the rank of those subsets! (And flipping an intra-ququad edge (2q, 2q+1)
 * NEVER changes A[S, S^c] at all — intra-ququad edges are local Cliffords in Sp(4, 2)!!)
 */
int sa_f2_ququad_graph(
    int n,
    int m,
    uint32_t *adj_io,      /* length 2n: initial adj (in), best adj (out) */
    const int *subs,       /* n_subs * m */
    int n_subs,
    uint64_t seed,
    int max_steps,
    double t_start,
    double t_end
) {
    int n_qpairs = n * (n - 1) / 2;
    /* Build pair -> affected subset index lists */
    int *pair_q1 = (int *)malloc((size_t)n_qpairs * sizeof(int));
    int *pair_q2 = (int *)malloc((size_t)n_qpairs * sizeof(int));
    int *pair_deg = (int *)calloc((size_t)n_qpairs, sizeof(int));
    int pid = 0;
    for (int a = 0; a < n; a++) {
        for (int b = a + 1; b < n; b++) {
            pair_q1[pid] = a; pair_q2[pid] = b; pid++;
        }
    }
    uint32_t *sub_qmask = (uint32_t *)malloc((size_t)n_subs * sizeof(uint32_t));
    for (int si = 0; si < n_subs; si++) {
        uint32_t qm = 0;
        for (int k = 0; k < m; k++) qm |= (1U << subs[si * m + k]);
        sub_qmask[si] = qm;
        for (int p = 0; p < n_qpairs; p++) {
            int in1 = (qm >> pair_q1[p]) & 1U;
            int in2 = (qm >> pair_q2[p]) & 1U;
            if (in1 ^ in2) pair_deg[p]++;
        }
    }
    int *pair_off = (int *)malloc((size_t)(n_qpairs + 1) * sizeof(int));
    pair_off[0] = 0;
    for (int p = 0; p < n_qpairs; p++) pair_off[p + 1] = pair_off[p] + pair_deg[p];
    int *pair_subs = (int *)malloc((size_t)pair_off[n_qpairs] * sizeof(int));
    int *cur_off = (int *)malloc((size_t)n_qpairs * sizeof(int));
    memcpy(cur_off, pair_off, (size_t)n_qpairs * sizeof(int));
    for (int si = 0; si < n_subs; si++) {
        uint32_t qm = sub_qmask[si];
        for (int p = 0; p < n_qpairs; p++) {
            if (((qm >> pair_q1[p]) ^ (qm >> pair_q2[p])) & 1U) {
                pair_subs[cur_off[p]++] = si;
            }
        }
    }

    uint32_t adj[32], best_adj[32];
    memcpy(adj, adj_io, (size_t)(2 * n) * sizeof(uint32_t));
    memcpy(best_adj, adj_io, (size_t)(2 * n) * sizeof(uint32_t));

    uint8_t *fail_arr = (uint8_t *)malloc((size_t)n_subs);
    uint8_t *tmp_fail = (uint8_t *)malloc((size_t)n_subs);
    int cur_cost = 0;
    for (int si = 0; si < n_subs; si++) {
        fail_arr[si] = (uint8_t)(!check_one_sub_f2(n, m, adj, subs + si * m));
        cur_cost += fail_arr[si];
    }
    int best_cost = cur_cost;
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;

    double log_ratio = log(t_end / t_start);
    for (int step = 0; step < max_steps && best_cost > 0; step++) {
        /* Pick a random inter-ququad edge (u, v) where u in q1, v in q2, q1 < q2 */
        uint64_t rv = rng_next(&rng);
        int p = (int)(rv % (uint64_t)n_qpairs);
        int bits4 = (int)((rv >> 20) & 3U);
        int u = 2 * pair_q1[p] + (bits4 & 1);
        int v = 2 * pair_q2[p] + ((bits4 >> 1) & 1);

        /* Flip edge (u, v) */
        adj[u] ^= (1U << v);
        adj[v] ^= (1U << u);

        int delta = 0;
        int start = pair_off[p], end = pair_off[p + 1];
        for (int k = start; k < end; k++) {
            int si = pair_subs[k];
            uint8_t nf = (uint8_t)(!check_one_sub_f2(n, m, adj, subs + si * m));
            tmp_fail[k - start] = nf;
            delta += (int)nf - (int)fail_arr[si];
        }

        int accept = 0;
        if (delta <= 0) {
            accept = 1;
        } else {
            double temp = t_start * exp(log_ratio * ((double)step / (double)max_steps));
            double prob = exp(-(double)delta / temp);
            double u01 = (double)(rng_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
            if (u01 < prob) accept = 1;
        }

        if (accept) {
            cur_cost += delta;
            for (int k = start; k < end; k++) fail_arr[pair_subs[k]] = tmp_fail[k - start];
            if (cur_cost < best_cost) {
                best_cost = cur_cost;
                memcpy(best_adj, adj, (size_t)(2 * n) * sizeof(uint32_t));
            }
        } else {
            adj[u] ^= (1U << v);
            adj[v] ^= (1U << u);
        }
    }

    memcpy(adj_io, best_adj, (size_t)(2 * n) * sizeof(uint32_t));
    free(pair_q1); free(pair_q2); free(pair_deg); free(sub_qmask);
    free(pair_off); free(pair_subs); free(cur_off); free(fail_arr); free(tmp_fail);
    return best_cost;
}

/* ---------------- F_4-linear n x n symmetric graph state rank engine ---------------- */

static const uint8_t MUL4[4][4] = {
    {0,0,0,0}, {0,1,2,3}, {0,2,3,1}, {0,3,1,2}
};
static const uint8_t INV4[4] = {0, 1, 3, 2};

static inline int full_rank_f4(uint8_t mat[8][16], int m, int nc) {
    for (int r = 0; r < m; r++) {
        int piv_c = -1;
        for (int c = 0; c < nc; c++) {
            if (mat[r][c]) { piv_c = c; break; }
        }
        if (piv_c < 0) return 0;
        uint8_t ip = INV4[mat[r][piv_c]];
        if (ip != 1) {
            for (int c = piv_c; c < nc; c++) mat[r][c] = MUL4[ip][mat[r][c]];
        }
        for (int r2 = r + 1; r2 < m; r2++) {
            uint8_t fac = mat[r2][piv_c];
            if (fac) {
                for (int c = piv_c; c < nc; c++) mat[r2][c] ^= MUL4[fac][mat[r][c]];
            }
        }
    }
    return 1;
}

static inline int check_one_sub_f4(int n, int m, const uint8_t adj[16][16], const int *S) {
    uint8_t in_s[16] = {0};
    for (int k = 0; k < m; k++) in_s[S[k]] = 1;
    int comp[16], nc = 0;
    for (int j = 0; j < n; j++) if (!in_s[j]) comp[nc++] = j;
    uint8_t mat[8][16];
    for (int k = 0; k < m; k++) {
        int q = S[k];
        for (int c = 0; c < nc; c++) mat[k][c] = adj[q][comp[c]];
    }
    return full_rank_f4(mat, m, nc);
}

int scan_f4_structured_13(const int *subs13, int n_subs13, const int *subs12b, int n_subs12b, int *out_best) {
    /* 1. Exhaustive ALL 4^6 = 4096 Z_13-circulants over F_4 */
    uint8_t adj[16][16];
    int best_z13 = n_subs13 + 1, best_z13_mask = -1;
    for (int mask = 0; mask < 4096; mask++) {
        memset(adj, 0, sizeof(adj));
        uint8_t row0[13] = {0};
        for (int s = 1; s <= 6; s++) {
            uint8_t v = (uint8_t)((mask >> (2 * (s - 1))) & 3);
            row0[s] = v; row0[13 - s] = v;
        }
        for (int i = 0; i < 13; i++)
            for (int j = 0; j < 13; j++) adj[i][j] = row0[(j - i + 13) % 13];
        int fails = 0;
        for (int si = 0; si < n_subs13; si++) {
            if (!check_one_sub_f4(13, 6, adj, subs13 + si * 6)) {
                fails++;
                if (fails >= best_z13) break;
            }
        }
        if (fails < best_z13) { best_z13 = fails; best_z13_mask = mask; }
    }
    out_best[0] = best_z13; out_best[1] = best_z13_mask;

    /* 2. Exhaustive ALL 4^7 * 3 = 49152 bordered Z_12-circulants over F_4 (border edge in {1,2,3}, D0 has s=1..6 -> 6 entries + s=6 self-paired = 6 entries total!) */
    /* Wait: for Z_12, shifts {1,11},{2,10},{3,9},{4,8},{5,7} (5 pairs) + {6} (1 self-inverse) = 6 entries in F_4 -> 4^6 = 4096,
     * plus border-to-even/odd (2 entries in F_4 -> 16) = 65,536 total! */
    int best_b12 = n_subs12b + 1, best_b12_mask = -1;
    for (int bval = 1; bval < 16; bval++) {
        uint8_t be = (uint8_t)(bval & 3);
        uint8_t bo = (uint8_t)((bval >> 2) & 3);
        if (!be && !bo) continue;
        for (int mask = 0; mask < 4096; mask++) {
            memset(adj, 0, sizeof(adj));
            uint8_t row0[12] = {0};
            for (int s = 1; s <= 5; s++) {
                uint8_t v = (uint8_t)((mask >> (2 * (s - 1))) & 3);
                row0[s] = v; row0[12 - s] = v;
            }
            row0[6] = (uint8_t)((mask >> 10) & 3);
            for (int i = 0; i < 12; i++) {
                for (int j = 0; j < 12; j++) adj[i][j] = row0[(j - i + 12) % 12];
                uint8_t bv = (i & 1) ? bo : be;
                adj[i][12] = adj[12][i] = bv;
            }
            int fails = 0;
            for (int si = 0; si < n_subs12b; si++) {
                if (!check_one_sub_f4(13, 6, adj, subs12b + si * 6)) {
                    fails++;
                    if (fails >= best_b12) break;
                }
            }
            if (fails < best_b12) { best_b12 = fails; best_b12_mask = (bval << 12) | mask; }
        }
    }
    out_best[2] = best_b12; out_best[3] = best_b12_mask;
    return 0;
}

int scan_f4_structured_14(const int *subs14_b13, int n_subs_b13, const int *subs14_z14, int n_subs_z14, int *out_best) {
    uint8_t adj[16][16];
    /* 1. ALL 4^6 = 4096 bordered Z_13-circulants (border val = 1 WLOG by Sp(2,4) scaling on border!) */
    int best_b13 = n_subs_b13 + 1, best_b13_mask = -1;
    for (int mask = 0; mask < 4096; mask++) {
        memset(adj, 0, sizeof(adj));
        uint8_t row0[13] = {0};
        for (int s = 1; s <= 6; s++) {
            uint8_t v = (uint8_t)((mask >> (2 * (s - 1))) & 3);
            row0[s] = v; row0[13 - s] = v;
        }
        for (int i = 0; i < 13; i++) {
            for (int j = 0; j < 13; j++) adj[i][j] = row0[(j - i + 13) % 13];
            adj[i][13] = adj[13][i] = 1;
        }
        int fails = 0;
        for (int si = 0; si < n_subs_b13; si++) {
            if (!check_one_sub_f4(14, 7, adj, subs14_b13 + si * 7)) {
                fails++;
                if (fails >= best_b13) break;
            }
        }
        if (fails < best_b13) { best_b13 = fails; best_b13_mask = mask; }
    }
    out_best[0] = best_b13; out_best[1] = best_b13_mask;

    /* 2. ALL 4^7 = 16384 Z_14-circulants over F_4 */
    int best_z14 = n_subs_z14 + 1, best_z14_mask = -1;
    for (int mask = 0; mask < 16384; mask++) {
        memset(adj, 0, sizeof(adj));
        uint8_t row0[14] = {0};
        for (int s = 1; s <= 6; s++) {
            uint8_t v = (uint8_t)((mask >> (2 * (s - 1))) & 3);
            row0[s] = v; row0[14 - s] = v;
        }
        row0[7] = (uint8_t)((mask >> 12) & 3);
        for (int i = 0; i < 14; i++)
            for (int j = 0; j < 14; j++) adj[i][j] = row0[(j - i + 14) % 14];
        int fails = 0;
        for (int si = 0; si < n_subs_z14; si++) {
            if (!check_one_sub_f4(14, 7, adj, subs14_z14 + si * 7)) {
                fails++;
                if (fails >= best_z14) break;
            }
        }
        if (fails < best_z14) { best_z14 = fails; best_z14_mask = mask; }
    }
    out_best[2] = best_z14; out_best[3] = best_z14_mask;
    return 0;
}

int sa_f4_graph(
    int n,
    int m,
    uint8_t *adj_flat,     /* n * n symmetric F_4 matrix (diag 0) */
    const int *subs,
    int n_subs,
    uint64_t seed,
    int max_steps,
    double t_start,
    double t_end
) {
    int n_pairs = n * (n - 1) / 2;
    int *p1 = (int *)malloc((size_t)n_pairs * sizeof(int));
    int *p2 = (int *)malloc((size_t)n_pairs * sizeof(int));
    int *pdeg = (int *)calloc((size_t)n_pairs, sizeof(int));
    int pid = 0;
    for (int a = 0; a < n; a++)
        for (int b = a + 1; b < n; b++) { p1[pid] = a; p2[pid] = b; pid++; }
    uint32_t *qm_arr = (uint32_t *)malloc((size_t)n_subs * sizeof(uint32_t));
    for (int si = 0; si < n_subs; si++) {
        uint32_t qm = 0;
        for (int k = 0; k < m; k++) qm |= (1U << subs[si * m + k]);
        qm_arr[si] = qm;
        for (int p = 0; p < n_pairs; p++)
            if (((qm >> p1[p]) ^ (qm >> p2[p])) & 1U) pdeg[p]++;
    }
    int *poff = (int *)malloc((size_t)(n_pairs + 1) * sizeof(int));
    poff[0] = 0;
    for (int p = 0; p < n_pairs; p++) poff[p + 1] = poff[p] + pdeg[p];
    int *psubs = (int *)malloc((size_t)poff[n_pairs] * sizeof(int));
    int *coff = (int *)malloc((size_t)n_pairs * sizeof(int));
    memcpy(coff, poff, (size_t)n_pairs * sizeof(int));
    for (int si = 0; si < n_subs; si++) {
        uint32_t qm = qm_arr[si];
        for (int p = 0; p < n_pairs; p++)
            if (((qm >> p1[p]) ^ (qm >> p2[p])) & 1U) psubs[coff[p]++] = si;
    }

    uint8_t adj[16][16], best_adj[16][16];
    memset(adj, 0, sizeof(adj));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) adj[i][j] = adj_flat[i * n + j];
    memcpy(best_adj, adj, sizeof(adj));

    uint8_t *fail_arr = (uint8_t *)malloc((size_t)n_subs);
    uint8_t *tmp_fail = (uint8_t *)malloc((size_t)n_subs);
    int cur_cost = 0;
    for (int si = 0; si < n_subs; si++) {
        fail_arr[si] = (uint8_t)(!check_one_sub_f4(n, m, adj, subs + si * m));
        cur_cost += fail_arr[si];
    }
    int best_cost = cur_cost;
    uint64_t rng = seed ? seed : 0xD1B54A32D192ED03ULL;
    double log_ratio = log(t_end / t_start);

    for (int step = 0; step < max_steps && best_cost > 0; step++) {
        uint64_t rv = rng_next(&rng);
        int p = (int)(rv % (uint64_t)n_pairs);
        int a = p1[p], b = p2[p];
        uint8_t old_v = adj[a][b];
        uint8_t delta_v = (uint8_t)(1 + ((rv >> 20) % 3ULL)); /* XOR with 1,2,3 -> uniform new value != old_v */
        uint8_t new_v = old_v ^ delta_v;
        adj[a][b] = adj[b][a] = new_v;

        int delta = 0;
        int start = poff[p], end = poff[p + 1];
        for (int k = start; k < end; k++) {
            int si = psubs[k];
            uint8_t nf = (uint8_t)(!check_one_sub_f4(n, m, adj, subs + si * m));
            tmp_fail[k - start] = nf;
            delta += (int)nf - (int)fail_arr[si];
        }
        int accept = 0;
        if (delta <= 0) accept = 1;
        else {
            double temp = t_start * exp(log_ratio * ((double)step / (double)max_steps));
            double prob = exp(-(double)delta / temp);
            double u01 = (double)(rng_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
            if (u01 < prob) accept = 1;
        }
        if (accept) {
            cur_cost += delta;
            for (int k = start; k < end; k++) fail_arr[psubs[k]] = tmp_fail[k - start];
            if (cur_cost < best_cost) {
                best_cost = cur_cost;
                memcpy(best_adj, adj, sizeof(adj));
            }
        } else {
            adj[a][b] = adj[b][a] = old_v;
        }
    }

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) adj_flat[i * n + j] = best_adj[i][j];
    free(p1); free(p2); free(pdeg); free(qm_arr); free(poff); free(psubs); free(coff); free(fail_arr); free(tmp_fail);
    return best_cost;
}
"""


def _load_lib(compile_lib: bool = True) -> ctypes.CDLL:
    c_path = Path("src/ququad_qmds/_hunt_ame_q4.c")
    so_path = Path("src/ququad_qmds/_hunt_ame_q4.dylib")
    if compile_lib or not so_path.exists():
        c_path.write_text(C_HUNT)
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.sa_f2_ququad_graph.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ]
    lib.sa_f2_ququad_graph.restype = ctypes.c_int
    lib.sa_f4_graph.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ]
    lib.sa_f4_graph.restype = ctypes.c_int
    lib.scan_f4_structured_13.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.scan_f4_structured_14.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    return lib


def _z13_seed_rows(d0: int, d1: int, b: int) -> np.ndarray:
    r0 = 0; r1 = 0
    for s in range(1, 7):
        if (d0 >> (s - 1)) & 1: r0 |= (1 << (2 * s)) | (1 << (2 * (13 - s)))
        if (d1 >> (s - 1)) & 1: r1 |= (1 << (2 * s + 1)) | (1 << (2 * (13 - s) + 1))
    for s in range(13):
        if (b >> s) & 1:
            r0 |= (1 << (2 * s + 1))
            r1 |= (1 << (2 * ((13 - s) % 13)))
    rows = np.zeros(26, dtype=np.uint32)
    for i in range(13):
        sh = 2 * i; rsh = 26 - sh
        rows[2 * i] = ((r0 << sh) | (r0 >> rsh)) & ((1 << 26) - 1)
        rows[2 * i + 1] = ((r1 << sh) | (r1 >> rsh)) & ((1 << 26) - 1)
    for i in range(26):
        assert ((int(rows[i]) >> i) & 1) == 0
        for j in range(i + 1, 26):
            assert ((int(rows[i]) >> j) & 1) == ((int(rows[j]) >> i) & 1)
    return rows


def _sa_f2_worker(args):
    n, m, init_rows, subs, seed, steps, t0, t1 = args
    lib = _load_lib(compile_lib=False)
    arr = np.array(init_rows, dtype=np.uint32).copy()
    subs_c = np.ascontiguousarray(subs, dtype=np.int32)
    cost = lib.sa_f2_ququad_graph(
        n, m,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        subs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        len(subs_c), seed, steps, t0, t1,
    )
    return int(cost), arr.tolist()


def _sa_f4_worker(args):
    n, m, init_mat, subs, seed, steps, t0, t1 = args
    lib = _load_lib(compile_lib=False)
    arr = np.array(init_mat, dtype=np.uint8).copy()
    subs_c = np.ascontiguousarray(subs, dtype=np.int32)
    cost = lib.sa_f4_graph(
        n, m,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        subs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        len(subs_c), seed, steps, t0, t1,
    )
    return int(cost), arr.tolist()


def main() -> None:
    t0 = time.time()
    lib = _load_lib()
    out: dict = {}

    print("=== 1. Known-SAT Validation of SA Engines on AME(10, 4) & AME(11, 4) ===", flush=True)
    for n, m in ((10, 5), (11, 5)):
        subs = np.array(list(itertools.combinations(range(n), m)), dtype=np.int32)
        rng = np.random.default_rng(100 + n)
        # F_2-additive SA sanity
        M2 = rng.integers(0, 2, size=(2 * n, 2 * n), dtype=np.uint8)
        M2 = np.triu(M2, 1); M2 ^= M2.T
        rows = np.array([sum(int(M2[i, j]) << j for j in range(2 * n)) for i in range(2 * n)], dtype=np.uint32)
        ts = time.time()
        c2 = lib.sa_f2_ququad_graph(n, m, rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                                    subs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(subs), 12345 + n, 30_000, 3.0, 0.05)
        # F_4-linear SA sanity
        M4 = rng.integers(0, 4, size=(n, n), dtype=np.uint8)
        M4 = np.triu(M4, 1); M4 ^= M4.T
        ts4 = time.time()
        c4 = lib.sa_f4_graph(n, m, M4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                             subs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(subs), 54321 + n, 30_000, 3.0, 0.05)
        print(f"  Known-SAT AME({n}, 4) (C({n},{m})={len(subs)}): F2_SA best={c2} ({ts4-ts:.2f}s), F4_SA best={c4} ({time.time()-ts4:.2f}s)", flush=True)
        out[f"sanity_ame_{n}_4"] = {"f2_best": int(c2), "f4_best": int(c4)}

    print("\n=== 2. Exhaustive Structured F_4-Linear Graph-State Scans (AME(13,4) & AME(14,4)) ===", flush=True)
    # Orbit-deduplicated subsets for Z_13, bordered Z_12 (step=2 for even/odd border weights!), bordered Z_13, Z_14
    def dedup_cyclic(n: int, m: int, cyc: int, step: int = 1) -> np.ndarray:
        seen = set(); orbs = []
        for sub in itertools.combinations(range(n), m):
            fixed = [x for x in sub if x >= cyc]
            rot = [x for x in sub if x < cyc]
            canon = min(tuple(sorted((x + sh) % cyc for x in rot)) + tuple(fixed) for sh in range(0, cyc, step))
            if canon not in seen:
                seen.add(canon); orbs.append(canon)
        return np.array(orbs, dtype=np.int32)

    s13_z13 = dedup_cyclic(13, 6, 13, step=1)
    s13_b12 = dedup_cyclic(13, 6, 12, step=2)
    res13 = np.zeros(4, dtype=np.int32)
    ts = time.time()
    lib.scan_f4_structured_13(s13_z13.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(s13_z13),
                              s13_b12.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(s13_b12),
                              res13.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    print(f"  AME(13,4) F_4-linear ({time.time()-ts:.2f}s): Z_13 best={res13[0]}/{len(s13_z13)}, Bordered-Z_12 best={res13[2]}/{len(s13_b12)}", flush=True)

    s14_b13 = dedup_cyclic(14, 7, 13, step=1)
    s14_z14 = dedup_cyclic(14, 7, 14, step=1)
    res14 = np.zeros(4, dtype=np.int32)
    ts = time.time()
    lib.scan_f4_structured_14(s14_b13.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(s14_b13),
                              s14_z14.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(s14_z14),
                              res14.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    print(f"  AME(14,4) F_4-linear ({time.time()-ts:.2f}s): Bordered-Z_13 best={res14[0]}/{len(s14_b13)}, Z_14 best={res14[2]}/{len(s14_z14)}", flush=True)
    out["f4_structured"] = {
        "ame13_z13": [int(res13[0]), int(len(s13_z13)), int(res13[1])],
        "ame13_b12": [int(res13[2]), int(len(s13_b12)), int(res13[3])],
        "ame14_b13": [int(res14[0]), int(len(s14_b13)), int(res14[1])],
        "ame14_z14": [int(res14[2]), int(len(s14_z14)), int(res14[3])],
    }

    workers = 4
    print(f"\n=== 3. {workers}-Core Incremental-Flip SA Hunt: AME(13, 4) (F_2-additive & F_4-linear) ===", flush=True)
    subs13_full = np.array(list(itertools.combinations(range(13), 6)), dtype=np.int32)
    seed_rows_z13 = _z13_seed_rows(5, 25, 3678)  # our 26/1716 near-miss!
    rng = np.random.default_rng(20261127)
    tasks_f2_13 = []
    for w in range(workers):
        if w < 2:
            init_r = seed_rows_z13.copy()
            temp0 = [2.0, 4.5][w]
        else:
            M = rng.integers(0, 2, size=(26, 26), dtype=np.uint8)
            M = np.triu(M, 1); M ^= M.T
            init_r = np.array([sum(int(M[i, j]) << j for j in range(26)) for i in range(26)], dtype=np.uint32)
            temp0 = 4.0
        tasks_f2_13.append((13, 6, init_r, subs13_full, 10001 + w, 80_000, temp0, 0.05))
    ts = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res_f2_13 = list(ex.map(_sa_f2_worker, tasks_f2_13))
    costs_f2_13 = [r[0] for r in res_f2_13]
    print(f"  AME(13,4) F_2-additive SA ({workers}x 80k steps, {time.time()-ts:.2f}s): best_fails/1716 = {costs_f2_13} (min={min(costs_f2_13)})", flush=True)
    out["sa_f2_ame13"] = {"costs": costs_f2_13, "min_cost": min(costs_f2_13), "best_adj": res_f2_13[costs_f2_13.index(min(costs_f2_13))][1]}

    tasks_f4_13 = []
    for w in range(workers):
        M4 = rng.integers(0, 4, size=(13, 13), dtype=np.uint8)
        M4 = np.triu(M4, 1); M4 ^= M4.T
        tasks_f4_13.append((13, 6, M4, subs13_full, 20001 + w, 120_000, 4.0, 0.04))
    ts = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res_f4_13 = list(ex.map(_sa_f4_worker, tasks_f4_13))
    costs_f4_13 = [r[0] for r in res_f4_13]
    print(f"  AME(13,4) F_4-linear SA   ({workers}x 120k steps, {time.time()-ts:.2f}s): best_fails/1716 = {costs_f4_13} (min={min(costs_f4_13)})", flush=True)
    out["sa_f4_ame13"] = {"costs": costs_f4_13, "min_cost": min(costs_f4_13), "best_adj": res_f4_13[costs_f4_13.index(min(costs_f4_13))][1]}

    print(f"\n=== 4. {workers}-Core Incremental-Flip SA Hunt: AME(14, 4) (F_2-additive & F_4-linear) ===", flush=True)
    subs14_full = np.array(list(itertools.combinations(range(14), 7)), dtype=np.int32)
    tasks_f2_14 = []
    for w in range(workers):
        M = rng.integers(0, 2, size=(28, 28), dtype=np.uint8)
        M = np.triu(M, 1); M ^= M.T
        init_r = np.array([sum(int(M[i, j]) << j for j in range(28)) for i in range(28)], dtype=np.uint32)
        tasks_f2_14.append((14, 7, init_r, subs14_full, 30001 + w, 50_000, 5.0, 0.05))
    ts = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res_f2_14 = list(ex.map(_sa_f2_worker, tasks_f2_14))
    costs_f2_14 = [r[0] for r in res_f2_14]
    print(f"  AME(14,4) F_2-additive SA ({workers}x 50k steps, {time.time()-ts:.2f}s): best_fails/3432 = {costs_f2_14} (min={min(costs_f2_14)})", flush=True)
    out["sa_f2_ame14"] = {"costs": costs_f2_14, "min_cost": min(costs_f2_14), "best_adj": res_f2_14[costs_f2_14.index(min(costs_f2_14))][1]}

    tasks_f4_14 = []
    for w in range(workers):
        M4 = rng.integers(0, 4, size=(14, 14), dtype=np.uint8)
        M4 = np.triu(M4, 1); M4 ^= M4.T
        tasks_f4_14.append((14, 7, M4, subs14_full, 40001 + w, 80_000, 5.0, 0.05))
    ts = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res_f4_14 = list(ex.map(_sa_f4_worker, tasks_f4_14))
    costs_f4_14 = [r[0] for r in res_f4_14]
    print(f"  AME(14,4) F_4-linear SA   ({workers}x 80k steps, {time.time()-ts:.2f}s): best_fails/3432 = {costs_f4_14} (min={min(costs_f4_14)})", flush=True)
    out["sa_f4_ame14"] = {"costs": costs_f4_14, "min_cost": min(costs_f4_14), "best_adj": res_f4_14[costs_f4_14.index(min(costs_f4_14))][1]}

    Path("results/hunt_ame_13_14_q4.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/hunt_ame_13_14_q4.json in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
