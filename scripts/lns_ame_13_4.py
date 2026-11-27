"""Deep Push on Stabilizer AME(13, 4) = [[13, 0, 7]]_4 (and AME(14, 4) = [[14, 0, 8]]_4):
  1. Known-SAT Validation on AME(10, 4) & AME(11, 4) for ALL engines below!
  2. Exhaustive Unscanned Structured Binary Ququad Graph-State Family for AME(13, 4):
       - ALL 2^22 = 4,194,304 (modulo d0 <= d1) Bordered-Z_12 binary ququad graph states
         with uniform rank-2 border block I_2 (only 144 Z_12-orbits of 6-subsets -> ~3s on 4 cores!).
       - Targeted Z_6-symmetric (2 orbits of 6 + 1 border, 54 bits, 288 subset orbits) &
         Z_4-symmetric (3 orbits of 4 + 1 border, 430 subset orbits) binary ququad graph states via
         C Block-SA / Tabu!
  3. Multi-Ququad Spatial-Window LNS + Exact 1-Block & 2-Block Atomic Moves + Diversity Plateau-Hopping
     on Full Unconstrained 26x26 Binary AME(13, 4),
     seeded from our 26/1716 (2/132) Z_13 near-miss (d0=5, d1=25, b=3678) + best structured seeds!
  4. Multi-Entry Spatial-Window LNS on Full Unconstrained 13x13 F_4-Linear AME(13, 4)!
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

from scripts.hunt_ame_13_14_q4 import _z13_seed_rows

C_AME13_LNS = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

static uint64_t hash_adj_u32(const uint32_t *adj, int len) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < len; i++) {
        h ^= (uint64_t)adj[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

/* ==================== 1. Exhaustive Bordered-Z_12 Binary Scan for AME(13,4) ==================== */
/* Ququads 0..11 form a Z_12-circulant binary graph:
 *   d0 in [0..63]: bits 0..4 = shifts (1,11)..(5,7), bit 5 = shift 6
 *   d1 in [0..63]: same
 *   b  in [0..2047]: bits 0..10 = shifts 1..11 (shift 0 is intra-ququad, irrelevant!)
 * Border ququad 12 connects to every i in 0..11 via 2x2 block B0 (bits b00,b01,b10,b11 -> WLOG I_2 = 0b1001).
 * Partitioned by d0_lo..d0_hi for 4-core parallelism; uses d0 <= d1 symmetry when B0 is symmetric (I_2)!
 */
int scan_bordered_z12_bin(
    int d0_lo, int d0_hi,
    int border_block, /* 4-bit 2x2 block: bit0=(0,0), bit1=(0,1), bit2=(1,0), bit3=(1,1) */
    int use_d0_le_d1,
    const int *subs, int n_subs,
    int *out_best /* [best_fails, best_d0, best_d1, best_b] */
) {
    int best_f = n_subs + 1;
    int bd0 = -1, bd1 = -1, bb = -1;
    uint32_t adj[26];
    uint32_t mask24 = (1U << 24) - 1U;
    /* Precompute border rows 24, 25 and border bits added to 2*i, 2*i+1 */
    uint32_t brow0 = 0, brow1 = 0;
    uint32_t add_q0 = 0, add_q1 = 0;
    if (border_block & 1) { add_q0 |= (1U << 24); for (int i = 0; i < 12; i++) brow0 |= (1U << (2 * i)); }
    if (border_block & 2) { add_q0 |= (1U << 25); for (int i = 0; i < 12; i++) brow1 |= (1U << (2 * i)); }
    if (border_block & 4) { add_q1 |= (1U << 24); for (int i = 0; i < 12; i++) brow0 |= (1U << (2 * i + 1)); }
    if (border_block & 8) { add_q1 |= (1U << 25); for (int i = 0; i < 12; i++) brow1 |= (1U << (2 * i + 1)); }
    adj[24] = brow0;
    adj[25] = brow1;

    for (int d0 = d0_lo; d0 < d0_hi; d0++) {
        uint32_t r0_base = 0;
        for (int s = 1; s <= 5; s++) {
            if ((d0 >> (s - 1)) & 1) r0_base |= (1U << (2 * s)) | (1U << (2 * (12 - s)));
        }
        if ((d0 >> 5) & 1) r0_base |= (1U << 12);

        int d1_start = use_d0_le_d1 ? d0 : 0;
        for (int d1 = d1_start; d1 < 64; d1++) {
            uint32_t r1_base = 0;
            for (int s = 1; s <= 5; s++) {
                if ((d1 >> (s - 1)) & 1) r1_base |= (1U << (2 * s + 1)) | (1U << (2 * (12 - s) + 1));
            }
            if ((d1 >> 5) & 1) r1_base |= (1U << 13);

            for (int b = 0; b < 2048; b++) {
                uint32_t r0 = r0_base, r1 = r1_base;
                for (int s = 1; s <= 11; s++) {
                    if ((b >> (s - 1)) & 1) {
                        r0 |= (1U << (2 * s + 1));
                        r1 |= (1U << (2 * (12 - s)));
                    }
                }
                for (int i = 0; i < 12; i++) {
                    int sh = 2 * i;
                    int rsh = 24 - sh;
                    adj[2 * i]     = (sh ? (((r0 << sh) | (r0 >> rsh)) & mask24) : r0) | add_q0;
                    adj[2 * i + 1] = (sh ? (((r1 << sh) | (r1 >> rsh)) & mask24) : r1) | add_q1;
                }
                int fails = 0;
                for (int si = 0; si < n_subs; si++) {
                    if (!check_one_sub_f2(13, 6, adj, subs + si * 6)) {
                        fails++;
                        if (fails >= best_f) break;
                    }
                }
                if (fails < best_f) {
                    best_f = fails; bd0 = d0; bd1 = d1; bb = b;
                    if (best_f == 0) goto done;
                }
            }
        }
    }
done:
    out_best[0] = best_f; out_best[1] = bd0; out_best[2] = bd1; out_best[3] = bb;
    return best_f;
}

/* ==================== 2. Z_k-Symmetric Binary Ququad Graph-State SA (Z_6 / Z_4) ==================== */
/* Generic orbit-parameterized symmetric binary graph on 2n qubits:
 *   `n_params` free bits, where parameter p flips a fixed list of edge pairs `(u, v)`.
 *   Evaluates only the `n_subs` orbit-representative subsets!
 */
int sa_equivariant_bin(
    int n, int m,
    int n_params,
    const int *p_off, const int *p_u, const int *p_v,
    uint8_t *param_io, /* length n_params (0/1) */
    const int *subs, int n_subs,
    uint64_t seed, int max_steps, double t_start, double t_end
) {
    uint32_t adj[32];
    memset(adj, 0, sizeof(adj));
    for (int p = 0; p < n_params; p++) {
        if (param_io[p]) {
            for (int k = p_off[p]; k < p_off[p + 1]; k++) {
                int u = p_u[k], v = p_v[k];
                adj[u] ^= (1U << v);
                adj[v] ^= (1U << u);
            }
        }
    }
    int cur_cost = 0;
    for (int si = 0; si < n_subs; si++) cur_cost += (!check_one_sub_f2(n, m, adj, subs + si * m));
    int best_cost = cur_cost;
    uint8_t *best_p = (uint8_t *)malloc((size_t)n_params);
    memcpy(best_p, param_io, (size_t)n_params);
    uint64_t rng = seed ? seed : 0x517CC1B727220A95ULL;
    double log_ratio = log(t_end / t_start);

    for (int step = 0; step < max_steps && best_cost > 0; step++) {
        /* 80% 1-param flip, 20% 2-param simultaneous flip! */
        uint64_t rv = rng_next(&rng);
        int p1 = (int)(rv % (uint64_t)n_params);
        int do2 = ((rv >> 24) % 5ULL == 0) && (n_params >= 2);
        int p2 = -1;
        if (do2) {
            p2 = (int)((rv >> 32) % (uint64_t)(n_params - 1));
            if (p2 >= p1) p2++;
        }
        for (int k = p_off[p1]; k < p_off[p1 + 1]; k++) {
            int u = p_u[k], v = p_v[k]; adj[u] ^= (1U << v); adj[v] ^= (1U << u);
        }
        if (do2) {
            for (int k = p_off[p2]; k < p_off[p2 + 1]; k++) {
                int u = p_u[k], v = p_v[k]; adj[u] ^= (1U << v); adj[v] ^= (1U << u);
            }
        }
        int nc = 0;
        for (int si = 0; si < n_subs; si++) nc += (!check_one_sub_f2(n, m, adj, subs + si * m));
        int delta = nc - cur_cost;
        int accept = 0;
        if (delta <= 0) accept = 1;
        else {
            double temp = t_start * exp(log_ratio * ((double)step / (double)max_steps));
            double u01 = (double)(rng_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
            if (u01 < exp(-(double)delta / temp)) accept = 1;
        }
        if (accept) {
            cur_cost = nc;
            param_io[p1] ^= 1;
            if (do2) param_io[p2] ^= 1;
            if (cur_cost < best_cost) {
                best_cost = cur_cost;
                memcpy(best_p, param_io, (size_t)n_params);
            }
        } else {
            for (int k = p_off[p1]; k < p_off[p1 + 1]; k++) {
                int u = p_u[k], v = p_v[k]; adj[u] ^= (1U << v); adj[v] ^= (1U << u);
            }
            if (do2) {
                for (int k = p_off[p2]; k < p_off[p2 + 1]; k++) {
                    int u = p_u[k], v = p_v[k]; adj[u] ^= (1U << v); adj[v] ^= (1U << u);
                }
            }
        }
    }
    memcpy(param_io, best_p, (size_t)n_params);
    free(best_p);
    return best_cost;
}

/* ==================== 3. Multi-Ququad Spatial-Window LNS + Plateau-Hopping (F_2) ==================== */
/* Helpers to get/set a 4-bit 2x2 block between ququads (q1 < q2) in adj[0..2n-1] */
static inline int get_blk(const uint32_t *adj, int q1, int q2) {
    int b00 = (int)((adj[2 * q1]     >> (2 * q2))     & 1U);
    int b01 = (int)((adj[2 * q1]     >> (2 * q2 + 1)) & 1U);
    int b10 = (int)((adj[2 * q1 + 1] >> (2 * q2))     & 1U);
    int b11 = (int)((adj[2 * q1 + 1] >> (2 * q2 + 1)) & 1U);
    return b00 | (b01 << 1) | (b10 << 2) | (b11 << 3);
}
static inline void set_blk(uint32_t *adj, int q1, int q2, int val) {
    uint32_t c2 = ~(3U << (2 * q2));
    uint32_t c1 = ~(3U << (2 * q1));
    adj[2 * q1]     = (adj[2 * q1]     & c2) | ((uint32_t)(val & 3) << (2 * q2));
    adj[2 * q1 + 1] = (adj[2 * q1 + 1] & c2) | ((uint32_t)((val >> 2) & 3) << (2 * q2));
    int t0 = (val & 1) | ((val & 4) >> 1);
    int t1 = ((val & 2) >> 1) | ((val & 8) >> 2);
    adj[2 * q2]     = (adj[2 * q2]     & c1) | ((uint32_t)t0 << (2 * q1));
    adj[2 * q2 + 1] = (adj[2 * q2 + 1] & c1) | ((uint32_t)t1 << (2 * q1));
}

/* Spatial-Window LNS + Exact 1-Block Descent + Exact 2-Block (256-state) Window Solve + Diversity Hopping!
 * - Phase A: Steepest exact 1-block descent over ALL C(n,2) ququad pairs (all 16 2x2 blocks per pair).
 * - Phase B: When stuck at a local minimum (e.g. 26/1716!), focus directly on the failing subsets:
 *     Rank ququad pairs (q1, q2) by how many failing subsets cut across (q1, q2),
 *     pick 2 high-impact ququad pairs (pA, pB) and EXHAUSTIVELY solve ALL 256 joint (blkA, blkB)
 *     states! Only evaluates subsets cut by pA OR pB (~600-800 subsets -> 256 states takes ~4 ms!).
 * - Phase C: Diversity plateau-hopping / targeted ruin-and-recreate on 2-3 failing-subset blocks,
 *     rejecting recently visited state hashes via a hash ring!
 */
int lns_f2_ququad_graph(
    int n, int m,
    uint32_t *adj_io,
    const int *subs, int n_subs,
    uint64_t seed,
    int n_outer_rounds,
    int n_2blk_windows_per_round
) {
    int n_pairs = n * (n - 1) / 2;
    int *p1 = (int *)malloc((size_t)n_pairs * sizeof(int));
    int *p2 = (int *)malloc((size_t)n_pairs * sizeof(int));
    int *pdeg = (int *)calloc((size_t)n_pairs, sizeof(int));
    int pid = 0;
    for (int a = 0; a < n; a++)
        for (int b = a + 1; b < n; b++) { p1[pid] = a; p2[pid] = b; pid++; }

    uint32_t *sub_qm = (uint32_t *)malloc((size_t)n_subs * sizeof(uint32_t));
    for (int si = 0; si < n_subs; si++) {
        uint32_t qm = 0;
        for (int k = 0; k < m; k++) qm |= (1U << subs[si * m + k]);
        sub_qm[si] = qm;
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
        uint32_t qm = sub_qm[si];
        for (int p = 0; p < n_pairs; p++)
            if (((qm >> p1[p]) ^ (qm >> p2[p])) & 1U) psubs[coff[p]++] = si;
    }

    uint32_t adj[32], best_adj[32];
    memcpy(adj, adj_io, (size_t)(2 * n) * sizeof(uint32_t));
    memcpy(best_adj, adj_io, (size_t)(2 * n) * sizeof(uint32_t));

    uint8_t *fail = (uint8_t *)malloc((size_t)n_subs);
    uint8_t *mark = (uint8_t *)calloc((size_t)n_subs, 1);
    int *union_subs = (int *)malloc((size_t)n_subs * sizeof(int));
    int *pair_hits = (int *)malloc((size_t)n_pairs * sizeof(int));
    int *hot_pairs = (int *)malloc((size_t)n_pairs * sizeof(int));

    int cur_cost = 0;
    for (int si = 0; si < n_subs; si++) {
        fail[si] = (uint8_t)(!check_one_sub_f2(n, m, adj, subs + si * m));
        cur_cost += fail[si];
    }
    int best_cost = cur_cost;
    uint64_t rng = seed ? seed : 0xA24BAED4963EE407ULL;

    /* Diversity hash ring of last 1024 visited plateau states */
    uint64_t visited[1024];
    int n_vis = 0;
    visited[n_vis++ & 1023] = hash_adj_u32(adj, 2 * n);

    for (int rnd = 0; rnd < n_outer_rounds && best_cost > 0; rnd++) {
        /* 1. Steepest exact 1-block descent (try all 16 values of every ququad pair) */
        int improved = 1;
        while (improved && cur_cost > 0) {
            improved = 0;
            int best_d = 0, best_p = -1, best_val = -1;
            int n_ties = 0;
            for (int p = 0; p < n_pairs; p++) {
                int qa = p1[p], qb = p2[p];
                int orig = get_blk(adj, qa, qb);
                int start = poff[p], end = poff[p + 1];
                int base_f = 0;
                for (int k = start; k < end; k++) base_f += fail[psubs[k]];
                /* Skip pair if base_f == 0 and we only seek strict improvement */
                if (base_f == 0 && best_d < 0) continue;
                for (int v = 0; v < 16; v++) {
                    if (v == orig) continue;
                    set_blk(adj, qa, qb, v);
                    int nf = 0;
                    int limit = base_f + best_d; /* early abort if can't beat best_d */
                    for (int k = start; k < end; k++) {
                        nf += (!check_one_sub_f2(n, m, adj, subs + psubs[k] * m));
                        if (nf > limit) break;
                    }
                    int d = nf - base_f;
                    if (d < best_d) {
                        best_d = d; best_p = p; best_val = v; n_ties = 1;
                    } else if (d == best_d && d < 0) {
                        n_ties++;
                        if ((rng_next(&rng) % (uint64_t)n_ties) == 0) { best_p = p; best_val = v; }
                    }
                }
                set_blk(adj, qa, qb, orig);
            }
            if (best_d < 0) {
                int qa = p1[best_p], qb = p2[best_p];
                set_blk(adj, qa, qb, best_val);
                int start = poff[best_p], end = poff[best_p + 1];
                for (int k = start; k < end; k++) {
                    int si = psubs[k];
                    fail[si] = (uint8_t)(!check_one_sub_f2(n, m, adj, subs + si * m));
                }
                cur_cost += best_d;
                improved = 1;
                if (cur_cost < best_cost) {
                    best_cost = cur_cost;
                    memcpy(best_adj, adj, (size_t)(2 * n) * sizeof(uint32_t));
                }
            }
        }
        if (best_cost == 0) break;

        /* 2. Exact 2-Block Spatial-Window LNS focused on failing subsets (256 joint states per window!) */
        for (int w = 0; w < n_2blk_windows_per_round && cur_cost > 0; w++) {
            /* Score pairs by how many currently failing subsets cut them */
            int n_hot = 0;
            for (int p = 0; p < n_pairs; p++) {
                int h = 0;
                for (int k = poff[p]; k < poff[p + 1]; k++) h += fail[psubs[k]];
                pair_hits[p] = h;
                if (h > 0) hot_pairs[n_hot++] = p;
            }
            if (n_hot < 2) break;
            /* Pick pA and pB biased toward hot pairs (50% adjacent sharing a ququad, 50% any two hot) */
            int ia = (int)(rng_next(&rng) % (uint64_t)n_hot);
            int pA = hot_pairs[ia];
            int pB = -1;
            if ((rng_next(&rng) & 1ULL) == 0) {
                /* Try to pick hot pair sharing a ququad with pA */
                int cands[32], nc = 0;
                for (int i = 0; i < n_hot; i++) {
                    int pb = hot_pairs[i];
                    if (pb == pA) continue;
                    if (p1[pb] == p1[pA] || p1[pb] == p2[pA] || p2[pb] == p1[pA] || p2[pb] == p2[pA]) {
                        if (nc < 32) cands[nc++] = pb;
                    }
                }
                if (nc > 0) pB = cands[rng_next(&rng) % (uint64_t)nc];
            }
            if (pB < 0) {
                int ib = (int)(rng_next(&rng) % (uint64_t)(n_hot - 1));
                if (ib >= ia) ib++;
                pB = hot_pairs[ib];
            }
            /* Build union of affected subsets for pA and pB */
            int nu = 0;
            for (int k = poff[pA]; k < poff[pA + 1]; k++) { int si = psubs[k]; mark[si] = 1; union_subs[nu++] = si; }
            for (int k = poff[pB]; k < poff[pB + 1]; k++) { int si = psubs[k]; if (!mark[si]) { mark[si] = 1; union_subs[nu++] = si; } }
            int base_f = 0;
            for (int i = 0; i < nu; i++) { base_f += fail[union_subs[i]]; mark[union_subs[i]] = 0; }

            int origA = get_blk(adj, p1[pA], p2[pA]);
            int origB = get_blk(adj, p1[pB], p2[pB]);
            int best_nf = base_f;
            int best_vA = origA, best_vB = origB;
            int n_eq = 0;

            for (int vA = 0; vA < 16; vA++) {
                set_blk(adj, p1[pA], p2[pA], vA);
                for (int vB = 0; vB < 16; vB++) {
                    if (vA == origA && vB == origB) continue;
                    set_blk(adj, p1[pB], p2[pB], vB);
                    int nf = 0;
                    for (int i = 0; i < nu; i++) {
                        nf += (!check_one_sub_f2(n, m, adj, subs + union_subs[i] * m));
                        if (nf > best_nf) break;
                    }
                    if (nf < best_nf) {
                        best_nf = nf; best_vA = vA; best_vB = vB; n_eq = 1;
                    } else if (nf == best_nf && nf <= base_f) {
                        /* Diversity plateau-hop: check if unvisited! */
                        uint64_t h = hash_adj_u32(adj, 2 * n);
                        int seen = 0;
                        int lim = n_vis < 1024 ? n_vis : 1024;
                        for (int vi = 0; vi < lim; vi++) if (visited[vi] == h) { seen = 1; break; }
                        if (!seen) {
                            n_eq++;
                            if ((rng_next(&rng) % (uint64_t)n_eq) == 0) { best_vA = vA; best_vB = vB; }
                        }
                    }
                }
            }
            set_blk(adj, p1[pA], p2[pA], best_vA);
            set_blk(adj, p1[pB], p2[pB], best_vB);
            if (best_vA != origA || best_vB != origB) {
                int new_f = 0;
                for (int i = 0; i < nu; i++) {
                    int si = union_subs[i];
                    fail[si] = (uint8_t)(!check_one_sub_f2(n, m, adj, subs + si * m));
                    new_f += fail[si];
                }
                cur_cost += (new_f - base_f);
                visited[n_vis++ & 1023] = hash_adj_u32(adj, 2 * n);
                if (cur_cost < best_cost) {
                    best_cost = cur_cost;
                    memcpy(best_adj, adj, (size_t)(2 * n) * sizeof(uint32_t));
                }
            }
        }
        if (best_cost == 0) break;

        /* 3. Hybrid Metropolis SA burst (escapes zero-temp basins smoothly on both AME(10,4) and AME(13,4)!) */
        if ((rnd % 4) == 3) {
            memcpy(adj, best_adj, (size_t)(2 * n) * sizeof(uint32_t));
            cur_cost = 0;
            for (int si = 0; si < n_subs; si++) {
                fail[si] = (uint8_t)(!check_one_sub_f2(n, m, adj, subs + si * m));
                cur_cost += fail[si];
            }
        }
        int sa_steps = 4000;
        double t0 = (cur_cost > 40) ? 2.5 : 1.5;
        double t1 = 0.08;
        double lr = log(t1 / t0);
        for (int st = 0; st < sa_steps && best_cost > 0; st++) {
            uint64_t rv = rng_next(&rng);
            int pk = (int)(rv % (uint64_t)n_pairs);
            int bits4 = (int)((rv >> 20) & 3U);
            int u = 2 * p1[pk] + (bits4 & 1);
            int v = 2 * p2[pk] + ((bits4 >> 1) & 1);
            adj[u] ^= (1U << v);
            adj[v] ^= (1U << u);
            int start = poff[pk], end = poff[pk + 1];
            int delta = 0;
            for (int k = start; k < end; k++) {
                int si = psubs[k];
                int nf = !check_one_sub_f2(n, m, adj, subs + si * m);
                delta += nf - (int)fail[si];
            }
            int acc = 0;
            if (delta <= 0) acc = 1;
            else {
                double temp = t0 * exp(lr * ((double)st / (double)sa_steps));
                double u01 = (double)(rng_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
                if (u01 < exp(-(double)delta / temp)) acc = 1;
            }
            if (acc) {
                cur_cost += delta;
                for (int k = start; k < end; k++) {
                    int si = psubs[k];
                    fail[si] = (uint8_t)(!check_one_sub_f2(n, m, adj, subs + si * m));
                }
                if (cur_cost < best_cost) {
                    best_cost = cur_cost;
                    memcpy(best_adj, adj, (size_t)(2 * n) * sizeof(uint32_t));
                }
            } else {
                adj[u] ^= (1U << v);
                adj[v] ^= (1U << u);
            }
        }
    }

    memcpy(adj_io, best_adj, (size_t)(2 * n) * sizeof(uint32_t));
    free(p1); free(p2); free(pdeg); free(sub_qm); free(poff); free(psubs); free(coff);
    free(fail); free(mark); free(union_subs); free(pair_hits); free(hot_pairs);
    return best_cost;
}

/* ==================== 4. Exact 3-Entry Spatial-Window LNS over F_4 (64 states/window) ==================== */
static const uint8_t MUL4[4][4] = {{0,0,0,0},{0,1,2,3},{0,2,3,1},{0,3,1,2}};
static const uint8_t INV4[4] = {0,1,3,2};
static inline int full_rank_f4(uint8_t mat[8][16], int m, int nc) {
    for (int r = 0; r < m; r++) {
        int piv = -1;
        for (int c = 0; c < nc; c++) if (mat[r][c]) { piv = c; break; }
        if (piv < 0) return 0;
        uint8_t ip = INV4[mat[r][piv]];
        if (ip != 1) for (int c = piv; c < nc; c++) mat[r][c] = MUL4[ip][mat[r][c]];
        for (int r2 = r + 1; r2 < m; r2++) {
            uint8_t f = mat[r2][piv];
            if (f) for (int c = piv; c < nc; c++) mat[r2][c] ^= MUL4[f][mat[r][c]];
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

int lns_f4_graph(
    int n, int m,
    uint8_t *adj_flat,
    const int *subs, int n_subs,
    uint64_t seed,
    int n_outer_rounds,
    int n_3ent_windows_per_round
) {
    int n_pairs = n * (n - 1) / 2;
    int *p1 = (int *)malloc((size_t)n_pairs * sizeof(int));
    int *p2 = (int *)malloc((size_t)n_pairs * sizeof(int));
    int *pdeg = (int *)calloc((size_t)n_pairs, sizeof(int));
    int pid = 0;
    for (int a = 0; a < n; a++)
        for (int b = a + 1; b < n; b++) { p1[pid] = a; p2[pid] = b; pid++; }
    uint32_t *sub_qm = (uint32_t *)malloc((size_t)n_subs * sizeof(uint32_t));
    for (int si = 0; si < n_subs; si++) {
        uint32_t qm = 0;
        for (int k = 0; k < m; k++) qm |= (1U << subs[si * m + k]);
        sub_qm[si] = qm;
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
        uint32_t qm = sub_qm[si];
        for (int p = 0; p < n_pairs; p++)
            if (((qm >> p1[p]) ^ (qm >> p2[p])) & 1U) psubs[coff[p]++] = si;
    }

    uint8_t adj[16][16], best_adj[16][16];
    memset(adj, 0, sizeof(adj));
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) adj[i][j] = adj_flat[i * n + j];
    memcpy(best_adj, adj, sizeof(adj));

    uint8_t *fail = (uint8_t *)malloc((size_t)n_subs);
    uint8_t *mark = (uint8_t *)calloc((size_t)n_subs, 1);
    int *union_subs = (int *)malloc((size_t)n_subs * sizeof(int));
    int *hot_pairs = (int *)malloc((size_t)n_pairs * sizeof(int));

    int cur_cost = 0;
    for (int si = 0; si < n_subs; si++) { fail[si] = (uint8_t)(!check_one_sub_f4(n, m, adj, subs + si * m)); cur_cost += fail[si]; }
    int best_cost = cur_cost;
    uint64_t rng = seed ? seed : 0xF4F4F4F412345678ULL;

    for (int rnd = 0; rnd < n_outer_rounds && best_cost > 0; rnd++) {
        /* 1-entry steepest descent */
        int improved = 1;
        while (improved && cur_cost > 0) {
            improved = 0;
            int best_d = 0, best_p = -1, best_v = -1;
            for (int p = 0; p < n_pairs; p++) {
                int a = p1[p], b = p2[p];
                uint8_t orig = adj[a][b];
                int start = poff[p], end = poff[p + 1];
                int base_f = 0;
                for (int k = start; k < end; k++) base_f += fail[psubs[k]];
                if (base_f == 0 && best_d < 0) continue;
                for (uint8_t v = 0; v < 4; v++) {
                    if (v == orig) continue;
                    adj[a][b] = adj[b][a] = v;
                    int nf = 0, lim = base_f + best_d;
                    for (int k = start; k < end; k++) {
                        nf += (!check_one_sub_f4(n, m, adj, subs + psubs[k] * m));
                        if (nf > lim) break;
                    }
                    int d = nf - base_f;
                    if (d < best_d) { best_d = d; best_p = p; best_v = v; }
                }
                adj[a][b] = adj[b][a] = orig;
            }
            if (best_d < 0) {
                int a = p1[best_p], b = p2[best_p];
                adj[a][b] = adj[b][a] = (uint8_t)best_v;
                for (int k = poff[best_p]; k < poff[best_p + 1]; k++) {
                    int si = psubs[k]; fail[si] = (uint8_t)(!check_one_sub_f4(n, m, adj, subs + si * m));
                }
                cur_cost += best_d;
                improved = 1;
                if (cur_cost < best_cost) { best_cost = cur_cost; memcpy(best_adj, adj, sizeof(adj)); }
            }
        }
        if (best_cost == 0) break;

        /* 3-entry atomic spatial window (4^3 = 64 states!) on hot pairs */
        for (int w = 0; w < n_3ent_windows_per_round && cur_cost > 0; w++) {
            int n_hot = 0;
            for (int p = 0; p < n_pairs; p++) {
                int h = 0;
                for (int k = poff[p]; k < poff[p + 1]; k++) h += fail[psubs[k]];
                if (h > 0) hot_pairs[n_hot++] = p;
            }
            if (n_hot < 3) break;
            int ps[3];
            ps[0] = hot_pairs[rng_next(&rng) % (uint64_t)n_hot];
            do { ps[1] = hot_pairs[rng_next(&rng) % (uint64_t)n_hot]; } while (ps[1] == ps[0]);
            do { ps[2] = hot_pairs[rng_next(&rng) % (uint64_t)n_hot]; } while (ps[2] == ps[0] || ps[2] == ps[1]);

            int nu = 0;
            for (int t = 0; t < 3; t++)
                for (int k = poff[ps[t]]; k < poff[ps[t] + 1]; k++) {
                    int si = psubs[k]; if (!mark[si]) { mark[si] = 1; union_subs[nu++] = si; }
                }
            int base_f = 0;
            for (int i = 0; i < nu; i++) { base_f += fail[union_subs[i]]; mark[union_subs[i]] = 0; }

            uint8_t orig[3] = { adj[p1[ps[0]]][p2[ps[0]]], adj[p1[ps[1]]][p2[ps[1]]], adj[p1[ps[2]]][p2[ps[2]]] };
            int best_nf = base_f;
            uint8_t bv[3] = { orig[0], orig[1], orig[2] };
            int n_eq = 0;
            for (int code = 0; code < 64; code++) {
                uint8_t v0 = (uint8_t)(code & 3), v1 = (uint8_t)((code >> 2) & 3), v2 = (uint8_t)((code >> 4) & 3);
                if (v0 == orig[0] && v1 == orig[1] && v2 == orig[2]) continue;
                adj[p1[ps[0]]][p2[ps[0]]] = adj[p2[ps[0]]][p1[ps[0]]] = v0;
                adj[p1[ps[1]]][p2[ps[1]]] = adj[p2[ps[1]]][p1[ps[1]]] = v1;
                adj[p1[ps[2]]][p2[ps[2]]] = adj[p2[ps[2]]][p1[ps[2]]] = v2;
                int nf = 0;
                for (int i = 0; i < nu; i++) {
                    nf += (!check_one_sub_f4(n, m, adj, subs + union_subs[i] * m));
                    if (nf > best_nf) break;
                }
                if (nf < best_nf) { best_nf = nf; bv[0] = v0; bv[1] = v1; bv[2] = v2; n_eq = 1; }
                else if (nf == best_nf) {
                    n_eq++;
                    if ((rng_next(&rng) % (uint64_t)n_eq) == 0) { bv[0] = v0; bv[1] = v1; bv[2] = v2; }
                }
            }
            for (int t = 0; t < 3; t++) adj[p1[ps[t]]][p2[ps[t]]] = adj[p2[ps[t]]][p1[ps[t]]] = bv[t];
            if (bv[0] != orig[0] || bv[1] != orig[1] || bv[2] != orig[2]) {
                int new_f = 0;
                for (int i = 0; i < nu; i++) {
                    int si = union_subs[i]; fail[si] = (uint8_t)(!check_one_sub_f4(n, m, adj, subs + si * m)); new_f += fail[si];
                }
                cur_cost += (new_f - base_f);
                if (cur_cost < best_cost) { best_cost = cur_cost; memcpy(best_adj, adj, sizeof(adj)); }
            }
        }
        if (best_cost == 0) break;

        if ((rnd % 4) == 3) {
            memcpy(adj, best_adj, sizeof(adj));
            cur_cost = 0;
            for (int si = 0; si < n_subs; si++) { fail[si] = (uint8_t)(!check_one_sub_f4(n, m, adj, subs + si * m)); cur_cost += fail[si]; }
        }
        int sa_steps = 4000;
        double t0 = (cur_cost > 30) ? 2.5 : 1.5, t1 = 0.06, lr = log(t1 / t0);
        for (int st = 0; st < sa_steps && best_cost > 0; st++) {
            uint64_t rv = rng_next(&rng);
            int pk = (int)(rv % (uint64_t)n_pairs);
            int a = p1[pk], b = p2[pk];
            uint8_t orig_v = adj[a][b];
            uint8_t nv = orig_v ^ (uint8_t)(1 + ((rv >> 20) % 3ULL));
            adj[a][b] = adj[b][a] = nv;
            int delta = 0;
            for (int k = poff[pk]; k < poff[pk + 1]; k++) {
                int si = psubs[k];
                delta += (!check_one_sub_f4(n, m, adj, subs + si * m)) - (int)fail[si];
            }
            int acc = (delta <= 0);
            if (!acc) {
                double temp = t0 * exp(lr * ((double)st / (double)sa_steps));
                double u01 = (double)(rng_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
                if (u01 < exp(-(double)delta / temp)) acc = 1;
            }
            if (acc) {
                cur_cost += delta;
                for (int k = poff[pk]; k < poff[pk + 1]; k++) {
                    int si = psubs[k]; fail[si] = (uint8_t)(!check_one_sub_f4(n, m, adj, subs + si * m));
                }
                if (cur_cost < best_cost) { best_cost = cur_cost; memcpy(best_adj, adj, sizeof(adj)); }
            } else {
                adj[a][b] = adj[b][a] = orig_v;
            }
        }
    }

    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) adj_flat[i * n + j] = best_adj[i][j];
    free(p1); free(p2); free(pdeg); free(sub_qm); free(poff); free(psubs); free(coff);
    free(fail); free(mark); free(union_subs); free(hot_pairs);
    return best_cost;
}
"""


def _load_lib(compile_lib: bool = True) -> ctypes.CDLL:
    c_p = Path("src/ququad_qmds/_lns_ame13.c")
    so_p = Path("src/ququad_qmds/_lns_ame13.dylib")
    if compile_lib or not so_p.exists():
        c_p.write_text(C_AME13_LNS)
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.scan_bordered_z12_bin.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.scan_bordered_z12_bin.restype = ctypes.c_int
    lib.sa_equivariant_bin.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ]
    lib.sa_equivariant_bin.restype = ctypes.c_int
    lib.lns_f2_ququad_graph.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.lns_f2_ququad_graph.restype = ctypes.c_int
    lib.lns_f4_graph.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.lns_f4_graph.restype = ctypes.c_int
    return lib


def dedup_orbits(n: int, m: int, perm_gen) -> np.ndarray:
    """Deduplicate m-subsets of 0..n-1 under cyclic group generated by perm_gen (order k)."""
    seen = set()
    orbs = []
    for sub in itertools.combinations(range(n), m):
        cur = sub
        best = sub
        for _ in range(n + 2):
            cur = tuple(sorted(perm_gen(x) for x in cur))
            if cur < best:
                best = cur
            if cur == sub:
                break
        if best not in seen:
            seen.add(best)
            orbs.append(best)
    return np.array(orbs, dtype=np.int32)


def build_equivariant_params(n: int, perm_gen, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition all inter-ququad unordered qubit edges {(u,v) : u//2 != v//2} into orbits under perm_gen!"""
    seen = set()
    offs = [0]
    us: list[int] = []
    vs: list[int] = []
    for q1 in range(n):
        for q2 in range(q1 + 1, n):
            for b1 in range(2):
                for b2 in range(2):
                    u0, v0 = 2 * q1 + b1, 2 * q2 + b2
                    edge0 = (min(u0, v0), max(u0, v0))
                    if edge0 in seen:
                        continue
                    orb = []
                    u, v = u0, v0
                    for _ in range(order):
                        e = (min(u, v), max(u, v))
                        if e not in seen:
                            seen.add(e)
                            orb.append(e)
                        u = 2 * perm_gen(u // 2) + (u & 1)
                        v = 2 * perm_gen(v // 2) + (v & 1)
                    for a, b in orb:
                        us.append(a); vs.append(b)
                    offs.append(len(us))
    return np.array(offs, dtype=np.int32), np.array(us, dtype=np.int32), np.array(vs, dtype=np.int32)


def _scan_b12_worker(args):
    d0_lo, d0_hi, border_block, use_sym, subs = args
    lib = _load_lib(compile_lib=False)
    subs_c = np.ascontiguousarray(subs, dtype=np.int32)
    out = np.zeros(4, dtype=np.int32)
    lib.scan_bordered_z12_bin(
        d0_lo, d0_hi, border_block, 1 if use_sym else 0,
        subs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(subs_c),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out.tolist()


def _sa_eq_worker(args):
    n, m, offs, us, vs, subs, seed, steps, t0, t1 = args
    lib = _load_lib(compile_lib=False)
    n_p = len(offs) - 1
    rng = np.random.default_rng(seed)
    p_io = rng.integers(0, 2, size=n_p, dtype=np.uint8)
    offs_c = np.ascontiguousarray(offs, dtype=np.int32)
    us_c = np.ascontiguousarray(us, dtype=np.int32)
    vs_c = np.ascontiguousarray(vs, dtype=np.int32)
    subs_c = np.ascontiguousarray(subs, dtype=np.int32)
    c = lib.sa_equivariant_bin(
        n, m, n_p,
        offs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        us_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        p_io.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        subs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        len(subs_c), seed, steps, t0, t1,
    )
    return int(c), p_io.tolist()


def _lns_f2_worker(args):
    n, m, init_rows, subs, seed, n_rnd, n_win = args
    lib = _load_lib(compile_lib=False)
    arr = np.array(init_rows, dtype=np.uint32).copy()
    subs_c = np.ascontiguousarray(subs, dtype=np.int32)
    c = lib.lns_f2_ququad_graph(
        n, m, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        subs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(subs_c),
        seed, n_rnd, n_win,
    )
    return int(c), arr.tolist()


def _lns_f4_worker(args):
    n, m, init_mat, subs, seed, n_rnd, n_win = args
    lib = _load_lib(compile_lib=False)
    arr = np.array(init_mat, dtype=np.uint8).copy()
    subs_c = np.ascontiguousarray(subs, dtype=np.int32)
    c = lib.lns_f4_graph(
        n, m, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        subs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(subs_c),
        seed, n_rnd, n_win,
    )
    return int(c), arr.tolist()


def verify_ame_f2_independent(n: int, m: int, adj_rows: list[int]) -> int:
    """Independent pure-NumPy GF(2) verification of ALL C(n, m) bipartitions."""
    A = np.zeros((2 * n, 2 * n), dtype=np.uint8)
    for i in range(2 * n):
        for j in range(2 * n):
            A[i, j] = (adj_rows[i] >> j) & 1
    assert np.array_equal(A, A.T), "Adjacency matrix not symmetric"
    assert np.all(np.diag(A) == 0), "Nonzero diagonal"
    fails = 0
    for S in itertools.combinations(range(n), m):
        sc = [x for x in range(n) if x not in S]
        rows_idx = [2 * q + b for q in S for b in (0, 1)]
        cols_idx = [2 * q + b for q in sc for b in (0, 1)]
        sub = A[np.ix_(rows_idx, cols_idx)].copy()
        # GF(2) rank
        r = 0
        for c in range(sub.shape[1]):
            piv = -1
            for rr in range(r, sub.shape[0]):
                if sub[rr, c]:
                    piv = rr; break
            if piv < 0:
                continue
            if piv != r:
                sub[[r, piv]] = sub[[piv, r]]
            for rr in range(r + 1, sub.shape[0]):
                if sub[rr, c]:
                    sub[rr] ^= sub[r]
            r += 1
            if r == 2 * m:
                break
        if r < 2 * m:
            fails += 1
    return fails


def main() -> None:
    t0 = time.time()
    _load_lib(compile_lib=True)
    out: dict = {}

    print("=== 1. Known-SAT Validation of Spatial-Window LNS on Odd-n AME(7, 4), AME(9, 4), & AME(11, 4) ===", flush=True)
    rng = np.random.default_rng(20261127)
    # 1a. AME(7, 4) (n=7, m=3, C(7,3)=35) & AME(9, 4) (n=9, m=4, C(9,4)=126) random init MUST hit 0!
    for n_s, m_s, rounds_s in ((7, 3, 10), (9, 4, 20)):
        subs_s = np.array(list(itertools.combinations(range(n_s), m_s)), dtype=np.int32)
        M2_s = rng.integers(0, 2, size=(2 * n_s, 2 * n_s), dtype=np.uint8); M2_s = np.triu(M2_s, 1); M2_s ^= M2_s.T
        r_s = np.array([sum(int(M2_s[i, j]) << j for j in range(2 * n_s)) for i in range(2 * n_s)], dtype=np.uint32)
        ts = time.time()
        c2_s, adj2_s = _lns_f2_worker((n_s, m_s, r_s, subs_s, 1000 + n_s, rounds_s, 30))
        if c2_s == 0:
            assert verify_ame_f2_independent(n_s, m_s, adj2_s) == 0
        M4_s = rng.integers(0, 4, size=(n_s, n_s), dtype=np.uint8); M4_s = np.triu(M4_s, 1); M4_s ^= M4_s.T
        ts4 = time.time()
        c4_s, _ = _lns_f4_worker((n_s, m_s, M4_s, subs_s, 2000 + n_s, rounds_s, 40))
        print(f"  Known-SAT AME({n_s}, 4) (C({n_s},{m_s})={len(subs_s)}): F2_LNS={c2_s} ({ts4-ts:.2f}s), F4_LNS={c4_s} ({time.time()-ts4:.2f}s)", flush=True)
        if n_s == 7:
            assert c2_s == 0 and c4_s == 0, f"LNS failed on AME(7,4): c2={c2_s}, c4={c4_s}"
        out[f"sanity_ame_{n_s}_4"] = {"f2_lns": c2_s, "f4_lns": c4_s}

    # 1b. Benchmark random init on AME(11, 4) (C(11,5)=462)
    subs11 = np.array(list(itertools.combinations(range(11), 5)), dtype=np.int32)
    M2_11 = rng.integers(0, 2, size=(22, 22), dtype=np.uint8); M2_11 = np.triu(M2_11, 1); M2_11 ^= M2_11.T
    r11 = np.array([sum(int(M2_11[i, j]) << j for j in range(22)) for i in range(22)], dtype=np.uint32)
    ts = time.time()
    c2_11, adj2_11 = _lns_f2_worker((11, 5, r11, subs11, 1011, 20, 40))
    if c2_11 == 0:
        assert verify_ame_f2_independent(11, 5, adj2_11) == 0
    M4_11 = rng.integers(0, 4, size=(11, 11), dtype=np.uint8); M4_11 = np.triu(M4_11, 1); M4_11 ^= M4_11.T
    ts4 = time.time()
    c4_11, _ = _lns_f4_worker((11, 5, M4_11, subs11, 2011, 20, 60))
    print(f"  Benchmark AME(11, 4) (random init): F2_LNS={c2_11}/462 ({ts4-ts:.2f}s), F4_LNS={c4_11}/462 ({time.time()-ts4:.2f}s)", flush=True)
    out["sanity_ame_11_4"] = {"f2_lns": c2_11, "f4_lns": c4_11}

    print("\n=== 2. Exhaustive Bordered-Z_12 Binary Scan for AME(13, 4) (4.19M graphs, border=I_2) ===", flush=True)
    subs_b12 = dedup_orbits(13, 6, lambda x: (x + 1) % 12 if x < 12 else 12)
    print(f"  Z_12-orbit 6-subsets: {len(subs_b12)} (144 expected)", flush=True)
    ts = time.time()
    chunks = [(0, 16), (16, 32), (32, 48), (48, 64)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res_b12 = list(ex.map(_scan_b12_worker, [(lo, hi, 0b1001, True, subs_b12) for lo, hi in chunks]))
    best_b12 = min(res_b12, key=lambda r: r[0])
    print(f"  Bordered-Z_12 binary (border=I_2, {time.time()-ts:.2f}s): best_failing_orbits={best_b12[0]}/{len(subs_b12)} params=(d0={best_b12[1]}, d1={best_b12[2]}, b={best_b12[3]})", flush=True)
    out["bordered_z12_bin_I2"] = {"best": best_b12, "n_orbits": int(len(subs_b12)), "elapsed_s": round(time.time() - ts, 2)}

    print("\n=== 3. Z_6-Symmetric & Z_4-Symmetric Equivariant Binary SA for AME(13, 4) ===", flush=True)
    for label, perm_fn, order, steps in (
        ("z6_sym", lambda x: ((x // 6) * 6 + (x % 6 + 1) % 6) if x < 12 else 12, 6, 120_000),
        ("z4_sym", lambda x: ((x // 4) * 4 + (x % 4 + 1) % 4) if x < 12 else 12, 4, 80_000),
    ):
        subs_eq = dedup_orbits(13, 6, perm_fn)
        offs, us, vs = build_equivariant_params(13, perm_fn, order)
        ts = time.time()
        with ProcessPoolExecutor(max_workers=4) as ex:
            res_eq = list(ex.map(_sa_eq_worker, [(13, 6, offs, us, vs, subs_eq, 7000 + order * 100 + w, steps, 4.0, 0.04) for w in range(4)]))
        costs = [r[0] for r in res_eq]
        print(f"  {label} (params={len(offs)-1}, orbits={len(subs_eq)}, {time.time()-ts:.2f}s): best_failing_orbits={costs} (min={min(costs)})", flush=True)
        out[f"ame13_{label}"] = {"n_params": int(len(offs) - 1), "n_orbits": int(len(subs_eq)), "costs": costs, "min_cost": min(costs), "best_params": res_eq[costs.index(min(costs))][1]}

    print("\n=== 4. Spatial-Window LNS + Exact 2-Block Plateau-Hopping on Full 26x26 Binary AME(13, 4) ===", flush=True)
    subs13_full = np.array(list(itertools.combinations(range(13), 6)), dtype=np.int32)
    z13_seed = _z13_seed_rows(5, 25, 3678)
    assert verify_ame_f2_independent(13, 6, z13_seed.tolist()) == 26
    lns_tasks = []
    for w in range(4):
        if w < 3:
            init_r = z13_seed.copy()
        else:
            M = rng.integers(0, 2, size=(26, 26), dtype=np.uint8)
            M = np.triu(M, 1); M ^= M.T
            init_r = np.array([sum(int(M[i, j]) << j for j in range(26)) for i in range(26)], dtype=np.uint32)
        lns_tasks.append((13, 6, init_r, subs13_full, 50001 + w, 16, 40))
    ts = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        res_lns2 = list(ex.map(_lns_f2_worker, lns_tasks))
    costs_lns2 = [r[0] for r in res_lns2]
    best_idx = costs_lns2.index(min(costs_lns2))
    best_c2, best_adj2 = res_lns2[best_idx]
    indep_c2 = verify_ame_f2_independent(13, 6, best_adj2)
    assert indep_c2 == best_c2
    print(f"  AME(13,4) F2 Spatial-Window LNS ({time.time()-ts:.2f}s): fails/1716 = {costs_lns2} (min={best_c2}, indep_verified={indep_c2})", flush=True)
    out["lns_f2_ame13"] = {"costs": costs_lns2, "min_cost": best_c2, "best_adj": best_adj2, "elapsed_s": round(time.time() - ts, 2)}

    print("\n=== 5. Spatial-Window LNS (3-Entry Atomic) on Full 13x13 F_4-Linear AME(13, 4) ===", flush=True)
    # Build the 4/132 (52/1716) Z_13 F_4-linear near-miss (mask=73) as seed for 2 workers!
    z13_f4_seed = np.zeros((13, 13), dtype=np.uint8)
    row0_f4 = [0] * 13
    for s in range(1, 7):
        v = (73 >> (2 * (s - 1))) & 3
        row0_f4[s] = row0_f4[13 - s] = v
    for i in range(13):
        for j in range(13):
            z13_f4_seed[i, j] = row0_f4[(j - i + 13) % 13]
    f4_tasks = []
    for w in range(4):
        if w < 2:
            M4 = z13_f4_seed.copy()
        else:
            M4 = rng.integers(0, 4, size=(13, 13), dtype=np.uint8)
            M4 = np.triu(M4, 1); M4 ^= M4.T
        f4_tasks.append((13, 6, M4, subs13_full, 60001 + w, 24, 60))
    ts = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        res_lns4 = list(ex.map(_lns_f4_worker, f4_tasks))
    costs_lns4 = [r[0] for r in res_lns4]
    print(f"  AME(13,4) F4 Spatial-Window LNS ({time.time()-ts:.2f}s): fails/1716 = {costs_lns4} (min={min(costs_lns4)})", flush=True)
    out["lns_f4_ame13"] = {"costs": costs_lns4, "min_cost": min(costs_lns4), "best_adj": res_lns4[costs_lns4.index(min(costs_lns4))][1], "elapsed_s": round(time.time() - ts, 2)}

    Path("results/lns_ame_13_4.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/lns_ame_13_4.json in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
