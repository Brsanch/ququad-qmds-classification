/* Exact bitset d-clique zero-sum dual-basis enumerator for odd-length F_4-linear
 * self-dual ququad AME states [[2d - 1, 0, d]]_4 (d in {5, 6, 7}).
 *
 * v2 Optimizations (100% mathematically equivalent to v1, zero heuristics):
 *   1. Incremental cand-bitset filtering at EVERY depth >= 2:
 *      When adding sel[depth - 1] = v_new, filter ALL remaining bits x in cand ONCE
 *      against all new triples (sel[a], v_new, x) (9 F_4 combinations, wt >= d-3 / max(d-3,3))
 *      and new equal-scalar quadruples (sel[a], sel[b], v_new, x) (wt >= max(d-4, 4)).
 *      Eliminates failing candidates from the ENTIRE subtree instead of re-testing at leaves.
 *   2. Exact 2-level stabilizer symmetry breaking:
 *      - Depth 0: i0 in reps(H), cand0 keeps j > i0 with orbit_min_H[j] >= i0.
 *      - Depth 1: For each rep i0, Stab_H(i0) acts on cand0; i1 in reps(Stab_H(i0)),
 *        and cand1 keeps j > i1 with stab_orbit_min[r][j] >= i1.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_G0 4096
#define MAX_W_N 4096
#define NW 64
#define MAX_D 8

typedef struct {
    int d;
    int g0_size;
    int N;
    int cw_id[MAX_W_N];
    int8_t wt_tab[MAX_G0];
    uint16_t mul2[MAX_G0];
    uint16_t mul3[MAX_G0];
    int16_t w_idx_of_id[MAX_G0];
    uint64_t adj[MAX_W_N][NW];

    /* Exact z_w = 2 line-collinearity pruning (activated when max_line_cap > 0, i.e. 4 for d = 7):
     * w_line[v][q] in 0..4 is the PG(1, 4) line index of codeword v on ququad q in 0..t-1.
     * line_mask[q][l] is the bitset of all v with w_line[v][q] == l. */
    int t;
    int max_line_cap;
    int8_t w_line[MAX_W_N][8];
    uint64_t line_mask[8][5][NW];

    int64_t nodes_visited;
    int64_t cliques_zerosum;
    int64_t full_valid;
    int n_sols;
    int max_out_sols;
    int stop_at_max;
    int32_t *out_sols;
} AmeF4Ctx;

static inline int bs_popcnt(const uint64_t *a, int nw) {
    int c = 0;
    for (int w = 0; w < nw; w++) c += __builtin_popcountll(a[w]);
    return c;
}

static inline int bs_test(const uint64_t *a, int idx) {
    return (int)((a[idx >> 6] >> (idx & 63)) & 1ULL);
}

static int check_full_rec(
    const AmeF4Ctx *ctx,
    const int *ids,
    int pos,
    int cur_id,
    int c0,
    int c1,
    int c2,
    int c3
) {
    int d = ctx->d;
    if (pos == d - 1) {
        int mm = c0;
        if (c1 > mm) mm = c1;
        if (c2 > mm) mm = c2;
        if (c3 > mm) mm = c3;
        if (mm < d) {
            if (ctx->wt_tab[cur_id] < mm) return 0;
        }
        return 1;
    }
    int id_p = ids[pos];
    if (!check_full_rec(ctx, ids, pos + 1, cur_id, c0 + 1, c1, c2, c3)) return 0;
    if (!check_full_rec(ctx, ids, pos + 1, cur_id ^ id_p, c0, c1 + 1, c2, c3)) return 0;
    if (!check_full_rec(ctx, ids, pos + 1, cur_id ^ ctx->mul2[id_p], c0, c1, c2 + 1, c3)) return 0;
    if (!check_full_rec(ctx, ids, pos + 1, cur_id ^ ctx->mul3[id_p], c0, c1, c2, c3 + 1)) return 0;
    return 1;
}

static int check_full_dtuple(const AmeF4Ctx *ctx, const int *sel) {
    int ids[MAX_D];
    for (int k = 0; k < ctx->d - 1; k++) ids[k] = ctx->cw_id[sel[k]];
    return check_full_rec(ctx, ids, 0, 0, 1, 0, 0, 0);
}

/* Filter cand_in -> cand_out keeping only vertices x > v_new that:
 *   1. are adjacent to v_new (pairwise bound already in adj[v_new])
 *   2. satisfy ALL new triples (sel[a], v_new, x) for a = 0..depth-1 (9 combos each)
 *   3. if depth >= 2, satisfy ALL new equal-scalar quads (sel[a], sel[b], v_new, x)
 * Returns popcount of cand_out.
 */
static int filter_cand_incremental(
    const AmeF4Ctx *ctx,
    const int *sel,
    int depth,        /* number of elements ALREADY in sel BEFORE v_new (so v_new is at sel[depth]) */
    int v_new,
    const uint64_t *cand_in,
    uint64_t *cand_out,
    int nw
) {
    int d = ctx->d;
    int min_wt3 = d - 3;
    int min_wt3_eq = (min_wt3 > 3) ? min_wt3 : 3;
    int min_wt4_eq = (d - 4 > 4) ? (d - 4) : 4;
    const int8_t *wt = ctx->wt_tab;
    const uint16_t *m2 = ctx->mul2;
    const uint16_t *m3 = ctx->mul3;

    int id_v = ctx->cw_id[v_new];
    int v2 = m2[id_v];
    int v3 = m3[id_v];

    /* Precompute pair XORs p1[a] = sel[a]^v, p2[a] = sel[a]^w*v, p3[a] = sel[a]^w^2*v */
    int p1[MAX_D], p2[MAX_D], p3[MAX_D];
    for (int a = 0; a < depth; a++) {
        int ida = ctx->cw_id[sel[a]];
        p1[a] = ida ^ id_v;
        p2[a] = ida ^ v2;
        p3[a] = ida ^ v3;
    }

    /* Precompute triple equal-scalar XORs q3[k] = sel[a] ^ sel[b] ^ v */
    int q3[28];
    int n_q3 = 0;
    if (depth >= 2) {
        for (int a = 0; a < depth; a++) {
            int pa = p1[a];
            for (int b = a + 1; b < depth; b++) {
                q3[n_q3++] = pa ^ ctx->cw_id[sel[b]];
            }
        }
    }

    int w_start = v_new >> 6;
    for (int w = 0; w < w_start; w++) cand_out[w] = 0;

    int pop = 0;
    for (int w = w_start; w < nw; w++) {
        uint64_t bits = cand_in[w] & ctx->adj[v_new][w];
        if (!bits) {
            cand_out[w] = 0;
            continue;
        }
        if (depth == 0) {
            cand_out[w] = bits;
            pop += __builtin_popcountll(bits);
            continue;
        }
        uint64_t kept = 0;
        while (bits) {
            int b = __builtin_ctzll(bits);
            uint64_t bit = 1ULL << b;
            bits ^= bit;
            int x = (w << 6) + b;
            int idx = ctx->cw_id[x];
            int x2 = m2[idx];
            int x3 = m3[idx];
            int ok = 1;
            for (int a = 0; a < depth; a++) {
                int pa1 = p1[a];
                if (wt[pa1 ^ idx] < min_wt3_eq ||
                    wt[pa1 ^ x2] < min_wt3 ||
                    wt[pa1 ^ x3] < min_wt3) {
                    ok = 0;
                    break;
                }
                int pa2 = p2[a];
                if (wt[pa2 ^ idx] < min_wt3 ||
                    wt[pa2 ^ x2] < min_wt3 ||
                    wt[pa2 ^ x3] < min_wt3) {
                    ok = 0;
                    break;
                }
                int pa3 = p3[a];
                if (wt[pa3 ^ idx] < min_wt3 ||
                    wt[pa3 ^ x2] < min_wt3 ||
                    wt[pa3 ^ x3] < min_wt3) {
                    ok = 0;
                    break;
                }
            }
            if (ok && n_q3 > 0) {
                for (int k = 0; k < n_q3; k++) {
                    if (wt[q3[k] ^ idx] < min_wt4_eq) {
                        ok = 0;
                        break;
                    }
                }
            }
            if (ok) {
                kept |= bit;
                pop++;
            }
        }
        cand_out[w] = kept;
    }
    return pop;
}

/* Check ONLY the final pair (v1, v2) against each other + sel[0..d-3] (since both v1, v2
 * already passed all triples/quads against sel[0..d-3] via incremental cand filtering!).
 * Remaining unchecked triples are (sel[a], v1, v2) and quads (sel[a], sel[b], v1, v2)! */
static inline int check_final_pair(const AmeF4Ctx *ctx, const int *sel, int depth_prev, int id1, int id2) {
    int d = ctx->d;
    int min_wt3 = d - 3;
    int min_wt3_eq = (min_wt3 > 3) ? min_wt3 : 3;
    int min_wt4_eq = (d - 4 > 4) ? (d - 4) : 4;
    const int8_t *wt = ctx->wt_tab;
    const uint16_t *m2 = ctx->mul2;
    const uint16_t *m3 = ctx->mul3;

    int x12_1 = id1 ^ id2;
    int x12_2 = id1 ^ m2[id2];
    int x12_3 = id1 ^ m3[id2];
    int m2_id1 = m2[id1], m3_id1 = m3[id1];
    int x21_1 = m2_id1 ^ id2;
    int x21_2 = m2_id1 ^ m2[id2];
    int x21_3 = m2_id1 ^ m3[id2];
    int x31_1 = m3_id1 ^ id2;
    int x31_2 = m3_id1 ^ m2[id2];
    int x31_3 = m3_id1 ^ m3[id2];

    for (int a = 0; a < depth_prev; a++) {
        int ida = ctx->cw_id[sel[a]];
        if (wt[ida ^ x12_1] < min_wt3_eq) return 0;
        if (wt[ida ^ x12_2] < min_wt3) return 0;
        if (wt[ida ^ x12_3] < min_wt3) return 0;
        if (wt[ida ^ x21_1] < min_wt3) return 0;
        if (wt[ida ^ x21_2] < min_wt3) return 0;
        if (wt[ida ^ x21_3] < min_wt3) return 0;
        if (wt[ida ^ x31_1] < min_wt3) return 0;
        if (wt[ida ^ x31_2] < min_wt3) return 0;
        if (wt[ida ^ x31_3] < min_wt3) return 0;
    }
    for (int a = 0; a < depth_prev; a++) {
        int ax = ctx->cw_id[sel[a]] ^ x12_1;
        for (int b = a + 1; b < depth_prev; b++) {
            if (wt[ax ^ ctx->cw_id[sel[b]]] < min_wt4_eq) return 0;
        }
    }
    return 1;
}

static void dfs(
    AmeF4Ctx *ctx,
    int depth,
    int sel[MAX_D],
    int cur_sum,
    const uint64_t *cand,
    int nw,
    int line_cnt[8][5]
) {
    int d = ctx->d;
    int t = ctx->t;
    int cap = ctx->max_line_cap;
    int need_rem = d - depth;

    /* Fast path at depth == d - 2: both v1 and v2 are already in cand (passing all sel[0..d-3] filters)! */
    if (depth == d - 2) {
        if (ctx->stop_at_max && ctx->n_sols >= ctx->max_out_sols) return;
        for (int w = 0; w < nw; w++) {
            uint64_t bits = cand[w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= bits - 1;
                int v1 = (w << 6) + b;
                int id1 = ctx->cw_id[v1];
                int id2 = cur_sum ^ id1;
                int v2 = ctx->w_idx_of_id[id2];
                if (v2 <= v1) continue;
                if (!bs_test(cand, v2)) continue;
                if (!bs_test(ctx->adj[v1], v2)) continue;
                if (cap > 0) {
                    int bad_l = 0;
                    for (int q = 0; q < t; q++) {
                        int l1 = ctx->w_line[v1][q];
                        int l2 = ctx->w_line[v2][q];
                        if (l1 == l2) {
                            if (line_cnt[q][l1] + 2 > cap) { bad_l = 1; break; }
                        } else {
                            if (line_cnt[q][l1] + 1 > cap || line_cnt[q][l2] + 1 > cap) { bad_l = 1; break; }
                        }
                    }
                    if (bad_l) continue;
                }
                ctx->nodes_visited++;
                if (!check_final_pair(ctx, sel, d - 2, id1, id2)) continue;
                sel[d - 2] = v1;
                sel[d - 1] = v2;
                ctx->cliques_zerosum++;
                if (check_full_dtuple(ctx, sel)) {
                    ctx->full_valid++;
                    if (ctx->n_sols >= ctx->max_out_sols) {
                        if (ctx->stop_at_max) return;
                        fprintf(stderr, "FATAL: ame_odd_f4_c out_sols overflow (>%d)\n", ctx->max_out_sols);
                        abort();
                    }
                    for (int k = 0; k < d; k++) ctx->out_sols[ctx->n_sols * d + k] = sel[k];
                    ctx->n_sols++;
                    if (ctx->stop_at_max && ctx->n_sols >= ctx->max_out_sols) return;
                }
            }
        }
        return;
    }

    uint64_t next_cand[NW];
    for (int w = 0; w < nw; w++) {
        if (ctx->stop_at_max && ctx->n_sols >= ctx->max_out_sols) return;
        uint64_t bits = cand[w];
        while (bits) {
            int b = __builtin_ctzll(bits);
            bits &= bits - 1;
            int v = (w << 6) + b;
            ctx->nodes_visited++;
            int pop = filter_cand_incremental(ctx, sel, depth, v, cand, next_cand, nw);
            if (pop < need_rem - 1) continue;

            if (cap > 0) {
                int pruned = 0;
                for (int q = 0; q < t; q++) {
                    int l = ctx->w_line[v][q];
                    line_cnt[q][l]++;
                    if (line_cnt[q][l] == cap) {
                        /* Clear all remaining vertices sharing line l on ququad q! */
                        const uint64_t *lm = ctx->line_mask[q][l];
                        int ws = v >> 6;
                        for (int k = ws; k < nw; k++) next_cand[k] &= ~lm[k];
                        pruned = 1;
                    }
                }
                if (pruned) {
                    pop = bs_popcnt(next_cand, nw);
                }
                if (pop >= need_rem - 1) {
                    sel[depth] = v;
                    dfs(ctx, depth + 1, sel, cur_sum ^ ctx->cw_id[v], next_cand, nw, line_cnt);
                }
                for (int q = 0; q < t; q++) {
                    line_cnt[q][ctx->w_line[v][q]]--;
                }
            } else {
                sel[depth] = v;
                dfs(ctx, depth + 1, sel, cur_sum ^ ctx->cw_id[v], next_cand, nw, line_cnt);
            }
        }
    }
}

void ame_odd_f4_solve_class_v2(
    int d,
    int g0_size,
    int n_w,
    const int32_t *in_cw_id,
    const int8_t *in_wt_tab,
    const uint16_t *in_mul2,
    const uint16_t *in_mul3,
    const int8_t *in_w_line,            /* n_w * (d-1), values in 0..4 */
    int max_line_cap,                   /* 4 for d=7 (exact z_w=2 bound), 0 to disable */
    const int32_t *orbit_reps,
    int n_reps,
    const int32_t *orbit_min_w,
    const int32_t *stab_orbit_min_flat,
    int64_t *out_stats,
    int32_t *out_sols,
    int max_out_sols,
    int stop_at_max
) {
    if (d < 4 || d > MAX_D || g0_size <= 0 || g0_size > MAX_G0 || n_w < 0 || n_w > MAX_W_N) {
        fprintf(stderr, "FATAL: ame_odd_f4_c bounds check failed\n");
        abort();
    }
    AmeF4Ctx *ctx = (AmeF4Ctx *)calloc(1, sizeof(AmeF4Ctx));
    if (!ctx) abort();
    ctx->d = d;
    ctx->t = d - 1;
    ctx->max_line_cap = max_line_cap;
    ctx->g0_size = g0_size;
    ctx->N = n_w;
    ctx->max_out_sols = max_out_sols;
    ctx->stop_at_max = stop_at_max;
    ctx->out_sols = out_sols;
    memcpy(ctx->cw_id, in_cw_id, (size_t)n_w * sizeof(int32_t));
    memcpy(ctx->wt_tab, in_wt_tab, (size_t)g0_size);
    memcpy(ctx->mul2, in_mul2, (size_t)g0_size * sizeof(uint16_t));
    memcpy(ctx->mul3, in_mul3, (size_t)g0_size * sizeof(uint16_t));

    if (max_line_cap > 0) {
        int t = ctx->t;
        for (int i = 0; i < n_w; i++) {
            for (int q = 0; q < t; q++) {
                int l = in_w_line[i * t + q];
                ctx->w_line[i][q] = (int8_t)l;
                ctx->line_mask[q][l][i >> 6] |= (1ULL << (i & 63));
            }
        }
    }

    for (int i = 0; i < g0_size; i++) ctx->w_idx_of_id[i] = -1;
    for (int i = 0; i < n_w; i++) ctx->w_idx_of_id[ctx->cw_id[i]] = (int16_t)i;

    int min_wt2 = d - 2;
    int nw = (n_w + 63) >> 6;
    if (nw > NW) abort();

    for (int i = 0; i < n_w; i++) {
        int idi = ctx->cw_id[i];
        for (int j = i + 1; j < n_w; j++) {
            int idj = ctx->cw_id[j];
            if (ctx->wt_tab[idi ^ idj] >= min_wt2 &&
                ctx->wt_tab[idi ^ ctx->mul2[idj]] >= min_wt2 &&
                ctx->wt_tab[idi ^ ctx->mul3[idj]] >= min_wt2) {
                ctx->adj[i][j >> 6] |= (1ULL << (j & 63));
            }
        }
    }

    int sel[MAX_D];
    int line_cnt[8][5];
    uint64_t cand0[NW], cand1[NW], next_cand[NW];

    for (int r = 0; r < n_reps; r++) {
        if (ctx->stop_at_max && ctx->n_sols >= ctx->max_out_sols) break;
        int i0 = orbit_reps[r];
        memset(cand0, 0, sizeof(cand0));
        int pop0 = 0;
        for (int j = i0 + 1; j < n_w; j++) {
            if (orbit_min_w[j] >= i0 && bs_test(ctx->adj[i0], j)) {
                cand0[j >> 6] |= (1ULL << (j & 63));
                pop0++;
            }
        }
        if (pop0 < d - 1) continue;
        sel[0] = i0;
        memset(line_cnt, 0, sizeof(line_cnt));
        if (max_line_cap > 0) {
            for (int q = 0; q < ctx->t; q++) line_cnt[q][ctx->w_line[i0][q]] = 1;
        }

        const int32_t *smin = stab_orbit_min_flat + (size_t)r * (size_t)n_w;
        for (int i1 = i0 + 1; i1 < n_w; i1++) {
            if (ctx->stop_at_max && ctx->n_sols >= ctx->max_out_sols) break;
            if (!bs_test(cand0, i1)) continue;
            if (smin[i1] != i1) continue;

            memset(cand1, 0, sizeof(cand1));
            for (int j = i1 + 1; j < n_w; j++) {
                if (bs_test(cand0, j) && smin[j] >= i1) {
                    cand1[j >> 6] |= (1ULL << (j & 63));
                }
            }
            ctx->nodes_visited++;
            int pop1 = filter_cand_incremental(ctx, sel, 1, i1, cand1, next_cand, nw);
            if (pop1 >= d - 2) {
                sel[1] = i1;
                if (max_line_cap > 0) {
                    for (int q = 0; q < ctx->t; q++) line_cnt[q][ctx->w_line[i1][q]]++;
                }
                dfs(ctx, 2, sel, ctx->cw_id[i0] ^ ctx->cw_id[i1], next_cand, nw, line_cnt);
                if (max_line_cap > 0) {
                    for (int q = 0; q < ctx->t; q++) line_cnt[q][ctx->w_line[i1][q]]--;
                }
            }
        }
    }

    out_stats[0] = ctx->nodes_visited;
    out_stats[1] = ctx->cliques_zerosum;
    out_stats[2] = ctx->full_valid;
    out_stats[3] = ctx->n_sols;
    free(ctx);
}
