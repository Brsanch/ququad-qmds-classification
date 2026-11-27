"""EXHAUSTIVE 4-Core C Clique Extension on m = 7 over F_16:
  - 3-cliques (+ r0) -> [[11, 3, 5]]_4 ([11, 4, 8]_16 Hermitian MDS)
  - 4-cliques (+ r0) -> [[12, 2, 6]]_4 ([12, 5, 8]_16 Hermitian MDS)  [codetables.de OPEN 5-6!]
  - 5-cliques (+ r0) -> [[13, 1, 7]]_4 ([13, 6, 8]_16 Hermitian MDS)  [codetables.de OPEN 6-7!]
  - 6-cliques (+ r0) -> [[14, 0, 8]]_4 ([14, 7, 8]_16 = AME(14, 4)!)  [OPEN on codetables.de & ame.html!]

Also checks whether our [[11, 3, 5]]_4 witnesses are GRS or NON-GRS (via Schur-square dimension /
evaluation-point test: a [11, 4, 8]_16 code is GRS iff dim(C * C) == 2*4 - 1 = 7!).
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

from scripts.solve_f16_qmds_tower import canonical_r0_cases, stab_perms, MUL16, CONJ16

C_EXT = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t MUL[16][16], CONJ[16], INV[16], NORM[16], U5_FIX[16];
static int g_init = 0;

static void init_f16(void) {
    if (g_init) return;
    for (int x = 0; x < 16; x++) {
        for (int y = 0; y < 16; y++) {
            int p = 0, a = x, b = y;
            for (int k = 0; k < 4; k++) {
                if (b & 1) p ^= a;
                int hi = a & 8; a = (a << 1) & 15;
                if (hi) a ^= 3;
                b >>= 1;
            }
            MUL[x][y] = (uint8_t)p;
        }
    }
    for (int x = 0; x < 16; x++) {
        uint8_t x2 = MUL[x][x];
        CONJ[x] = MUL[x2][x2];
        NORM[x] = MUL[x][CONJ[x]];
        INV[x] = 0;
        for (int y = 1; y < 16; y++) if (MUL[x][y] == 1) { INV[x] = (uint8_t)y; break; }
    }
    U5_FIX[0] = 0;
    for (int x = 1; x < 16; x++) {
        for (int a = 1; a < 16; a++) {
            if (NORM[a] != 1) continue;
            uint8_t p = MUL[a][x];
            if (p == 1 || p == 2 || p == 4) { U5_FIX[x] = (uint8_t)a; break; }
        }
    }
    g_init = 1;
}

static int full_rank_k_f16(uint8_t M[7][7], int k) {
    uint8_t A[7][7];
    for (int r = 0; r < k; r++)
        for (int c = 0; c < k; c++) A[r][c] = M[r][c];
    for (int c = 0; c < k; c++) {
        int piv = -1;
        for (int r = c; r < k; r++) if (A[r][c]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) for (int j = c; j < k; j++) { uint8_t t = A[c][j]; A[c][j] = A[piv][j]; A[piv][j] = t; }
        uint8_t ip = INV[A[c][c]];
        for (int r = c + 1; r < k; r++) {
            if (A[r][c]) {
                uint8_t f = MUL[A[r][c]][ip];
                for (int j = c + 1; j < k; j++) A[r][j] ^= MUL[f][A[c][j]];
            }
        }
    }
    return 1;
}

/* Check ALL s x s minors of row-stack R[0..n_rows-1] involving the NEWEST row R[n_rows-1] (for s = 2..min(n_rows, m))!
 * Wait: for an MDS [n_rows + m, n_rows, m + 1]_16 code, EVERY s x s submatrix of R (s = 1..n_rows) must be invertible!
 * Since prior rows R[0..n_rows-2] already had all their minors invertible, adding row R[n_rows-1] only needs
 * minors that INCLUDE row (n_rows - 1), of size s = 2..n_rows (and s <= m)! */
static int check_new_row_minors(int m, int n_rows, const uint8_t R[7][8]) {
    int nr = n_rows - 1;
    /* Check all subsets of rows of size s-1 from 0..nr-1, combined with row nr, and all s-subsets of cols 0..m-1! */
    int max_s = (n_rows < m) ? n_rows : m;
    for (int s = 2; s <= max_s; s++) {
        /* Iterate row masks of size s-1 in 0..nr-1 */
        int rlim = 1 << nr;
        for (int rmask = 0; rmask < rlim; rmask++) {
            if (__builtin_popcount(rmask) != s - 1) continue;
            int ridx[7], rc = 0;
            for (int r = 0; r < nr; r++) if ((rmask >> r) & 1) ridx[rc++] = r;
            ridx[rc++] = nr;
            /* Iterate col masks of size s in 0..m-1 */
            int clim = 1 << m;
            for (int cmask = 0; cmask < clim; cmask++) {
                if (__builtin_popcount(cmask) != s) continue;
                uint8_t M[7][7];
                int cc = 0;
                for (int c = 0; c < m; c++) {
                    if ((cmask >> c) & 1) {
                        for (int ri = 0; ri < s; ri++) M[ri][cc] = R[ridx[ri]][c];
                        cc++;
                    }
                }
                if (!full_rank_k_f16(M, s)) return 0;
            }
        }
    }
    return 1;
}

typedef struct { uint8_t v[8]; } Row16;
typedef struct { Row16 *rows; int n, cap; } Pool16;
static void p16_push(Pool16 *p, const Row16 *r) {
    if (p->n == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 65536;
        p->rows = (Row16 *)realloc(p->rows, (size_t)p->cap * sizeof(Row16));
        if (!p->rows) abort();
    }
    p->rows[p->n++] = *r;
}

static void enum_f16_rec(
    int m, const uint8_t *r0, const uint8_t *r0_inv,
    int depth, uint8_t cur_v[8], uint16_t used, uint8_t h_acc, uint8_t n_acc, Pool16 *pool
) {
    if (depth == m - 1) {
        uint8_t vl = CONJ[MUL[h_acc][r0_inv[m - 1]]];
        if (!vl) return;
        uint8_t ul = MUL[vl][r0_inv[m - 1]];
        if (used & (1U << ul)) return;
        if ((n_acc ^ NORM[vl]) != 1) return;
        Row16 r;
        for (int j = 0; j < m - 1; j++) r.v[j] = cur_v[j];
        r.v[m - 1] = vl;
        p16_push(pool, &r);
        return;
    }
    if (depth == 0) {
        static const uint8_t reps[3] = {1, 2, 4};
        for (int i = 0; i < 3; i++) {
            uint8_t v0 = reps[i], u0 = MUL[v0][r0_inv[0]];
            cur_v[0] = v0;
            enum_f16_rec(m, r0, r0_inv, 1, cur_v, (uint16_t)(1U << u0), MUL[r0[0]][CONJ[v0]], NORM[v0], pool);
        }
        return;
    }
    for (uint8_t u = 1; u < 16; u++) {
        if (used & (1U << u)) continue;
        uint8_t vj = MUL[u][r0[depth]];
        cur_v[depth] = vj;
        enum_f16_rec(m, r0, r0_inv, depth + 1, cur_v, (uint16_t)(used | (1U << u)),
                     (uint8_t)(h_acc ^ MUL[r0[depth]][CONJ[vj]]), (uint8_t)(n_acc ^ NORM[vj]), pool);
    }
}

static int is_r0_perm_canon(int m, const Row16 *r, const uint8_t *perms, int n_perms) {
    for (int pi = 0; pi < n_perms; pi++) {
        const uint8_t *p = perms + pi * m;
        uint8_t alpha = U5_FIX[r->v[p[0]]];
        for (int j = 0; j < m; j++) {
            uint8_t img = MUL[alpha][r->v[p[j]]];
            if (img < r->v[j]) return 0;
            if (img > r->v[j]) break;
        }
    }
    return 1;
}

static inline uint8_t det2(uint8_t a, uint8_t b, uint8_t c, uint8_t d) { return MUL[a][d] ^ MUL[b][c]; }
static inline uint8_t det3(uint8_t a00,uint8_t a01,uint8_t a02,uint8_t a10,uint8_t a11,uint8_t a12,uint8_t a20,uint8_t a21,uint8_t a22) {
    return MUL[a00][det2(a11,a12,a21,a22)] ^ MUL[a01][det2(a10,a12,a20,a22)] ^ MUL[a02][det2(a10,a11,a20,a21)];
}
static inline int pair_ok_f16(int m, const uint8_t *r0, const uint8_t *va, const uint8_t *vb) {
    uint8_t ip = 0;
    for (int j = 0; j < m; j++) ip ^= MUL[va[j]][CONJ[vb[j]]];
    if (ip) return 0;
    uint16_t seen = 0;
    for (int j = 0; j < m; j++) {
        uint8_t q = MUL[va[j]][INV[vb[j]]];
        if (seen & (1U << q)) return 0;
        seen |= (1U << q);
    }
    for (int j1 = 0; j1 < m - 2; j1++)
        for (int j2 = j1 + 1; j2 < m - 1; j2++)
            for (int j3 = j2 + 1; j3 < m; j3++)
                if (!det3(r0[j1], r0[j2], r0[j3], va[j1], va[j2], va[j3], vb[j1], vb[j2], vb[j3])) return 0;
    return 1;
}

/* Recursive clique search up to depth 6 (7 rows total = AME(14,4)!)
 * Records exact counts for total rows k = 4, 5, 6, 7 and saves first witness for EACH k! */
typedef struct {
    int m;
    const uint8_t *r0;
    const Row16 *rows;
    int64_t counts[8]; /* counts[k] for k = 4, 5, 6, 7 rows total */
    uint8_t wits[8][7 * 8];
} ExtCtx;

static void dfs_ext(
    ExtCtx *ctx,
    int cur_k,          /* number of rows currently in R (starts at 2: r0 + a) */
    uint8_t R[7][8],
    const int *cands,
    int n_cands
) {
    if (cur_k >= 4) {
        ctx->counts[cur_k]++;
        if (ctx->counts[cur_k] == 1) {
            for (int r = 0; r < cur_k; r++)
                for (int j = 0; j < ctx->m; j++) ctx->wits[cur_k][r * ctx->m + j] = R[r][j];
        }
    }
    if (cur_k == 7 || n_cands == 0) return;

    int *next_c = (int *)malloc((size_t)n_cands * sizeof(int));
    for (int i = 0; i < n_cands; i++) {
        int b = cands[i];
        const uint8_t *vb = ctx->rows[b].v;
        for (int j = 0; j < ctx->m; j++) R[cur_k][j] = vb[j];
        /* Note: pair_ok with r0 & all prior rows is ALREADY guaranteed by candidate intersection!
         * Check all new minors of size >= 3 (for cur_k >= 2, i.e., new_k >= 3, pair_ok already checked 2x2 and (r0,x,y) 3x3;
         * for safety check ALL new minors s >= 2!) */
        if (cur_k >= 3 && !check_new_row_minors(ctx->m, cur_k + 1, R)) continue;
        /* Filter remaining candidates j > i compatible with vb */
        int nn = 0;
        for (int j = i + 1; j < n_cands; j++) {
            int c = cands[j];
            if (pair_ok_f16(ctx->m, ctx->r0, vb, ctx->rows[c].v)) next_c[nn++] = c;
        }
        dfs_ext(ctx, cur_k + 1, R, next_c, nn);
    }
    free(next_c);
}

void solve_m7_full_tower(
    int m,
    const uint8_t *r0,
    const uint8_t *perms,
    int n_perms,
    int64_t *counts_out, /* len 8: counts[4..7] */
    uint8_t *wits_out    /* 4 * 7 * 8 bytes: wits for k=4,5,6,7 */
) {
    init_f16();
    uint8_t r0_inv[8];
    for (int j = 0; j < m; j++) r0_inv[j] = INV[r0[j]];
    Pool16 pool = {NULL, 0, 0};
    uint8_t cur_v[8] = {0};
    enum_f16_rec(m, r0, r0_inv, 0, cur_v, 0, 0, 0, &pool);

    int N = pool.n;
    int *r1_list = (int *)malloc((size_t)N * sizeof(int));
    int n_r1 = 0;
    for (int i = 0; i < N; i++)
        if (is_r0_perm_canon(m, &pool.rows[i], perms, n_perms)) r1_list[n_r1++] = i;

    ExtCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.m = m; ctx.r0 = r0; ctx.rows = pool.rows;

    int *nbrs = (int *)malloc((size_t)N * sizeof(int));
    uint8_t h_tab[8][16];
    uint8_t R[7][8];
    for (int j = 0; j < m; j++) R[0][j] = r0[j];

    for (int ia = 0; ia < n_r1; ia++) {
        int a = r1_list[ia];
        const uint8_t *va = pool.rows[a].v;
        for (int j = 0; j < m; j++) {
            R[1][j] = va[j];
            for (int v = 0; v < 16; v++) h_tab[j][v] = MUL[va[j]][CONJ[v]];
        }
        int deg = 0;
        for (int b = 0; b < N; b++) {
            if (b == a) continue;
            const uint8_t *vb = pool.rows[b].v;
            uint8_t ip = 0;
            for (int j = 0; j < m; j++) ip ^= h_tab[j][vb[j]];
            if (ip) continue;
            if (pair_ok_f16(m, r0, va, vb)) nbrs[deg++] = b;
        }
        dfs_ext(&ctx, 2, R, nbrs, deg);
    }

    for (int k = 0; k < 8; k++) counts_out[k] = ctx.counts[k];
    for (int idx = 0; idx < 4; idx++) {
        memcpy(wits_out + idx * 56, ctx.wits[4 + idx], 56);
    }
    free(nbrs); free(r1_list); free(pool.rows);
}
"""


def _load_lib(compile_lib: bool = True) -> ctypes.CDLL:
    c_p = Path("src/ququad_qmds/_f16_m7_ext.c")
    so_p = Path("src/ququad_qmds/_f16_m7_ext.dylib")
    if compile_lib or not so_p.exists():
        c_p.write_text(C_EXT)
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.solve_m7_full_tower.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint8),
    ]
    return lib


def check_grs_schur_dim(G: np.ndarray) -> int:
    """Compute dim_{F_16}(C * C) (Schur square): a [n, k] MDS code is GRS iff dim(C*C) == min(n, 2k - 1)!"""
    k, n = G.shape
    rows = []
    for i in range(k):
        for j in range(i, k):
            rows.append([int(MUL16[G[i, c], G[j, c]]) for c in range(n)])
    A = np.array(rows, dtype=np.uint8)
    # RREF over F_16
    inv16 = [0] + [next(y for y in range(1, 16) if MUL16[x, y] == 1) for x in range(1, 16)]
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, A.shape[0]) if A[i, c]), None)
        if piv is None: continue
        if piv != r: A[[r, piv]] = A[[piv, r]]
        ip = inv16[int(A[r, c])]
        for j in range(c, n): A[r, j] = MUL16[ip, A[r, j]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                f = int(A[i, c])
                for j in range(c, n): A[i, j] ^= MUL16[f, A[r, j]]
        r += 1
    return r


def _worker(r0):
    lib = _load_lib(compile_lib=False)
    perms = stab_perms(r0)
    counts = np.zeros(8, dtype=np.int64)
    wits = np.zeros(4 * 56, dtype=np.uint8)
    ts = time.time()
    lib.solve_m7_full_tower(
        7, np.array(r0, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(perms),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        wits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    res = {"r0": list(r0), "counts_k4_to_k7": [int(counts[k]) for k in (4, 5, 6, 7)], "elapsed_s": round(time.time() - ts, 3)}
    for idx, k in enumerate((4, 5, 6, 7)):
        if counts[k] > 0:
            A = wits[idx * 56 : idx * 56 + k * 7].reshape(k, 7)
            G = np.hstack([np.eye(k, dtype=np.uint8), A])
            sdim = check_grs_schur_dim(G)
            res[f"wit_k{k}"] = A.tolist()
            res[f"schur_dim_k{k}"] = sdim
    return res


def main() -> None:
    t0 = time.time()
    _load_lib(compile_lib=True)
    cases = canonical_r0_cases(7)
    print(f"=== EXHAUSTIVE F_16-Linear m=7 Tower: [[11,3,5]]_4, [[12,2,6]]_4, [[13,1,7]]_4, AME(14,4)=[[14,0,8]]_4 ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_worker, cases))
    totals = [0, 0, 0, 0]
    for r in res:
        c = r["counts_k4_to_k7"]
        for i in range(4): totals[i] += c[i]
        sd = {k: r.get(f"schur_dim_k{k}") for k in (4, 5, 6, 7) if f"schur_dim_k{k}" in r}
        print(f"  r0={tuple(r['r0'])}: k4([[11,3,5]])={c[0]:4d}  k5([[12,2,6]])={c[1]:4d}  k6([[13,1,7]])={c[2]:4d}  k7([[14,0,8]])={c[3]:4d}  schur_dims={sd} ({r['elapsed_s']}s)", flush=True)
    print(f"\n  TOTALS: [[11,3,5]]_4={totals[0]}, [[12,2,6]]_4={totals[1]}, [[13,1,7]]_4={totals[2]}, AME(14,4)=[[14,0,8]]_4={totals[3]}", flush=True)
    Path("results/solve_f16_m7_full_tower.json").write_text(json.dumps({"totals": totals, "cases": res, "wall_s": round(time.time() - t0, 2)}, indent=2))


if __name__ == "__main__":
    main()
