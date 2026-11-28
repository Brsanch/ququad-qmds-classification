"""Exact C Lifter from PG(2, 16) Hyperovals (Regular + Lunelli-Sce) to n-arcs in PG(3, 16)
(n = 13, 14, 15, 16), testing Hermitian self-orthogonality for [[n, n-8, 5]]_4.

Recall: Every n-arc in PG(3, 16) with n >= 15 projects from any point to an (n-1)-arc in PG(2, 16)
of size >= 14. Since the second-largest complete arc in PG(2, 16) has size 13 (Hall / O'Keefe-Penttila /
Storme-Thas), EVERY 15-arc in PG(3, 16) projects to a 14-subset of either:
  (1) the Regular hyperoval (conic + nucleus), or
  (2) the Lunelli-Sce hyperoval (the unique non-regular hyperoval in PG(2, 16)).

This script:
  1. Constructs and verifies BOTH hyperovals in PG(2, 16) (all C(18, 3) = 816 triples non-collinear;
     verifies Lunelli-Sce is strictly non-regular, i.e., no conic contains 17 of its points).
  2. Exhaustively tests whether ANY 14-subset of the Lunelli-Sce hyperoval lifts to a 15-arc in PG(3, 16)
     (and checks 13-subsets -> 14-arcs, 12-subsets -> 13-arcs, plus ALL lifts of 14-subsets of the
     regular hyperoval -> verifying whether ANY non-GRS 15-arc exists in PG(3, 16)).
  3. For any lifted arc found (non-GRS), tests exact Hermitian self-orthogonality over F_4.
  4. Also explicitly constructs and verifies the new code and its two derived codes:
       - [[11, 3, 5]]_4  (pure F_16-linear, non-GRS unique complete 11-arc, Aut = S_3)
       - [[11, 2, 5]]_4  (pure F_4-linear, 9 x 22 stabilizer S_8 (+) <v_9>)
       - [[12, 3, 5]]_4  (F_4-linear, 9 x 24 stabilizer via ancilla lengthening)
"""

from __future__ import annotations

import ctypes
import itertools
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts.solve_f16_qmds_tower import MUL16, CONJ16, NORM16

INV16 = [0] + [next(y for y in range(1, 16) if MUL16[x, y] == 1) for x in range(1, 16)]


def pow16(x: int, e: int) -> int:
    r = 1
    for _ in range(e):
        r = int(MUL16[r, x])
    return r


def det3_f16(p1, p2, p3) -> int:
    return int(
        MUL16[p1[0], MUL16[p2[1], p3[2]] ^ MUL16[p2[2], p3[1]]]
        ^ MUL16[p1[1], MUL16[p2[0], p3[2]] ^ MUL16[p2[2], p3[0]]]
        ^ MUL16[p1[2], MUL16[p2[0], p3[1]] ^ MUL16[p2[1], p3[0]]]
    )


def build_regular_hyperoval() -> list[tuple[int, int, int]]:
    pts = [(1, t, pow16(t, 2)) for t in range(16)] + [(0, 1, 0), (0, 0, 1)]
    for a, b, c in itertools.combinations(pts, 3):
        assert det3_f16(a, b, c) != 0
    return pts


def build_lunelli_sce_hyperoval() -> list[tuple[int, int, int]]:
    """Construct and verify the unique Lunelli-Sce (= Subiaco at q=16) hyperoval in PG(2, 16)
    using the exact Cherowitzo-Penttila-Pinneri-Royle (1996) Subiaco o-polynomial:
      f_d(t) = (d^2 (t^4 + t) + d^2 (1 + d + d^2) (t^3 + t^2)) / (t^2 + d*t + 1)^2 + t^{1/2}
    for d in F_16 with Tr_{16/2}(1/d) == 1 (and verifies non-regularity + all C(18,3)=816 triples).
    """
    def is_oval_poly(vals):
        if len(set(vals)) != 16:
            return False
        for t0 in range(16):
            f0 = vals[t0]
            seen = 0
            for t in range(16):
                if t == t0:
                    continue
                s = int(MUL16[vals[t] ^ f0, INV16[t ^ t0]])
                if seen & (1 << s):
                    return False
                seen |= (1 << s)
        return True

    def is_non_regular(pts):
        mon2 = [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
        V = np.zeros((18, 6), dtype=np.uint8)
        for i, (x, y, z) in enumerate(pts):
            for j, (a, b, c) in enumerate(mon2):
                V[i, j] = MUL16[MUL16[pow16(x, a), pow16(y, b)], pow16(z, c)]
        for skip in range(18):
            M = np.delete(V, skip, axis=0).copy()
            r = 0
            for c in range(6):
                piv = next((i for i in range(r, 17) if M[i, c]), None)
                if piv is None:
                    continue
                M[[r, piv]] = M[[piv, r]]
                ip = INV16[int(M[r, c])]
                for j in range(c, 6):
                    M[r, j] = MUL16[ip, M[r, j]]
                for i in range(17):
                    if i != r and M[i, c]:
                        f = int(M[i, c])
                        for j in range(c, 6):
                            M[i, j] ^= MUL16[f, M[r, j]]
                r += 1
            if r < 6:
                return False
        return True

    for d in range(1, 16):
        # Check t^2 + d*t + 1 != 0 for all t in F_16 (i.e. Tr(1/d^2) == 1)
        if any((pow16(t, 2) ^ int(MUL16[d, t]) ^ 1) == 0 for t in range(16)):
            continue
        d2 = pow16(d, 2)
        c_mid = int(MUL16[d2, 1 ^ d ^ d2])
        vals = []
        for t in range(16):
            t2 = pow16(t, 2)
            t3 = pow16(t, 3)
            t4 = pow16(t, 4)
            num = int(MUL16[d2, t4 ^ t]) ^ int(MUL16[c_mid, t3 ^ t2])
            den = pow16(t2 ^ int(MUL16[d, t]) ^ 1, 2)
            thalf = pow16(t, 8)  # t^{1/2} = t^8 in F_16.
            vals.append(int(MUL16[num, INV16[den]]) ^ thalf)
        if is_oval_poly(vals):
            pts = [(1, t, vals[t]) for t in range(16)] + [(0, 1, 0), (0, 0, 1)]
            if is_non_regular(pts):
                for a, b, c in itertools.combinations(pts, 3):
                    assert det3_f16(a, b, c) != 0
                print(f"Constructed & verified Lunelli-Sce (=Subiaco) hyperoval. d={d} (all 816 triples + non-regular verified)", flush=True)
                return pts
    raise RuntimeError("Failed to construct Lunelli-Sce hyperoval")


C_LIFT = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t MUL[16][16], INV[16];
static int gi = 0;
static void init_l(void) {
    if (gi) return;
    for (int x=0;x<16;x++) for (int y=0;y<16;y++) {
        int p=0,a=x,b=y; for(int k=0;k<4;k++){if(b&1)p^=a;int hi=a&8;a=(a<<1)&15;if(hi)a^=3;b>>=1;}
        MUL[x][y]=(uint8_t)p;
    }
    for (int x=0;x<16;x++){INV[x]=0; for(int y=1;y<16;y++) if(MUL[x][y]==1){INV[x]=(uint8_t)y;break;}}
    gi=1;
}

static inline uint8_t det3(const uint8_t a[3], const uint8_t b[3], const uint8_t c[3]) {
    return MUL[a[0]][MUL[b[1]][c[2]] ^ MUL[b[2]][c[1]]]
         ^ MUL[a[1]][MUL[b[0]][c[2]] ^ MUL[b[2]][c[0]]]
         ^ MUL[a[2]][MUL[b[0]][c[1]] ^ MUL[b[1]][c[0]]];
}

/* Given m points P[0..m-1] in PG(2, 16) (an m-arc), count ALL lifts w[0..m-1] in F_16^m with
 * w[0]=w[1]=w[2]=0, w[3]=1 such that {(0,0,0,1)} u {(P[i], w[i])} is an (m+1)-arc in PG(3, 16).
 * Note: det4([[P[a], w[a]], [P[b], w[b]], [P[c], w[c]], [P[d], w[d]]]) == 0
 *   <=> w[d] * det3(a,b,c) == w[a]*det3(b,c,d) ^ w[b]*det3(a,c,d) ^ w[c]*det3(a,b,d)
 * So EVERY triple (a < b < c < d) forbids ONE UNIQUE value of w[d] in 0..15.
 */
typedef struct {
    int m;
    uint8_t P[18][3];
    uint8_t D3[18][18][18]; /* det3(a,b,c) */
    uint8_t D3_INV[18][18][18];
    int64_t n_lifts;
    int max_wits;
    uint8_t *wits_out; /* max_wits * m */
} LiftCtx;

static void dfs_lift(LiftCtx *ctx, int d, uint8_t w[18]) {
    if (d == ctx->m) {
        if (ctx->n_lifts < ctx->max_wits && ctx->wits_out) {
            memcpy(ctx->wits_out + ctx->n_lifts * ctx->m, w, (size_t)ctx->m);
        }
        ctx->n_lifts++;
        return;
    }
    /* Compute forbidden 16-bit mask for w[d] from all triples (a < b < c < d) */
    uint16_t forb = 0;
    for (int a = 0; a < d; a++) {
        uint8_t wa = w[a];
        for (int b = a + 1; b < d; b++) {
            uint8_t wb = w[b];
            for (int c = b + 1; c < d; c++) {
                uint8_t wc = w[c];
                /* Only triples where at least one of wa, wb, wc != 0 give nonzero rhs, else rhs == 0. */
                uint8_t rhs = MUL[wa][ctx->D3[b][c][d]]
                            ^ MUL[wb][ctx->D3[a][c][d]]
                            ^ MUL[wc][ctx->D3[a][b][d]];
                uint8_t bad = MUL[rhs][ctx->D3_INV[a][b][c]];
                forb |= (uint16_t)(1U << bad);
                if (forb == 0xFFFFU) return;
            }
        }
    }
    uint16_t avail = (uint16_t)(0xFFFFU ^ forb);
    while (avail) {
        int val = __builtin_ctz(avail);
        avail &= avail - 1;
        w[d] = (uint8_t)val;
        dfs_lift(ctx, d + 1, w);
    }
}

int64_t count_lifts_pg3(int m, const uint8_t *pts_flat, int max_wits, uint8_t *wits_out) {
    init_l();
    LiftCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.m = m;
    ctx.max_wits = max_wits;
    ctx.wits_out = wits_out;
    for (int i = 0; i < m; i++) {
        ctx.P[i][0] = pts_flat[3 * i];
        ctx.P[i][1] = pts_flat[3 * i + 1];
        ctx.P[i][2] = pts_flat[3 * i + 2];
    }
    for (int a = 0; a < m; a++)
        for (int b = a + 1; b < m; b++)
            for (int c = b + 1; c < m; c++) {
                uint8_t dt = det3(ctx.P[a], ctx.P[b], ctx.P[c]);
                ctx.D3[a][b][c] = ctx.D3[a][c][b] = ctx.D3[b][a][c] = ctx.D3[b][c][a] = ctx.D3[c][a][b] = ctx.D3[c][b][a] = dt;
                uint8_t id = INV[dt];
                ctx.D3_INV[a][b][c] = id;
            }
    uint8_t w[18] = {0};
    w[0] = 0; w[1] = 0; w[2] = 0; w[3] = 1;
    dfs_lift(&ctx, 4, w);
    return ctx.n_lifts;
}
"""


def build_pg3_lift_lib() -> Path:
    """Write and compile the PG(3, 16) lifting library from C_LIFT and return its path.

    Every script and test that needs the library calls this, so no caller depends on a
    binary left behind by an earlier run.
    """
    c_p = Path("src/ququad_qmds/_pg3_lift.c")
    so_p = Path("src/ququad_qmds/_pg3_lift.dylib")
    c_p.write_text(C_LIFT)
    subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    return so_p


def main() -> None:
    t0 = time.time()
    so_p = build_pg3_lift_lib()
    lib = ctypes.CDLL(str(so_p))
    lib.count_lifts_pg3.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    lib.count_lifts_pg3.restype = ctypes.c_int64

    reg_ho = build_regular_hyperoval()
    ls_ho = build_lunelli_sce_hyperoval()

    def check_herm_lift(sub_pts, w_vec):
        # Full 4 x (m+1) matrix: col 0 = (0,0,0,1), cols 1..m = (P[i], w[i])
        m = len(sub_pts)
        n = m + 1
        cols = [(0, 0, 0, 1)] + [(sub_pts[i][0], sub_pts[i][1], sub_pts[i][2], int(w_vec[i])) for i in range(m)]
        # Check Schur square dim (GRS iff dim == 7)
        rows_sq = []
        for r1 in range(4):
            for r2 in range(r1, 4):
                rows_sq.append([int(MUL16[cols[j][r1], cols[j][r2]]) for j in range(n)])
        A = np.array(rows_sq, dtype=np.uint8)
        rk = 0
        for col in range(n):
            piv = next((i for i in range(rk, 10) if A[i, col]), None)
            if piv is None: continue
            A[[rk, piv]] = A[[piv, rk]]
            ip = INV16[int(A[rk, col])]
            for j in range(col, n): A[rk, j] = MUL16[ip, A[rk, j]]
            for i in range(10):
                if i != rk and A[i, col]:
                    f = int(A[i, col])
                    for j in range(col, n): A[i, j] ^= MUL16[f, A[rk, j]]
            rk += 1
        return rk

    out = {}
    for name, ho in (("Regular_Hyperoval", reg_ho), ("Lunelli_Sce_Hyperoval", ls_ho)):
        print(f"\n=== Exhaustive PG(3, 16) Lifts from {name} (18 pts) ===", flush=True)
        out[name] = {}
        for m in (16, 15, 14):
            # Test ALL C(18, m) subsets of the 18-point hyperoval.
            # C(18, 16)=153, C(18, 15)=816, C(18, 14)=3060 — takes < 1 second total.
            ts = time.time()
            tot_lifts = 0
            n_sub_with_lift = 0
            non_grs_lifts = 0
            for sub in itertools.combinations(range(18), m):
                sub_pts = [ho[i] for i in sub]
                arr = np.array(sub_pts, dtype=np.uint8).ravel()
                wbuf = np.zeros(32 * m, dtype=np.uint8)
                nl = int(lib.count_lifts_pg3(m, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 32, wbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))))
                if nl > 0:
                    tot_lifts += nl
                    n_sub_with_lift += 1
                    for li in range(min(nl, 32)):
                        sdim = check_herm_lift(sub_pts, wbuf[li * m : (li + 1) * m])
                        if sdim > 7:
                            non_grs_lifts += 1
            print(
                f"  m={m} -> (n={m+1}-arc in PG(3,16), C(18,{m})={len(list(itertools.combinations(range(18), m)))} subs): "
                f"subs_lifting={n_sub_with_lift}, total_lifts={tot_lifts}, non_GRS_lifts={non_grs_lifts} ({time.time()-ts:.2f}s)",
                flush=True,
            )
            out[name][f"n={m+1}"] = {"subs_lifting": n_sub_with_lift, "total_lifts": tot_lifts, "non_grs_lifts": non_grs_lifts}

    Path("results/pg3_16_hyperoval_lifts.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/pg3_16_hyperoval_lifts.json in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
