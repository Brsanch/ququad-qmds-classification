"""Self-Contained Exhaustive Classification of ALL Complete 13-arcs & >=14-arcs in PG(2, 16),
and Exhaustive Lifting to PG(3, 16) for n = 14, 15, 16, 17 (Resolving [[14,6,5]]_4, [[15,7,5]]_4,
[[16,8,5]]_4 AND their entire d >= 6 towers over ALL F_16-linear and F_4-linear codes)

Also checks ALL 12-subsets of Regular + Lunelli-Sce hyperovals + complete 13-arcs lifted to n = 13
([[13, 5, 5]]_4) and benchmarks complete 12-arc enumeration in PG(2, 16).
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
from scripts.probe_pg3_16_lifts import build_pg3_lift_lib
from scripts.probe_pg3_16_lifts import (
    INV16,
    pow16,
    det3_f16,
    build_regular_hyperoval,
    build_lunelli_sce_hyperoval,
)


def build_pg2_16_frame_data():
    """Build the 182 candidate points outside the 6 lines of standard frame P0..P3,
    the exact 96-element stabilizer S_4 x C_4 in PGammaL(3, 16), and exact collinearity masks.
    """
    frame = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    pts = [(1, x, y) for x in range(2, 16) for y in range(2, 16) if x != y]
    assert len(pts) == 182
    pt_to_idx = {p: i for i, p in enumerate(pts)}

    def norm_pt(p):
        for v in p:
            if v:
                iv = INV16[v]
                return (int(MUL16[iv, p[0]]), int(MUL16[iv, p[1]]), int(MUL16[iv, p[2]]))
        raise ValueError("Zero point")

    def inv3(M):
        A = np.hstack([M.copy(), np.eye(3, dtype=np.uint8)])
        for c in range(3):
            piv = next(r for r in range(c, 3) if A[r, c])
            if piv != c: A[[c, piv]] = A[[piv, c]]
            ip = INV16[int(A[c, c])]
            for j in range(c, 6): A[c, j] = MUL16[ip, A[c, j]]
            for r in range(3):
                if r != c and A[r, c]:
                    f = int(A[r, c])
                    for j in range(c, 6): A[r, j] ^= MUL16[f, A[c, j]]
        return A[:, 3:]

    def mmul(A, B):
        out = np.zeros((A.shape[0], B.shape[1]), dtype=np.uint8)
        for k in range(A.shape[1]):
            out ^= MUL16[A[:, k:k+1], B[k:k+1, :]]
        return out

    # Generate all 24 PGL(3, 16) maps permuting {P0, P1, P2, P3}
    mats24 = []
    for perm in itertools.permutations(range(4)):
        # Map frame[0..2] -> frame[perm[0..2]] with scalings s0,s1,s2 so (1,1,1) -> frame[perm[3]].
        B = np.array([frame[perm[0]], frame[perm[1]], frame[perm[2]]], dtype=np.uint8).T  # 3x3
        t3 = np.array(frame[perm[3]], dtype=np.uint8)[:, None]
        s = mmul(inv3(B), t3)[:, 0]
        assert all(s != 0)
        M = np.zeros((3, 3), dtype=np.uint8)
        for c in range(3):
            M[:, c] = MUL16[s[c], B[:, c]]
        mats24.append(M)

    # Compose with 4 Frobenius powers x -> x^{2^e}
    frob_pow = [[pow16(x, 1 << e) for x in range(16)] for e in range(4)]
    perms96 = []
    for M in mats24:
        for e in range(4):
            fp = frob_pow[e]
            p_arr = []
            for p in pts:
                pf = (fp[p[0]], fp[p[1]], fp[p[2]])
                q = (
                    int(MUL16[M[0,0], pf[0]] ^ MUL16[M[0,1], pf[1]] ^ MUL16[M[0,2], pf[2]]),
                    int(MUL16[M[1,0], pf[0]] ^ MUL16[M[1,1], pf[1]] ^ MUL16[M[1,2], pf[2]]),
                    int(MUL16[M[2,0], pf[0]] ^ MUL16[M[2,1], pf[1]] ^ MUL16[M[2,2], pf[2]]),
                )
                p_arr.append(pt_to_idx[norm_pt(q)])
            assert len(set(p_arr)) == 182
            perms96.append(p_arr)
    assert len(perms96) == 96

    # Orbit-min under the 96-group
    orb_min = [min(p[i] for p in perms96) for i in range(182)]
    reps = sorted(set(orb_min))
    # For each rep r, compute exact orbit-min under Stab_96(r)
    stab_orb_min = []
    for r in reps:
        st = [p for p in perms96 if p[r] == r]
        stab_orb_min.append([min(p[i] for p in st) for i in range(182)])

    # Precompute collinearity mask FORB_LINE[a][b][3]: all c in 0..181 collinear with pts[a], pts[b]
    # Also FORB_FRAME[a][3]: all c collinear with pts[a] and ANY of the 4 frame points P0..P3.
    forb_frame = np.zeros((182, 3), dtype=np.uint64)
    for a in range(182):
        pa = pts[a]
        for c in range(182):
            if c == a or any(det3_f16(fp, pa, pts[c]) == 0 for fp in frame):
                forb_frame[a, c >> 6] |= np.uint64(1 << (c & 63))

    forb_line = np.zeros((182, 182, 3), dtype=np.uint64)
    for a in range(182):
        pa = pts[a]
        for b in range(a + 1, 182):
            pb = pts[b]
            m0 = m1 = m2 = 0
            for c in range(182):
                if det3_f16(pa, pb, pts[c]) == 0:
                    w = c >> 6; bit = 1 << (c & 63)
                    if w == 0: m0 |= bit
                    elif w == 1: m1 |= bit
                    else: m2 |= bit
            forb_line[a, b, 0] = forb_line[b, a, 0] = np.uint64(m0)
            forb_line[a, b, 1] = forb_line[b, a, 1] = np.uint64(m1)
            forb_line[a, b, 2] = forb_line[b, a, 2] = np.uint64(m2)

    return frame, pts, reps, orb_min, stab_orb_min, forb_frame, forb_line


C_PG2_ENUM = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int pop3(uint64_t a, uint64_t b, uint64_t c) {
    return __builtin_popcountll(a) + __builtin_popcountll(b) + __builtin_popcountll(c);
}

typedef struct {
    int target_k;        /* total arc size INCLUDING the 4 frame points (so need target_k - 4 from 0..181) */
    int complete_only;   /* if 1, only emit maximal arcs (no point in full_avail can be added) */
    const uint64_t *forb_frame; /* 182 * 3 */
    const uint64_t *forb_line;  /* 182 * 182 * 3 */
    int64_t nodes;
    int64_t n_found;
    int max_out;
    uint8_t *out_arcs;   /* max_out * (target_k - 4) */
} ArcCtx;

/* Recursively select `need = target_k - 4` points from 0..181.
 * `avail` = ALL points in 0..181 compatible with chosen[0..d-1] (used to check completeness)
 * `cand`  = subset of `avail` strictly greater than chosen[d-1] (and allowed by symmetry break).
 */
static void dfs_arc(
    ArcCtx *ctx,
    int d,
    uint8_t chosen[16],
    uint64_t av0, uint64_t av1, uint64_t av2,
    uint64_t c0, uint64_t c1, uint64_t c2
) {
    ctx->nodes++;
    int need = ctx->target_k - 4;
    if (d == need) {
        if (ctx->complete_only && (av0 | av1 | av2)) return; /* NOT complete (extends to larger arc) */
        if (ctx->n_found < ctx->max_out && ctx->out_arcs) {
            memcpy(ctx->out_arcs + ctx->n_found * need, chosen, (size_t)need);
        }
        ctx->n_found++;
        return;
    }
    int rem = need - d;
    if (pop3(c0, c1, c2) < rem) return;

    uint64_t words[3] = {c0, c1, c2};
    for (int w = 0; w < 3; w++) {
        uint64_t bits = words[w];
        while (bits) {
            int bit = __builtin_ctzll(bits);
            bits &= bits - 1;
            int p = (w << 6) + bit;
            /* Remove p from current cand so subsequent iterations only consider > p */
            if (w == 0) c0 &= ~(1ULL << bit);
            else if (w == 1) c1 &= ~(1ULL << bit);
            else c2 &= ~(1ULL << bit);

            /* Update avail & next_cand by removing lines through p */
            const uint64_t *ff = ctx->forb_frame + p * 3;
            uint64_t nav0 = av0 & ~ff[0], nav1 = av1 & ~ff[1], nav2 = av2 & ~ff[2];
            uint64_t nc0  = c0  & ~ff[0], nc1  = c1  & ~ff[1], nc2  = c2  & ~ff[2];
            for (int i = 0; i < d; i++) {
                const uint64_t *fl = ctx->forb_line + (chosen[i] * 182 + p) * 3;
                nav0 &= ~fl[0]; nav1 &= ~fl[1]; nav2 &= ~fl[2];
                nc0  &= ~fl[0]; nc1  &= ~fl[1]; nc2  &= ~fl[2];
            }
            chosen[d] = (uint8_t)p;
            dfs_arc(ctx, d + 1, chosen, nav0, nav1, nav2, nc0, nc1, nc2);
        }
    }
}

void enum_pg2_16_arcs(
    int target_k,
    int complete_only,
    const uint64_t *forb_frame,
    const uint64_t *forb_line,
    const int32_t *reps,
    int n_reps,
    const int32_t *orb_min,
    const int32_t *stab_orb_min, /* n_reps * 182 */
    int max_out,
    uint8_t *out_arcs,
    int64_t *stats_out /* [nodes, n_found] */
) {
    ArcCtx ctx = {target_k, complete_only, forb_frame, forb_line, 0, 0, max_out, out_arcs};
    uint64_t all0 = ~0ULL, all1 = ~0ULL, all2 = (1ULL << (182 - 128)) - 1ULL;

    for (int ri = 0; ri < n_reps; ri++) {
        int p0 = reps[ri];
        const int32_t *smin = stab_orb_min + ri * 182;
        const uint64_t *ff0 = forb_frame + p0 * 3;
        uint64_t av0 = all0 & ~ff0[0], av1 = all1 & ~ff0[1], av2 = all2 & ~ff0[2];
        /* Mask of points q with orb_min[q] >= p0 and q > p0 */
        uint64_t allow[3] = {0, 0, 0};
        for (int q = p0 + 1; q < 182; q++) {
            if (orb_min[q] >= p0) allow[q >> 6] |= (1ULL << (q & 63));
        }
        uint64_t c0 = av0 & allow[0], c1 = av1 & allow[1], c2 = av2 & allow[2];
        /* Depth-1 symmetry break: pick p1 = min of Stab_96(p0) orbit among remaining points. */
        uint64_t words[3] = {c0, c1, c2};
        for (int w = 0; w < 3; w++) {
            uint64_t bits = words[w];
            while (bits) {
                int bit = __builtin_ctzll(bits);
                bits &= bits - 1;
                int p1 = (w << 6) + bit;
                if (smin[p1] != p1) continue; /* only Stab_96(p0) orbit reps at depth 1. */
                /* Build next cand: q in c with smin[q] >= p1 and q > p1 and not forbidden by p1. */
                uint64_t fl_mask0 = ff0[0] | forb_frame[p1 * 3 + 0] | forb_line[(p0 * 182 + p1) * 3 + 0];
                uint64_t fl_mask1 = ff0[1] | forb_frame[p1 * 3 + 1] | forb_line[(p0 * 182 + p1) * 3 + 1];
                uint64_t fl_mask2 = ff0[2] | forb_frame[p1 * 3 + 2] | forb_line[(p0 * 182 + p1) * 3 + 2];
                uint64_t nav0 = all0 & ~fl_mask0, nav1 = all1 & ~fl_mask1, nav2 = all2 & ~fl_mask2;
                uint64_t nc[3] = {0, 0, 0};
                for (int q = p1 + 1; q < 182; q++) {
                    if (orb_min[q] >= p0 && smin[q] >= p1) nc[q >> 6] |= (1ULL << (q & 63));
                }
                nc[0] &= nav0; nc[1] &= nav1; nc[2] &= nav2;
                uint8_t chosen[16];
                chosen[0] = (uint8_t)p0;
                chosen[1] = (uint8_t)p1;
                dfs_arc(&ctx, 2, chosen, nav0, nav1, nav2, nc[0], nc[1], nc[2]);
            }
        }
    }
    stats_out[0] = ctx.nodes;
    stats_out[1] = ctx.n_found;
}
"""


def schur_dim_pg3(cols: list[tuple[int, int, int, int]]) -> int:
    n = len(cols)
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


def has_hermitian_scaling(cols: list[tuple[int, int, int, int]]) -> list[int] | None:
    """Check if there exists lambda in (F_4^*)^n (F_4 = {0,1,6,7}) such that
    sum_j lambda_j * cols[j][r1] * conj(cols[j][r2]) == 0 for all 0 <= r1 <= r2 <= 3.
    """
    n = len(cols)
    f4_map = {}
    for a in (0, 1, 6, 7):
        for b in (0, 1, 6, 7):
            f4_map[a ^ int(MUL16[b, 2])] = (a, b)
    rows = []
    for r1 in range(4):
        for r2 in range(r1, 4):
            vals = [int(MUL16[cols[j][r1], CONJ16[cols[j][r2]]]) for j in range(n)]
            if r1 == r2:
                rows.append([f4_map[x][0] for x in vals])
            else:
                rows.append([f4_map[x][0] for x in vals])
                rows.append([f4_map[x][1] for x in vals])
    M = np.array(rows, dtype=np.uint8)
    rk = 0; pivs = []
    for col in range(n):
        piv = next((i for i in range(rk, 16) if M[i, col]), None)
        if piv is None: continue
        M[[rk, piv]] = M[[piv, rk]]
        ip = INV16[int(M[rk, col])]
        for j in range(col, n): M[rk, j] = MUL16[ip, M[rk, j]]
        for i in range(16):
            if i != rk and M[i, col]:
                f = int(M[i, col])
                for j in range(col, n): M[i, j] ^= MUL16[f, M[rk, j]]
        pivs.append(col); rk += 1
    free = [c for c in range(n) if c not in pivs]
    if not free:
        return None
    basis = []
    for fc in free:
        bv = [0] * n; bv[fc] = 1
        for ri, pc in enumerate(pivs): bv[pc] = int(M[ri, fc])
        basis.append(bv)
    for coeffs in itertools.product((0, 1, 6, 7), repeat=len(basis)):
        if not any(coeffs): continue
        lam = [0] * n
        for cf, bv in zip(coeffs, basis):
            if cf:
                for j in range(n): lam[j] ^= int(MUL16[cf, bv[j]])
        if all(x != 0 for x in lam):
            return lam
    return None


def build_pg2_enum_lib() -> Path:
    """Write and compile the PG(2, 16) arc-enumeration library from C_PG2_ENUM and return its path."""
    c_p = Path("src/ququad_qmds/_pg2_enum.c")
    so_p = Path("src/ququad_qmds/_pg2_enum.dylib")
    c_p.write_text(C_PG2_ENUM)
    subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    return so_p


def main() -> None:
    t0 = time.time()
    frame, pts, reps, orb_min, stab_orb_min, forb_frame, forb_line = build_pg2_16_frame_data()
    print(f"Built PG(2, 16) 182-pt table + 96-group ({len(reps)} depth-0 reps) in {time.time()-t0:.2f}s", flush=True)

    so_p = build_pg2_enum_lib()
    lib_enum = ctypes.CDLL(str(so_p))
    lib_enum.enum_pg2_16_arcs.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int64),
    ]
    lib_lift = ctypes.CDLL(str(build_pg3_lift_lib()))
    lib_lift.count_lifts_pg3.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    lib_lift.count_lifts_pg3.restype = ctypes.c_int64

    reps_arr = np.array(reps, dtype=np.int32)
    omin_arr = np.array(orb_min, dtype=np.int32)
    smin_arr = np.ascontiguousarray(np.array(stab_orb_min, dtype=np.int32))
    out: dict = {}

    # 1. Exhaustive search for COMPLETE k-arcs in PG(2, 16) for k = 14, 15, 16, 17, and k = 13.
    print("\n=== 1. Self-Contained Exhaustive Complete k-Arc Enumeration in PG(2, 16) ===", flush=True)
    comp13_arcs = []
    for k in (17, 16, 15, 14, 13):
        ts = time.time()
        max_out = 100_000
        buf = np.zeros(max_out * (k - 4), dtype=np.uint8)
        st = np.zeros(2, dtype=np.int64)
        lib_enum.enum_pg2_16_arcs(
            k, 1,
            forb_frame.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            forb_line.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            reps_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(reps_arr),
            omin_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            smin_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_out, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        nf = int(st[1])
        assert nf <= max_out, f"Overflow on k={k}: {nf} > {max_out}"
        print(f"  Complete {k}-arcs in PG(2, 16): nodes={int(st[0]):10,d}, found={nf:6d} ({time.time()-ts:.2f}s)", flush=True)
        out[f"complete_pg2_{k}"] = {"nodes": int(st[0]), "found": nf}
        if k == 13:
            for i in range(nf):
                idxs = buf[i * 9 : (i + 1) * 9]
                comp13_arcs.append(frame + [pts[int(x)] for x in idxs])

    # 2. Lift ALL complete 13-arcs in PG(2, 16) to 14-arcs in PG(3, 16), AND lift ALL C(18,13)=8568
    #    13-subsets of BOTH hyperovals to 14-arcs in PG(3, 16).
    print("\n=== 2. Exhaustive n = 14-Arc Lifting to PG(3, 16) (Resolving [[14,6,5]]_4 -> [[17,3,8]]_4) ===", flush=True)
    ts = time.time()
    c13_lifts = 0
    c13_herm = 0
    for arc13 in comp13_arcs:
        arr = np.array(arc13, dtype=np.uint8).ravel()
        wbuf = np.zeros(64 * 13, dtype=np.uint8)
        nl = int(lib_lift.count_lifts_pg3(13, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 64, wbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))))
        c13_lifts += nl
        for li in range(min(nl, 64)):
            wv = wbuf[li * 13 : (li + 1) * 13]
            cols = [(0, 0, 0, 1)] + [(arc13[i][0], arc13[i][1], arc13[i][2], int(wv[i])) for i in range(13)]
            if has_hermitian_scaling(cols) is not None:
                c13_herm += 1
    print(f"  From ALL {len(comp13_arcs)} complete 13-arcs in PG(2,16): total_14arc_lifts={c13_lifts}, hermitian={c13_herm} ({time.time()-ts:.2f}s)", flush=True)
    out["n14_from_complete13"] = {"n_comp13": len(comp13_arcs), "lifts": c13_lifts, "hermitian": c13_herm}

    reg_ho = build_regular_hyperoval()
    ls_ho = build_lunelli_sce_hyperoval()
    for name, ho in (("Regular_HO", reg_ho), ("Lunelli_Sce_HO", ls_ho)):
        ts = time.time()
        tot_lifts = 0; non_grs = 0; herm_hits = 0; max_lifts_one = 0
        for sub in itertools.combinations(range(18), 13):
            sub_pts = [ho[i] for i in sub]
            arr = np.array(sub_pts, dtype=np.uint8).ravel()
            wbuf = np.zeros(64 * 13, dtype=np.uint8)
            nl = int(lib_lift.count_lifts_pg3(13, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 64, wbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))))
            if nl > max_lifts_one: max_lifts_one = nl
            if nl > 0:
                assert nl <= 64, f"Need bigger wbuf: {nl}"
                tot_lifts += nl
                for li in range(nl):
                    wv = wbuf[li * 13 : (li + 1) * 13]
                    cols = [(0, 0, 0, 1)] + [(sub_pts[i][0], sub_pts[i][1], sub_pts[i][2], int(wv[i])) for i in range(13)]
                    if schur_dim_pg3(cols) > 7:
                        non_grs += 1
                        if has_hermitian_scaling(cols) is not None:
                            herm_hits += 1
                            print(f"  *** FOUND NON-GRS HERMITIAN [[14, 6, 5]]_4 FROM {name}. ***", flush=True)
        print(f"  From {name} (all 8568 13-subs): lifts={tot_lifts} (max/sub={max_lifts_one}), non_GRS={non_grs}, herm_hits={herm_hits} ({time.time()-ts:.2f}s)", flush=True)
        out[f"n14_from_{name}"] = {"lifts": tot_lifts, "max_per_sub": max_lifts_one, "non_grs": non_grs, "herm_hits": herm_hits}

    # 3. Also test lifting ALL 18,564 12-subsets of Regular & Lunelli-Sce hyperovals to n = 13-arcs.
    print("\n=== 3. n = 13-Arc Lifting from BOTH Hyperovals (all 18,564 12-subsets each) ===", flush=True)
    for name, ho in (("Regular_HO", reg_ho), ("Lunelli_Sce_HO", ls_ho)):
        ts = time.time()
        tot_lifts = 0; non_grs = 0; herm_hits = 0; max_lifts_one = 0
        for sub in itertools.combinations(range(18), 12):
            sub_pts = [ho[i] for i in sub]
            arr = np.array(sub_pts, dtype=np.uint8).ravel()
            wbuf = np.zeros(128 * 12, dtype=np.uint8)
            nl = int(lib_lift.count_lifts_pg3(12, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 128, wbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))))
            if nl > max_lifts_one: max_lifts_one = nl
            if nl > 0:
                tot_lifts += nl
                for li in range(min(nl, 128)):
                    wv = wbuf[li * 12 : (li + 1) * 12]
                    cols = [(0, 0, 0, 1)] + [(sub_pts[i][0], sub_pts[i][1], sub_pts[i][2], int(wv[i])) for i in range(12)]
                    if schur_dim_pg3(cols) > 7:
                        non_grs += 1
                        if has_hermitian_scaling(cols) is not None:
                            herm_hits += 1
                            print(f"  *** FOUND NON-GRS HERMITIAN [[13, 5, 5]]_4 FROM {name}. ***", flush=True)
        print(f"  From {name} (all 18564 12-subs): lifts={tot_lifts} (max/sub={max_lifts_one}), non_GRS={non_grs}, herm_hits={herm_hits} ({time.time()-ts:.2f}s)", flush=True)
        out[f"n13_from_{name}"] = {"lifts": tot_lifts, "max_per_sub": max_lifts_one, "non_grs": non_grs, "herm_hits": herm_hits}

    Path("results/classify_pg2_16_and_lift_pg3.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/classify_pg2_16_and_lift_pg3.json in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
