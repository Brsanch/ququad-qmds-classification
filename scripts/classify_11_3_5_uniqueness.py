"""Reproducible Exhaustive Uniqueness Classification of ALL 1,808 Canonical F_16-Linear
[[11, 3, 5]]_4 ([11, 4, 8]_16 Hermitian MDS) Solutions Modulo PGammaL(4, 16)!

Verifies:
  1. Dumps all 1,808 canonical solutions across all 6 canonical r0 cases.
  2. Verifies Schur-square dimension == 10 (strictly non-GRS) for ALL 1,808 solutions.
  3. Computes exact PGammaL(4, 16) canonical 6-tuple for ALL 1,808 solutions and confirms
     they collapse to EXACTLY 1 unique sporadic complete 11-arc class with |Aut_{PGL}| = |Aut_{PGammaL}| = 6!
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts.solve_f16_qmds_tower import canonical_r0_cases, stab_perms
from scripts.solve_f16_m7_full_tower import check_grs_schur_dim

C_UNIQ = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t MUL[16][16], CONJ[16], INV[16], NORM[16], SQ[16], U5_FIX[16];
static int gi = 0;

static void init_u(void) {
    if (gi) return;
    for (int x = 0; x < 16; x++)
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
    for (int x = 0; x < 16; x++) {
        SQ[x] = MUL[x][x];
        CONJ[x] = MUL[SQ[x]][SQ[x]];
        NORM[x] = MUL[x][CONJ[x]];
        INV[x] = 0;
        for (int y = 1; y < 16; y++) if (MUL[x][y] == 1) { INV[x] = (uint8_t)y; break; }
    }
    for (int x = 1; x < 16; x++)
        for (int a = 1; a < 16; a++)
            if (NORM[a] == 1) { uint8_t p = MUL[a][x]; if (p == 1 || p == 2 || p == 4) { U5_FIX[x] = (uint8_t)a; break; } }
    gi = 1;
}

static inline uint8_t det2(uint8_t a, uint8_t b, uint8_t c, uint8_t d) { return MUL[a][d] ^ MUL[b][c]; }
static inline uint8_t det3(uint8_t a0, uint8_t a1, uint8_t a2, uint8_t b0, uint8_t b1, uint8_t b2, uint8_t c0, uint8_t c1, uint8_t c2) {
    return MUL[a0][det2(b1, b2, c1, c2)] ^ MUL[a1][det2(b0, b2, c0, c2)] ^ MUL[a2][det2(b0, b1, c0, c1)];
}
static int det4(const uint8_t M[4][4]) {
    uint8_t A[4][4]; memcpy(A, M, 16);
    for (int c = 0; c < 4; c++) {
        int piv = -1; for (int r = c; r < 4; r++) if (A[r][c]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) for (int j = c; j < 4; j++) { uint8_t t = A[c][j]; A[c][j] = A[piv][j]; A[piv][j] = t; }
        uint8_t ip = INV[A[c][c]];
        for (int r = c + 1; r < 4; r++) if (A[r][c]) { uint8_t f = MUL[A[r][c]][ip]; for (int j = c + 1; j < 4; j++) A[r][j] ^= MUL[f][A[c][j]]; }
    }
    return 1;
}

typedef struct { uint8_t v[7]; } R7;
typedef struct { R7 *rows; int n, cap; } P7;
static void p7_push(P7 *p, const R7 *r) {
    if (p->n == p->cap) { p->cap = p->cap ? p->cap * 2 : 65536; p->rows = (R7 *)realloc(p->rows, (size_t)p->cap * sizeof(R7)); if (!p->rows) abort(); }
    p->rows[p->n++] = *r;
}
static void enum7(const uint8_t *r0, const uint8_t *r0i, int d, uint8_t cv[7], uint16_t used, uint8_t ha, uint8_t na, P7 *p) {
    if (d == 6) {
        uint8_t vl = CONJ[MUL[ha][r0i[6]]]; if (!vl) return;
        uint8_t ul = MUL[vl][r0i[6]]; if (used & (1U << ul)) return;
        if ((na ^ NORM[vl]) != 1) return;
        R7 r; memcpy(r.v, cv, 6); r.v[6] = vl; p7_push(p, &r); return;
    }
    if (d == 0) {
        static const uint8_t reps[3] = {1, 2, 4};
        for (int i = 0; i < 3; i++) {
            uint8_t v0 = reps[i], u0 = MUL[v0][r0i[0]]; cv[0] = v0;
            enum7(r0, r0i, 1, cv, (uint16_t)(1U << u0), MUL[r0[0]][CONJ[v0]], NORM[v0], p);
        }
        return;
    }
    for (uint8_t u = 1; u < 16; u++) {
        if (used & (1U << u)) continue;
        uint8_t vj = MUL[u][r0[d]]; cv[d] = vj;
        enum7(r0, r0i, d + 1, cv, (uint16_t)(used | (1U << u)), (uint8_t)(ha ^ MUL[r0[d]][CONJ[vj]]), (uint8_t)(na ^ NORM[vj]), p);
    }
}
static int is_can(const R7 *r, const uint8_t *perms, int np) {
    for (int pi = 0; pi < np; pi++) {
        const uint8_t *p = perms + pi * 7; uint8_t al = U5_FIX[r->v[p[0]]];
        for (int j = 0; j < 7; j++) { uint8_t im = MUL[al][r->v[p[j]]]; if (im < r->v[j]) return 0; if (im > r->v[j]) break; }
    }
    return 1;
}
static int pok(const uint8_t *r0, const uint8_t *va, const uint8_t *vb) {
    uint8_t ip = 0; for (int j = 0; j < 7; j++) ip ^= MUL[va[j]][CONJ[vb[j]]]; if (ip) return 0;
    uint16_t s = 0; for (int j = 0; j < 7; j++) { uint8_t q = MUL[va[j]][INV[vb[j]]]; if (s & (1U << q)) return 0; s |= (1U << q); }
    for (int j1 = 0; j1 < 5; j1++) for (int j2 = j1 + 1; j2 < 6; j2++) for (int j3 = j2 + 1; j3 < 7; j3++)
        if (!det3(r0[j1], r0[j2], r0[j3], va[j1], va[j2], va[j3], vb[j1], vb[j2], vb[j3])) return 0;
    return 1;
}

int dump_all_m7(const uint8_t *r0, const uint8_t *perms, int np, uint8_t *out, int max_out) {
    init_u();
    uint8_t r0i[7]; for (int j = 0; j < 7; j++) r0i[j] = INV[r0[j]];
    P7 pool = {NULL, 0, 0}; uint8_t cv[7] = {0}; enum7(r0, r0i, 0, cv, 0, 0, 0, &pool);
    int N = pool.n, nsol = 0; int *nbrs = (int *)malloc((size_t)N * sizeof(int)); uint8_t ht[7][16];
    for (int a = 0; a < N; a++) {
        if (!is_can(&pool.rows[a], perms, np)) continue;
        const uint8_t *va = pool.rows[a].v;
        for (int j = 0; j < 7; j++) for (int v = 0; v < 16; v++) ht[j][v] = MUL[va[j]][CONJ[v]];
        int deg = 0;
        for (int b = 0; b < N; b++) {
            if (b == a) continue;
            const uint8_t *vb = pool.rows[b].v; uint8_t ip = 0;
            for (int j = 0; j < 7; j++) ip ^= ht[j][vb[j]]; if (ip) continue;
            if (pok(r0, va, vb)) nbrs[deg++] = b;
        }
        for (int ib = 0; ib < deg; ib++) for (int ic = ib + 1; ic < deg; ic++) {
            const uint8_t *vb = pool.rows[nbrs[ib]].v, *vc = pool.rows[nbrs[ic]].v;
            if (!pok(r0, vb, vc)) continue;
            int ok = 1;
            for (int j1 = 0; j1 < 5 && ok; j1++) for (int j2 = j1 + 1; j2 < 6 && ok; j2++) for (int j3 = j2 + 1; j3 < 7; j3++)
                if (!det3(va[j1], va[j2], va[j3], vb[j1], vb[j2], vb[j3], vc[j1], vc[j2], vc[j3])) { ok = 0; break; }
            for (int j1 = 0; j1 < 4 && ok; j1++) for (int j2 = j1 + 1; j2 < 5 && ok; j2++) for (int j3 = j2 + 1; j3 < 6 && ok; j3++) for (int j4 = j3 + 1; j4 < 7; j4++) {
                uint8_t M[4][4] = {{r0[j1], r0[j2], r0[j3], r0[j4]}, {va[j1], va[j2], va[j3], va[j4]}, {vb[j1], vb[j2], vb[j3], vb[j4]}, {vc[j1], vc[j2], vc[j3], vc[j4]}};
                if (!det4(M)) { ok = 0; break; }
            }
            if (ok) {
                if (nsol < max_out) {
                    uint8_t *dst = out + nsol * 28;
                    memcpy(dst, r0, 7); memcpy(dst + 7, va, 7); memcpy(dst + 14, vb, 7); memcpy(dst + 21, vc, 7);
                }
                nsol++;
            }
        }
    }
    free(nbrs); free(pool.rows); return nsol;
}

static void inv4(const uint8_t M[4][4], uint8_t Out[4][4]) {
    uint8_t A[4][8];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) { A[r][c] = M[r][c]; A[r][4 + c] = (r == c) ? 1 : 0; }
    for (int c = 0; c < 4; c++) {
        int piv = c; while (!A[piv][c]) piv++;
        if (piv != c) for (int j = 0; j < 8; j++) { uint8_t t = A[c][j]; A[c][j] = A[piv][j]; A[piv][j] = t; }
        uint8_t ip = INV[A[c][c]];
        for (int j = c; j < 8; j++) A[c][j] = MUL[ip][A[c][j]];
        for (int r = 0; r < 4; r++) if (r != c && A[r][c]) {
            uint8_t f = A[r][c]; for (int j = c; j < 8; j++) A[r][j] ^= MUL[f][A[c][j]];
        }
    }
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) Out[r][c] = A[r][4 + c];
}
static void sort6(uint16_t a[6]) {
    for (int i = 1; i < 6; i++) { uint16_t v = a[i]; int j = i - 1; while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
}

void pgamma_canon_and_aut_11(const uint8_t G_in[44], uint16_t best_out[6], int32_t aut_out[2]) {
    init_u();
    uint8_t G[4][11];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 11; c++) G[r][c] = G_in[r * 11 + c];
    int first = 1, first_pgl = 1;
    uint16_t best[6] = {0}, best_pgl[6] = {0};
    int aut_pgl = 0, aut_pgamma = 0;
    /* Find canonical minimum across all 4 Frobenius powers (PGammaL) and independently at e == 0 (PGL) */
    for (int e = 0; e < 4; e++) {
        for (int i0 = 0; i0 < 11; i0++) for (int i1 = 0; i1 < 11; i1++) if (i1 != i0)
        for (int i2 = 0; i2 < 11; i2++) if (i2 != i0 && i2 != i1)
        for (int i3 = 0; i3 < 11; i3++) if (i3 != i0 && i3 != i1 && i3 != i2) {
            uint8_t B[4][4], Bi[4][4], C[4][11];
            int idx4[4] = {i0, i1, i2, i3};
            for (int r = 0; r < 4; r++) for (int k = 0; k < 4; k++) B[r][k] = G[r][idx4[k]];
            inv4(B, Bi);
            for (int r = 0; r < 4; r++) for (int c = 0; c < 11; c++) {
                uint8_t s = 0; for (int k = 0; k < 4; k++) s ^= MUL[Bi[r][k]][G[k][c]]; C[r][c] = s;
            }
            for (int i4 = 0; i4 < 11; i4++) {
                if (i4 == i0 || i4 == i1 || i4 == i2 || i4 == i3) continue;
                uint8_t iv[4] = {INV[C[0][i4]], INV[C[1][i4]], INV[C[2][i4]], INV[C[3][i4]]};
                uint16_t rem[6]; int rc = 0;
                for (int j = 0; j < 11; j++) {
                    if (j == i0 || j == i1 || j == i2 || j == i3 || j == i4) continue;
                    uint8_t c0 = INV[MUL[iv[0]][C[0][j]]];
                    uint8_t x1 = MUL[c0][MUL[iv[1]][C[1][j]]];
                    uint8_t x2 = MUL[c0][MUL[iv[2]][C[2][j]]];
                    uint8_t x3 = MUL[c0][MUL[iv[3]][C[3][j]]];
                    rem[rc++] = (uint16_t)((x1 << 8) | (x2 << 4) | x3);
                }
                sort6(rem);
                if (first) { memcpy(best, rem, 12); first = 0; aut_pgamma = 1; }
                else {
                    int cmp = memcmp(rem, best, 12);
                    if (cmp < 0) { memcpy(best, rem, 12); aut_pgamma = 1; }
                    else if (cmp == 0) { aut_pgamma++; }
                }
                if (e == 0) {
                    if (first_pgl) { memcpy(best_pgl, rem, 12); first_pgl = 0; aut_pgl = 1; }
                    else {
                        int cmp0 = memcmp(rem, best_pgl, 12);
                        if (cmp0 < 0) { memcpy(best_pgl, rem, 12); aut_pgl = 1; }
                        else if (cmp0 == 0) { aut_pgl++; }
                    }
                }
            }
        }
        for (int r = 0; r < 4; r++) for (int c = 0; c < 11; c++) G[r][c] = SQ[G[r][c]];
    }
    memcpy(best_out, best, 12);
    aut_out[0] = aut_pgl;
    aut_out[1] = aut_pgamma;
}
"""


def main() -> None:
    t0 = time.time()
    c_p = Path("src/ququad_qmds/_uniq_11_3_5.c")
    so_p = Path("src/ququad_qmds/_uniq_11_3_5.dylib")
    c_p.write_text(C_UNIQ)
    subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.dump_all_m7.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int]
    lib.dump_all_m7.restype = ctypes.c_int
    lib.pgamma_canon_and_aut_11.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_int32)]

    all_sols = []
    for r0 in canonical_r0_cases(7):
        perms = stab_perms(r0)
        buf = np.zeros(2000 * 28, dtype=np.uint8)
        n = lib.dump_all_m7(
            np.array(r0, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(perms),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 2000,
        )
        assert n < 2000
        for i in range(n):
            all_sols.append((r0, buf[i * 28 : (i + 1) * 28].reshape(4, 7).copy()))

    sdims = set()
    uniq_classes: dict[tuple[int, ...], int] = {}
    aut_pgl_set = set()
    aut_pgamma_set = set()
    for _, A in all_sols:
        G = np.ascontiguousarray(np.hstack([np.eye(4, dtype=np.uint8), A]), dtype=np.uint8)
        sdims.add(check_grs_schur_dim(G))
        out6 = np.zeros(6, dtype=np.uint16)
        aut2 = np.zeros(2, dtype=np.int32)
        lib.pgamma_canon_and_aut_11(
            G.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out6.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            aut2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        key = tuple(int(x) for x in out6)
        uniq_classes[key] = uniq_classes.get(key, 0) + 1
        aut_pgl_set.add(int(aut2[0]))
        aut_pgamma_set.add(int(aut2[1]))

    assert len(all_sols) == 1808
    assert sdims == {10}
    assert len(uniq_classes) == 1
    assert aut_pgl_set == {6}
    assert aut_pgamma_set == {6}

    payload = {
        "total_canonical_sols": len(all_sols),
        "schur_square_dims": sorted(sdims),
        "distinct_pgammal_classes": len(uniq_classes),
        "unique_canon_key": list(next(iter(uniq_classes.keys()))),
        "aut_pgl_order": sorted(aut_pgl_set)[0],
        "aut_pgammal_order": sorted(aut_pgamma_set)[0],
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("results/classify_11_3_5_uniqueness.json").write_text(json.dumps(payload, indent=2))
    print(f"VERIFIED ALL {len(all_sols)} solutions: schur_dims={sdims}, distinct_PGammaL_classes=1, |Aut_PGL|=6, |Aut_PGammaL|=6 ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
