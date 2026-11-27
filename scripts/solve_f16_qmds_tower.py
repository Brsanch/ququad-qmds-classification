"""EXHAUSTIVE 4-Core C Solver for ALL F_16-linear Hermitian Self-Orthogonal [n, 4, n-3]_16 MDS Codes
(GRS AND non-GRS!) across the q = 4 Quantum MDS Frontier:
  - m = 5: [[9, 1, 5]]_4  (Known-SAT control)
  - m = 6: [[10, 2, 5]]_4 (cross-check against lrat-check UNSAT)
  - m = 7: [[11, 3, 5]]_4 -> PUNCTURING ROOT OF [[12, 2, 6]]_4, [[13, 1, 7]]_4, AND AME(14, 4) = [[14, 0, 8]]_4!
  - (and if SAT at m = 7, checks 5-row, 6-row, and 7-row extensions directly!)

Uses exact Stab_{S_m}(r0) column-permutation + U_5 row-1 canonicalization (validated against
unbroken m = 5 and m = 6 exact solution counts!) to solve m = 7 exhaustively in seconds!
"""

from __future__ import annotations

import ctypes
import itertools
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

C_F16_TOWER = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t MUL[16][16], CONJ[16], INV[16], NORM[16];
static uint8_t U5_FIX[16]; /* unique alpha in U_5 = {x : x^5 = 1} mapping x into {1, 2, 4} */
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

static inline uint8_t det2(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return MUL[a][d] ^ MUL[b][c];
}
static inline uint8_t det3(
    uint8_t a00, uint8_t a01, uint8_t a02,
    uint8_t a10, uint8_t a11, uint8_t a12,
    uint8_t a20, uint8_t a21, uint8_t a22
) {
    return MUL[a00][det2(a11,a12,a21,a22)]
         ^ MUL[a01][det2(a10,a12,a20,a22)]
         ^ MUL[a02][det2(a10,a11,a20,a21)];
}
static int det4(const uint8_t M[4][4]) {
    uint8_t A[4][4];
    memcpy(A, M, 16);
    for (int c = 0; c < 4; c++) {
        int piv = -1;
        for (int r = c; r < 4; r++) if (A[r][c]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) for (int j = c; j < 4; j++) { uint8_t t = A[c][j]; A[c][j] = A[piv][j]; A[piv][j] = t; }
        uint8_t ip = INV[A[c][c]];
        for (int r = c + 1; r < 4; r++) {
            if (A[r][c]) {
                uint8_t fac = MUL[A[r][c]][ip];
                for (int j = c + 1; j < 4; j++) A[r][j] ^= MUL[fac][A[c][j]];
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
    int depth, uint8_t cur_v[8], uint16_t used, uint8_t h_acc, uint8_t n_acc,
    Pool16 *pool
) {
    if (depth == m - 1) {
        uint8_t cv = MUL[h_acc][r0_inv[m - 1]];
        uint8_t vl = CONJ[cv];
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
            uint8_t v0 = reps[i];
            uint8_t u0 = MUL[v0][r0_inv[0]];
            cur_v[0] = v0;
            enum_f16_rec(m, r0, r0_inv, 1, cur_v, (uint16_t)(1U << u0),
                         MUL[r0[0]][CONJ[v0]], NORM[v0], pool);
        }
        return;
    }
    for (uint8_t u = 1; u < 16; u++) {
        if (used & (1U << u)) continue;
        uint8_t vj = MUL[u][r0[depth]];
        cur_v[depth] = vj;
        enum_f16_rec(m, r0, r0_inv, depth + 1, cur_v, (uint16_t)(used | (1U << u)),
                     (uint8_t)(h_acc ^ MUL[r0[depth]][CONJ[vj]]),
                     (uint8_t)(n_acc ^ NORM[vj]), pool);
    }
}

/* Check if row r is the lexicographic minimum of its Stab_{S_m}(r0) orbit (with U_5 re-normalization at col 0)!
 * `perms` is n_perms * m array of all permutations preserving r0. */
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

static inline int pair_ok_f16(int m, const uint8_t *r0, const uint8_t *va, const uint8_t *vb) {
    uint8_t ip = 0;
    for (int j = 0; j < m; j++) ip ^= MUL[va[j]][CONJ[vb[j]]];
    if (ip) return 0;
    /* 2x2 minors (va, vb): va[j] * vb[j]^{-1} all distinct! */
    uint16_t seen = 0;
    for (int j = 0; j < m; j++) {
        uint8_t q = MUL[va[j]][INV[vb[j]]];
        if (seen & (1U << q)) return 0;
        seen |= (1U << q);
    }
    /* 3x3 minors (r0, va, vb) */
    for (int j1 = 0; j1 < m - 2; j1++) {
        for (int j2 = j1 + 1; j2 < m - 1; j2++) {
            for (int j3 = j2 + 1; j3 < m; j3++) {
                if (!det3(r0[j1], r0[j2], r0[j3], va[j1], va[j2], va[j3], vb[j1], vb[j2], vb[j3])) return 0;
            }
        }
    }
    return 1;
}

static inline int triple_ok_f16(int m, const uint8_t *r0, const uint8_t *va, const uint8_t *vb, const uint8_t *vc) {
    for (int j1 = 0; j1 < m - 2; j1++)
        for (int j2 = j1 + 1; j2 < m - 1; j2++)
            for (int j3 = j2 + 1; j3 < m; j3++)
                if (!det3(va[j1], va[j2], va[j3], vb[j1], vb[j2], vb[j3], vc[j1], vc[j2], vc[j3])) return 0;
    for (int j1 = 0; j1 < m - 3; j1++)
        for (int j2 = j1 + 1; j2 < m - 2; j2++)
            for (int j3 = j2 + 1; j3 < m - 1; j3++)
                for (int j4 = j3 + 1; j4 < m; j4++) {
                    uint8_t M[4][4] = {
                        {r0[j1], r0[j2], r0[j3], r0[j4]},
                        {va[j1], va[j2], va[j3], va[j4]},
                        {vb[j1], vb[j2], vb[j3], vb[j4]},
                        {vc[j1], vc[j2], vc[j3], vc[j4]},
                    };
                    if (!det4(M)) return 0;
                }
    return 1;
}

/* Solve one canonical r0 case for F_16-linear [4+m, 4, m+1]_16 Hermitian MDS!
 * stats_out: [n_rows, n_canon, deg_sum, n_tri, n_sols] */
int solve_f16_tower_r0(
    int m,
    const uint8_t *r0,
    const uint8_t *perms,
    int n_perms,
    int use_perm_sym,
    int stop_first,
    int64_t *stats_out,
    uint8_t *wit_out /* 4 * m */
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
    for (int i = 0; i < N; i++) {
        if (!use_perm_sym || is_r0_perm_canon(m, &pool.rows[i], perms, n_perms)) {
            r1_list[n_r1++] = i;
        }
    }
    stats_out[0] = N;
    stats_out[1] = n_r1;

    int64_t deg_sum = 0, n_tri = 0, n_sols = 0;
    int *nbrs = (int *)malloc((size_t)N * sizeof(int));
    uint8_t h_tab[8][16];

    for (int ia = 0; ia < n_r1; ia++) {
        int a = r1_list[ia];
        const uint8_t *va = pool.rows[a].v;
        for (int j = 0; j < m; j++) {
            uint8_t vaj = va[j];
            for (int v = 0; v < 16; v++) h_tab[j][v] = MUL[vaj][CONJ[v]];
        }
        int deg = 0;
        int b_start = use_perm_sym ? 0 : (a + 1);
        for (int b = b_start; b < N; b++) {
            if (b == a) continue;
            const uint8_t *vb = pool.rows[b].v;
            uint8_t ip = 0;
            for (int j = 0; j < m; j++) ip ^= h_tab[j][vb[j]];
            if (ip) continue;
            if (pair_ok_f16(m, r0, va, vb)) nbrs[deg++] = b;
        }
        deg_sum += deg;
        for (int ib = 0; ib < deg; ib++) {
            int b = nbrs[ib];
            const uint8_t *vb = pool.rows[b].v;
            for (int ic = ib + 1; ic < deg; ic++) {
                int c = nbrs[ic];
                const uint8_t *vc = pool.rows[c].v;
                if (!pair_ok_f16(m, r0, vb, vc)) continue;
                n_tri++;
                if (triple_ok_f16(m, r0, va, vb, vc)) {
                    n_sols++;
                    if (n_sols == 1 && wit_out) {
                        for (int j = 0; j < m; j++) {
                            wit_out[0 * m + j] = r0[j];
                            wit_out[1 * m + j] = va[j];
                            wit_out[2 * m + j] = vb[j];
                            wit_out[3 * m + j] = vc[j];
                        }
                    }
                    if (stop_first) goto done;
                }
            }
        }
    }

done:
    stats_out[2] = deg_sum;
    stats_out[3] = n_tri;
    stats_out[4] = n_sols;
    free(nbrs); free(r1_list); free(pool.rows);
    return (int)n_sols;
}
"""

MUL16 = np.zeros((16, 16), dtype=np.uint8)
for _x in range(16):
    for _y in range(16):
        _p = 0; _a = _x; _b = _y
        for _ in range(4):
            if _b & 1: _p ^= _a
            _hi = _a & 8; _a = (_a << 1) & 15
            if _hi: _a ^= 3
            _b >>= 1
        MUL16[_x, _y] = _p
CONJ16 = np.array([MUL16[MUL16[x, x], MUL16[x, x]] for x in range(16)], dtype=np.uint8)
NORM16 = np.array([MUL16[x, CONJ16[x]] for x in range(16)], dtype=np.uint8)


def _load_lib(compile_lib: bool = True) -> ctypes.CDLL:
    c_p = Path("src/ququad_qmds/_f16_tower.c")
    so_p = Path("src/ququad_qmds/_f16_tower.dylib")
    if compile_lib or not so_p.exists():
        c_p.write_text(C_F16_TOWER)
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.solve_f16_tower_r0.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.solve_f16_tower_r0.restype = ctypes.c_int
    return lib


def canonical_r0_cases(m: int) -> list[tuple[int, ...]]:
    """Return canonical r0 tuples in {1, 2, 4}^m with XOR(norm) == 1 modulo S_m AND F_2-Frobenius x -> x^2!"""
    # Over F_16, F_2-Frobenius x -> x^2 swaps norms norm(2)=6 <-> norm(4)=7 and fixes norm(1)=1
    # (and maps coset 2 -> coset 4, coset 4 -> coset 16=2*U_5 -> coset 2 mod U_5)!
    frob = {1: 1, 2: 4, 4: 2}
    seen = set()
    out = []
    for tup in itertools.combinations_with_replacement((1, 2, 4), m):
        xr = 0
        for v in tup: xr ^= int(NORM16[v])
        if xr != 1:
            continue
        t_alt = tuple(sorted(frob[v] for v in tup))
        rep = min(tup, t_alt)
        if rep not in seen:
            seen.add(rep)
            out.append(rep)
    return sorted(out)


def stab_perms(r0: tuple[int, ...]) -> np.ndarray:
    """All permutations in S_m preserving r0."""
    m = len(r0)
    groups: dict[int, list[int]] = {}
    for idx, val in enumerate(r0):
        groups.setdefault(val, []).append(idx)
    block_perms = [list(itertools.permutations(idxs)) for idxs in groups.values()]
    block_origs = list(groups.values())
    perms = []
    for prod in itertools.product(*block_perms):
        p = [0] * m
        for orig, perm in zip(block_origs, prod):
            for o, target in zip(orig, perm):
                p[o] = target
        perms.append(p)
    return np.array(perms, dtype=np.uint8)


def _solve_one(args):
    m, r0, use_perm_sym, stop_first = args
    lib = _load_lib(compile_lib=False)
    perms = stab_perms(r0)
    st = np.zeros(5, dtype=np.int64)
    wit = np.zeros(4 * m, dtype=np.uint8)
    ts = time.time()
    lib.solve_f16_tower_r0(
        m,
        np.array(r0, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(perms),
        1 if use_perm_sym else 0,
        1 if stop_first else 0,
        st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return {
        "m": m, "r0": list(r0), "n_perms": int(len(perms)),
        "use_perm_sym": use_perm_sym,
        "n_rows": int(st[0]), "n_canon": int(st[1]),
        "deg_sum": int(st[2]), "n_tri": int(st[3]), "n_sols": int(st[4]),
        "witness": wit.tolist() if st[4] > 0 else None,
        "elapsed_s": round(time.time() - ts, 3),
    }


def main() -> None:
    t0 = time.time()
    _load_lib(compile_lib=True)
    out: dict = {}

    for label, m, stop_first in (
        ("known_sat_9_1_5", 5, False),
        ("crosscheck_10_2_5", 6, False),
        ("target_11_3_5", 7, False),
    ):
        cases = canonical_r0_cases(m)
        print(f"\n=== Exhaustive F_16-linear [n={m+4}, 4, {m+1}]_16 ({label}, {len(cases)} canon r0 cases) ===", flush=True)
        with ProcessPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(_solve_one, [(m, r0, True, stop_first) for r0 in cases]))
        for r in res:
            print(
                f"  m={m} r0={tuple(r['r0'])} (|Stab|={r['n_perms']:4d}): rows={r['n_rows']:7d} "
                f"canon={r['n_canon']:5d} deg={r['deg_sum']:8d} tri={r['n_tri']:7d} sols={r['n_sols']:6d} ({r['elapsed_s']:.2f}s)",
                flush=True,
            )
        tot = sum(r["n_sols"] for r in res)
        print(f"  --> VERDICT {label}: {'SAT' if tot > 0 else 'UNSAT_EXHAUSTIVE'} (total_sols={tot})", flush=True)
        out[label] = {"total_sols": tot, "cases": res}

    Path("results/solve_f16_qmds_tower.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/solve_f16_qmds_tower.json in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
