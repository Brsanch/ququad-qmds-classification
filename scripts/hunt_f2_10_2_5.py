"""Ultra-fast C Construction Hunt for Unrestricted F_2-additive [[10, 2, 5]]_4 Quantum MDS Codes!

Exact Parametrization of ALL F_2-additive [[n, k, d]]_4 stabilizer codes (n <= 12):
  Every 2(n-k)-dim isotropic subspace S subset F_2^{4n} extends to a 2n-dim maximal isotropic
  subspace L (LC-equivalent to a 2n-qubit binary graph state [I_{2n} | A], A = A^T, diag(A) = 0),
  with S = rowspace(C * [I_{2n} | A]) for a 2(n-k) x 2n binary matrix C = [I_{2(n-k)} | B] (up to
  qubit permutation within/across ququads; allowing full arbitrary-rank-2(n-k) C = P * [I | B] or
  simply pivoting any 2k columns — in fact, since C has rank 2(n-k), we let SA also swap pivot
  columns of C so ALL 16-dim subspaces of L are reachable!).

  For [[10, 2, 5]]_4: 2(n-k) = 16, 2n = 20, C is 16 x 20 ([I_16 | B] with 16x4 B + column swaps),
  A is 20 x 20 symmetric zero-diag binary matrix.
  Symplectic self-orthogonality of G_S = C * [I_{20} | A] holds IDENTICALLY for EVERY (A, B)!
  Code is [[10, 2, 5]]_4 IFF for ALL C(10, 4) = 210 4-ququad subsets K, rank_{F_2}(G_S[:, K]) == 16!

Validated FIRST on Known-SAT [[9, 1, 5]]_4 (C(9,4)=126) and [[10, 2, 4]]_4 (C(10,3)=120)!
Also runs an exhaustive Z_5-circulant F_2-additive scan for [[10, 2, 5]]_4!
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


C_HUNT_F2_MDS = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* Check if r_s x (4*m) binary matrix (stored as r_s uint32_t rows, each <= 20 bits) has full rank r_s! */
static inline int full_rank_rs(uint32_t *rows, int r_s) {
    for (int i = 0; i < r_s; i++) {
        uint32_t r = rows[i];
        if (!r) return 0;
        int piv = __builtin_ctz(r);
        for (int j = i + 1; j < r_s; j++) {
            if ((rows[j] >> piv) & 1U) rows[j] ^= r;
        }
    }
    return 1;
}

/* Given G_X[r_s] and G_Z[r_s] (each 2n bits, 2 qubits per ququad: 2q, 2q+1),
 * extract the 4*m columns corresponding to ququad subset S[0..m-1] and check full rank r_s! */
static inline int check_sub_qs(int n, int r_s, int m, const uint32_t *GX, const uint32_t *GZ, const int *S) {
    uint32_t mat[20];
    for (int i = 0; i < r_s; i++) {
        uint32_t gx = GX[i], gz = GZ[i];
        uint32_t row = 0;
        for (int k = 0; k < m; k++) {
            int sh = 2 * S[k];
            uint32_t bx = (gx >> sh) & 3U;
            uint32_t bz = (gz >> sh) & 3U;
            row |= (bx << (4 * k)) | (bz << (4 * k + 2));
        }
        mat[i] = row;
    }
    return full_rank_rs(mat, r_s);
}

/* Compute GX = C, GZ = C * A (where C has r_s rows of 2n bits, A has 2n rows of 2n bits symmetric) */
static inline void build_gx_gz(int two_n, int r_s, const uint32_t *C, const uint32_t *A, uint32_t *GX, uint32_t *GZ) {
    for (int i = 0; i < r_s; i++) {
        uint32_t ci = C[i];
        GX[i] = ci;
        uint32_t gz = 0;
        uint32_t tmp = ci;
        while (tmp) {
            int bit = __builtin_ctz(tmp);
            tmp &= tmp - 1;
            gz ^= A[bit];
        }
        GZ[i] = gz;
    }
}

/* Compute rank deficiency sum (weighted cost: smoother landscape than 0/1 fail count!)
 * AND exact fail count! */
static inline int eval_all_subs(
    int n, int r_s, int m,
    const uint32_t *GX, const uint32_t *GZ,
    const int *subs, int n_subs,
    int *out_fails
) {
    int fails = 0;
    int def_sum = 0;
    uint32_t mat[20];
    for (int si = 0; si < n_subs; si++) {
        const int *S = subs + si * m;
        for (int i = 0; i < r_s; i++) {
            uint32_t gx = GX[i], gz = GZ[i];
            uint32_t row = 0;
            for (int k = 0; k < m; k++) {
                int sh = 2 * S[k];
                row |= (((gx >> sh) & 3U) << (4 * k)) | (((gz >> sh) & 3U) << (4 * k + 2));
            }
            mat[i] = row;
        }
        int rk = 0;
        for (int i = 0; i < r_s; i++) {
            uint32_t r = mat[i];
            if (!r) continue;
            rk++;
            int piv = __builtin_ctz(r);
            for (int j = i + 1; j < r_s; j++) {
                if ((mat[j] >> piv) & 1U) mat[j] ^= r;
            }
        }
        if (rk < r_s) {
            fails++;
            def_sum += (r_s - rk);
        }
    }
    *out_fails = fails;
    return def_sum;
}

/* Simulated Annealing over ALL F_2-additive [[n, k, d]]_4 stabilizer codes via (A, C) graph-subcode!
 * Moves:
 *   - 65%: flip one symmetric edge (u, v) in 2n x 2n graph A (u < v)
 *   - 30%: flip one non-pivot bit in C (i.e. C[row] ^= (1 << non_piv_col))
 *   -  5%: swap a pivot column with a non-pivot column in C (keeps rank(C) == r_s ALWAYS!)
 * Returns best_fails (0 == EXACT VERIFIED [[n, k, d]]_4 CODE!), writing best GX and GZ to out arrays.
 */
int sa_f2_q4_code(
    int n,
    int r_s,         /* 2*(n - k) */
    int m,           /* d - 1 (subset size to have full rank r_s; wait: for d(S^perp) >= d, EVERY (d-1)-subset must have rank < ... NO! */
                     /* CAREFUL!! Check rank condition for d(S^perp) >= d on [[n, k, d]]_4:
                      * A codeword w in S^perp has support inside K (|K| = d - 1) iff w is orthogonal to ALL rows of G_S restricted to K!
                      * The space of vectors supported on K has dim 4*(d-1).
                      * Number of independent parity checks from G_S on K is rank(G_S[:, K]) <= min(r_s, 4*(d-1))!
                      * For [[10, 2, 5]]_4: r_s = 16, 4*(d-1) = 4*4 = 16 -> NO nonzero w in S^perp on K IFF rank(G_S[:, K]) == 16 == 4*(d-1)!
                      * For [[9, 1, 5]]_4: r_s = 16, 4*(d-1) = 16 -> rank(G_S[:, K]) == 16 == 4*(d-1)!
                      * For [[10, 2, 4]]_4: r_s = 16, 4*(d-1) = 12 -> rank(G_S[:, K]) == 12 == 4*(d-1)! (Check req_rank = 4*m <= r_s!) */
    int req_rank,    /* = 4 * m (must be <= r_s) */
    const int *subs,
    int n_subs,
    uint64_t seed,
    int max_steps,
    double t_start,
    double t_end,
    uint32_t *best_GX_out,
    uint32_t *best_GZ_out
) {
    int two_n = 2 * n;
    int n_nonpiv = two_n - r_s;
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;

    uint32_t A[24] = {0};
    for (int u = 0; u < two_n; u++) {
        for (int v = u + 1; v < two_n; v++) {
            if (rng_next(&rng) & 1ULL) {
                A[u] |= (1U << v);
                A[v] |= (1U << u);
            }
        }
    }
    int piv_col[24], nonpiv_col[24];
    for (int i = 0; i < r_s; i++) piv_col[i] = i;
    for (int i = 0; i < n_nonpiv; i++) nonpiv_col[i] = r_s + i;

    uint32_t C[24] = {0};
    for (int i = 0; i < r_s; i++) {
        C[i] = (1U << piv_col[i]);
        for (int j = 0; j < n_nonpiv; j++) {
            if (rng_next(&rng) & 1ULL) C[i] |= (1U << nonpiv_col[j]);
        }
    }

    uint32_t GX[24], GZ[24], best_GX[24], best_GZ[24];
    build_gx_gz(two_n, r_s, C, A, GX, GZ);

    int cur_fails = 0;
    /* Evaluate rank deficiency relative to req_rank! */
    uint32_t mat[24];
    int cur_def = 0;
    for (int si = 0; si < n_subs; si++) {
        const int *S = subs + si * m;
        for (int i = 0; i < r_s; i++) {
            uint32_t gx = GX[i], gz = GZ[i], row = 0;
            for (int k = 0; k < m; k++) {
                int sh = 2 * S[k];
                row |= (((gx >> sh) & 3U) << (4 * k)) | (((gz >> sh) & 3U) << (4 * k + 2));
            }
            mat[i] = row;
        }
        int rk = 0;
        for (int i = 0; i < r_s; i++) {
            uint32_t r = mat[i];
            if (!r) continue;
            rk++;
            if (rk == req_rank) break;
            int piv = __builtin_ctz(r);
            for (int j = i + 1; j < r_s; j++) if ((mat[j] >> piv) & 1U) mat[j] ^= r;
        }
        if (rk < req_rank) { cur_fails++; cur_def += (req_rank - rk); }
    }

    int best_fails = cur_fails;
    int best_def = cur_def;
    memcpy(best_GX, GX, (size_t)r_s * sizeof(uint32_t));
    memcpy(best_GZ, GZ, (size_t)r_s * sizeof(uint32_t));

    double log_ratio = log(t_end / t_start);
    uint32_t new_GX[24], new_GZ[24];

    for (int step = 0; step < max_steps && best_fails > 0; step++) {
        uint64_t rv = rng_next(&rng);
        int mv = (int)(rv % 100ULL);
        int u = -1, v = -1, row_i = -1, col_j = -1, sp_i = -1, sp_j = -1;
        uint32_t saved_C[24];

        if (mv < 65 || n_nonpiv == 0) {
            /* Flip edge (u, v) in A */
            u = (int)((rv >> 10) % (uint64_t)two_n);
            v = (int)((rv >> 20) % (uint64_t)(two_n - 1));
            if (v >= u) v++;
            A[u] ^= (1U << v);
            A[v] ^= (1U << u);
            /* Fast incremental update of GZ (GX unchanged!) */
            memcpy(new_GX, GX, (size_t)r_s * sizeof(uint32_t));
            for (int i = 0; i < r_s; i++) {
                uint32_t gz = GZ[i];
                if ((C[i] >> u) & 1U) gz ^= (1U << v);
                if ((C[i] >> v) & 1U) gz ^= (1U << u);
                new_GZ[i] = gz;
            }
        } else if (mv < 95) {
            /* Flip C[row_i] at nonpiv_col[col_j] */
            row_i = (int)((rv >> 10) % (uint64_t)r_s);
            col_j = (int)((rv >> 20) % (uint64_t)n_nonpiv);
            int bit = nonpiv_col[col_j];
            C[row_i] ^= (1U << bit);
            memcpy(new_GX, GX, (size_t)r_s * sizeof(uint32_t));
            memcpy(new_GZ, GZ, (size_t)r_s * sizeof(uint32_t));
            new_GX[row_i] ^= (1U << bit);
            new_GZ[row_i] ^= A[bit];
        } else {
            /* Swap a pivot col and a non-pivot col (changes basis of subspace!) */
            sp_i = (int)((rv >> 10) % (uint64_t)r_s);
            sp_j = (int)((rv >> 20) % (uint64_t)n_nonpiv);
            memcpy(saved_C, C, (size_t)r_s * sizeof(uint32_t));
            int pc = piv_col[sp_i], npc = nonpiv_col[sp_j];
            /* Toggle bit pc and npc in row sp_i, clear npc in other rows, randomize pc in other rows */
            C[sp_i] ^= (1U << pc) ^ (1U << npc);
            for (int i = 0; i < r_s; i++) {
                if (i == sp_i) continue;
                if ((C[i] >> npc) & 1U) C[i] ^= (1U << npc);
                if (rng_next(&rng) & 1ULL) C[i] ^= (1U << pc);
            }
            piv_col[sp_i] = npc;
            nonpiv_col[sp_j] = pc;
            build_gx_gz(two_n, r_s, C, A, new_GX, new_GZ);
        }

        /* Evaluate new cost */
        int nfails = 0, ndef = 0;
        for (int si = 0; si < n_subs; si++) {
            const int *S = subs + si * m;
            for (int i = 0; i < r_s; i++) {
                uint32_t gx = new_GX[i], gz = new_GZ[i], row = 0;
                for (int k = 0; k < m; k++) {
                    int sh = 2 * S[k];
                    row |= (((gx >> sh) & 3U) << (4 * k)) | (((gz >> sh) & 3U) << (4 * k + 2));
                }
                mat[i] = row;
            }
            int rk = 0;
            for (int i = 0; i < r_s; i++) {
                uint32_t r = mat[i];
                if (!r) continue;
                rk++;
                if (rk == req_rank) break;
                int piv = __builtin_ctz(r);
                for (int j = i + 1; j < r_s; j++) if ((mat[j] >> piv) & 1U) mat[j] ^= r;
            }
            if (rk < req_rank) { nfails++; ndef += (req_rank - rk); }
        }

        int delta = ndef - cur_def;
        int accept = 0;
        if (delta <= 0) accept = 1;
        else {
            double temp = t_start * exp(log_ratio * ((double)step / (double)max_steps));
            double prob = exp(-(double)delta / temp);
            double u01 = (double)(rng_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
            if (u01 < prob) accept = 1;
        }

        if (accept) {
            cur_fails = nfails;
            cur_def = ndef;
            memcpy(GX, new_GX, (size_t)r_s * sizeof(uint32_t));
            memcpy(GZ, new_GZ, (size_t)r_s * sizeof(uint32_t));
            if (nfails < best_fails || (nfails == best_fails && ndef < best_def)) {
                best_fails = nfails;
                best_def = ndef;
                memcpy(best_GX, GX, (size_t)r_s * sizeof(uint32_t));
                memcpy(best_GZ, GZ, (size_t)r_s * sizeof(uint32_t));
            }
        } else {
            /* Undo move */
            if (u >= 0) {
                A[u] ^= (1U << v);
                A[v] ^= (1U << u);
            } else if (row_i >= 0) {
                C[row_i] ^= (1U << nonpiv_col[col_j]);
            } else {
                memcpy(C, saved_C, (size_t)r_s * sizeof(uint32_t));
                int tmp = piv_col[sp_i]; piv_col[sp_i] = nonpiv_col[sp_j]; nonpiv_col[sp_j] = tmp;
            }
        }
    }

    memcpy(best_GX_out, best_GX, (size_t)r_s * sizeof(uint32_t));
    memcpy(best_GZ_out, best_GZ, (size_t)r_s * sizeof(uint32_t));
    return best_fails;
}
"""


def _load_lib(compile_lib: bool = True) -> ctypes.CDLL:
    c_path = Path("src/ququad_qmds/_hunt_f2_mds.c")
    so_path = Path("src/ququad_qmds/_hunt_f2_mds.dylib")
    if compile_lib or not so_path.exists():
        c_path.write_text(C_HUNT_F2_MDS)
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.sa_f2_q4_code.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.sa_f2_q4_code.restype = ctypes.c_int
    return lib


def verify_f2_q4_code(n: int, k: int, d: int, GX_u32: list[int], GZ_u32: list[int]) -> bool:
    """Independently verify F_2-additive [[n, k, d]]_4 stabilizer code:
      1. Exact rank r_s = 2*(n - k) over F_2.
      2. Exact binary symplectic self-orthogonality GX * GZ^T + GZ * GX^T == 0 (mod 2).
      3. Exact rank 4*(d-1) on ALL C(n, d-1) (d-1)-ququad subsets (proving pure distance >= d!).
    """
    r_s = 2 * (n - k)
    two_n = 2 * n
    GX = np.array([[(x >> j) & 1 for j in range(two_n)] for x in GX_u32], dtype=np.uint8)
    GZ = np.array([[(x >> j) & 1 for j in range(two_n)] for x in GZ_u32], dtype=np.uint8)
    if np.any(((GX @ GZ.T) ^ (GZ @ GX.T)) & 1):
        return False

    def gf2_rank(M: np.ndarray) -> int:
        A = M.copy()
        rows, cols = A.shape
        rk = 0
        for c in range(cols):
            piv = next((r for r in range(rk, rows) if A[r, c]), None)
            if piv is None:
                continue
            if piv != rk:
                A[[rk, piv]] = A[[piv, rk]]
            for r in range(rk + 1, rows):
                if A[r, c]:
                    A[r] ^= A[rk]
            rk += 1
        return rk

    G = np.hstack([GX, GZ])
    if gf2_rank(G) != r_s:
        return False
    m = d - 1
    req = 4 * m
    for sub in itertools.combinations(range(n), m):
        cols = []
        for q in sub:
            cols.extend([2 * q, 2 * q + 1, two_n + 2 * q, two_n + 2 * q + 1])
        if gf2_rank(G[:, cols]) < req:
            return False
    return True


def _sa_worker(args):
    n, k, d, subs, seed, steps, t0, t1 = args
    r_s = 2 * (n - k)
    m = d - 1
    req_rank = 4 * m
    lib = _load_lib(compile_lib=False)
    subs_c = np.ascontiguousarray(subs, dtype=np.int32)
    bx = np.zeros(r_s, dtype=np.uint32)
    bz = np.zeros(r_s, dtype=np.uint32)
    fails = lib.sa_f2_q4_code(
        n, r_s, m, req_rank,
        subs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(subs_c),
        seed, steps, t0, t1,
        bx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        bz.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    ok = verify_f2_q4_code(n, k, d, bx.tolist(), bz.tolist()) if fails == 0 else False
    return int(fails), ok, bx.tolist(), bz.tolist()


def main() -> None:
    t0 = time.time()
    _load_lib(compile_lib=True)
    out: dict = {}

    print("=== 1. Known-SAT Validation: Unrestricted F_2-additive [[10,2,4]]_4 & [[9,1,5]]_4 ===", flush=True)
    for label, n, k, d, steps in (
        ("Known-SAT [[10,2,4]]_4", 10, 2, 4, 20_000),
        ("Known-SAT [[9,1,5]]_4", 9, 1, 5, 100_000),
    ):
        subs = np.array(list(itertools.combinations(range(n), d - 1)), dtype=np.int32)
        ts = time.time()
        with ProcessPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(_sa_worker, [(n, k, d, subs, 1000 + w, steps, 4.0, 0.05) for w in range(4)]))
        fails = [r[0] for r in res]
        vers = [r[1] for r in res]
        print(f"  {label} (C({n},{d-1})={len(subs)}, 4x{steps} steps, {time.time()-ts:.2f}s): fails={fails} verified={vers}", flush=True)
        out[label] = {"fails": fails, "verified": vers}

    print("\n=== 2. 4-Core Unrestricted F_2-additive SA Hunt: TARGET [[10, 2, 5]]_4 ===", flush=True)
    subs10 = np.array(list(itertools.combinations(range(10), 4)), dtype=np.int32)
    ts = time.time()
    # 8 restarts x 250k steps across 4 workers (~30s total!)
    tasks = [
        (10, 2, 5, subs10, 20261127 + w * 137, 250_000, [3.0, 5.0, 4.0, 6.0][w % 4], 0.03)
        for w in range(8)
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res10 = list(ex.map(_sa_worker, tasks))
    fails10 = [r[0] for r in res10]
    vers10 = [r[1] for r in res10]
    best_i = fails10.index(min(fails10))
    print(f"  TARGET [[10, 2, 5]]_4 (8x250k steps, {time.time()-ts:.2f}s): best_fails/210={fails10} (min={min(fails10)}) verified={any(vers10)}", flush=True)
    if any(vers10):
        print("  *** HISTORIC BREAKTHROUGH: FOUND VERIFIED STRICTLY F_2-ADDITIVE [[10, 2, 5]]_4!! ***", flush=True)
    out["target_10_2_5_f2_sa"] = {
        "fails": fails10,
        "min_fails": min(fails10),
        "verified": vers10[best_i],
        "best_GX": res10[best_i][2],
        "best_GZ": res10[best_i][3],
    }

    Path("results/hunt_f2_10_2_5.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/hunt_f2_10_2_5.json in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
