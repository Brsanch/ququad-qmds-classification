#!/usr/bin/env python3
"""
Exhaustive symplectic lifting of ALL 4,253 strictly non-F_16-linear symplectic
(10, 16^3, 8)_16 MDS codes (from PG(5, 4) classification) to F_4-linear [[11, 3, 5]]_4
and [[12, 2, 6]]_4 stabilizer codes.

Exact Lifting Criterion:
  Let S_3 subset F_4^{2n} (n = 8 for [[9,1,5]]_4 control, n = 10 for [[11,3,5]]_4 target)
  be an F_4-linear trace-symplectic self-orthogonal (n, 16^3, n-2)_16 MDS code in systematic
  form S_3 = [I_6 | M_3] (supported with I_6 on coordinates 1..3 and M_3 on coordinates 4..n).
  An F_4-linear trace-symplectic self-orthogonal (n+1, 16^4, n-2)_16 MDS code S_4 whose
  shortening at coordinate n+1 equals S_3 has the unique systematic form
      G_{S_4} = [ I_6   M_3   0 ]
                [  0     V   I_2 ]
  where V = (v_1, v_2)^T in F_4^{2 x 2(n-3)} satisfies:
    1. v_1, v_2 in Q := { v in F_4^{2(n-3)} : M_3 J_{2(n-3)} v^T = 0 }  (dim_{F_4} Q = 2(n-3) - 6 = 2n - 12);
    2. <v_1, v_2>_{symp} = 1 in F_4;
    3. Every nonzero v in span_{F_4}(v_1, v_2) satisfies dist_ququad(v, S_3) >= n - 3
       (equivalently every nonzero codeword of S_4 has ququad weight >= n - 2).

  Note: For n = 10, dim_{F_4}(Q) = 8, so |PG(Q)| = (4^8 - 1) / 3 = 21,845 projective points!
  Testing every point of PG(Q) against all 4,096 codewords of S_3 and checking all symplectic
  pairs in the surviving set P takes ~1 ms per (code, w) in C!

Controls (verified before target):
  1. Shortened non-F_16-linear [[9, 1, 5]]_4 witness (n = 8, dim Q = 4): MUST recover verified
     strictly non-F_16-linear [[9, 1, 5]]_4 lifts.
  2. Shortened F_16-linear G_11 [[11, 3, 5]]_4 witness (n = 10, dim Q = 8): MUST recover verified
     [[11, 3, 5]]_4 lifts (all C(11, 4) = 330 8x8 ranks == 8).
"""

from __future__ import annotations

import ctypes
import itertools
import json
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.classify_pg5_4_f4_m7 import (
    C_SOURCE as ARC_C_SOURCE,
    DET_T,
    GL2,
    I2,
    INV4,
    MUL4,
    SearchStats,
    build_f16_subalgebras,
    build_g2880,
    compile_c_lib,
    f4_rank,
    full_symplectic_weight_check_py,
    line_to_6x2,
    m2_unpack,
    prepare_orbits,
)

LIFT_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const uint8_t MUL4[4][4] = {
    {0,0,0,0}, {0,1,2,3}, {0,2,3,1}, {0,3,1,2}
};
static const uint8_t INV4[4] = {0, 1, 3, 2};

/* Pack a ququad vector of length <= 10 (each coord is 4 bits: x in bits 0..1, z in bits 2..3)
 * into uint64_t (40 bits for n=10). Two ququad vectors agree at coord j iff ((u^v) >> (4*j)) & 15 == 0.
 */
static inline int ququad_wt(uint64_t diff, int n) {
    int wt = 0;
    for (int j = 0; j < n; j++) {
        if ((diff >> (4 * j)) & 15ULL) wt++;
    }
    return wt;
}

static inline uint8_t symp_pair(uint64_t u, uint64_t v, int m) {
    uint8_t acc = 0;
    for (int j = 0; j < m; j++) {
        uint8_t cu = (uint8_t)((u >> (4 * j)) & 15ULL);
        uint8_t cv = (uint8_t)((v >> (4 * j)) & 15ULL);
        uint8_t ux = cu & 3, uz = cu >> 2;
        uint8_t vx = cv & 3, vz = cv >> 2;
        acc ^= MUL4[ux][vz] ^ MUL4[uz][vx];
    }
    return acc;
}

static inline uint64_t scale_vec(uint64_t u, uint8_t c, int m) {
    if (c == 0) return 0;
    if (c == 1) return u;
    uint64_t res = 0;
    for (int j = 0; j < m; j++) {
        uint8_t cu = (uint8_t)((u >> (4 * j)) & 15ULL);
        uint8_t nx = MUL4[c][cu & 3];
        uint8_t nz = MUL4[c][cu >> 2];
        res |= ((uint64_t)(nx | (nz << 2))) << (4 * j);
    }
    return res;
}

static inline uint64_t canon_proj(uint64_t v, int m) {
    for (int j = 0; j < m; j++) {
        uint8_t c = (uint8_t)((v >> (4 * j)) & 15ULL);
        if (c) {
            uint8_t lead = (c & 3) ? (c & 3) : (c >> 2);
            return scale_vec(v, INV4[lead], m);
        }
    }
    return 0;
}

/* Compute exact symplectic lift of an F_4-linear (n, 16^3, n-2)_16 symplectic code S_3 = [I_6 | M_3]
 * Input:
 *   n: code length (8 for [[9,1,5]]_4 control, 10 for [[11,3,5]]_4 target); m = n - 3.
 *   S3_rows: 6 x 2n uint8_t row-major matrix where first 6 cols are I_6 (coords 0..2: x0,z0,x1,z1,x2,z2)
 *            and remaining 2m cols are M_3 (coords 3..n-1: x3,z3,...,x_{n-1},z_{n-1}).
 *   max_lifts: max lifts to store in out_lifts (each lift = 2 uint64_t packed tail vectors v1, v2).
 * Output:
 *   *out_dim_q, *out_n_good_proj, *out_n_lifts, out_lifts[2 * i], out_lifts[2 * i + 1].
 */
void find_symplectic_lifts(
    int n,
    const uint8_t *S3_rows,
    int max_lifts,
    int *out_dim_q,
    int *out_n_good_proj,
    int *out_n_lifts,
    uint64_t *out_lifts
) {
    int m = n - 3;         /* 5 for n=8, 7 for n=10 */
    int cols = 2 * m;      /* 10 for n=8, 14 for n=10 */
    int min_wt = n - 3;    /* required dist(v, S_3) >= n - 3: 5 for n=8, 7 for n=10 */

    /* 1. Build 6 x (2m) parity-check matrix H_Q for Q = {v in F_4^{2m} : M_3 J_{2m} v^T = 0}.
     * In each ququad j (cols 2j, 2j+1): (x_j, z_j) J_2 (vx_j, vz_j)^T = x_j*vz_j + z_j*vx_j.
     * So H_Q[r, 2j] = M_3[r, 2j+1] = z_j, and H_Q[r, 2j+1] = M_3[r, 2j] = x_j.
     */
    uint8_t H[6][16];
    for (int r = 0; r < 6; r++) {
        for (int j = 0; j < m; j++) {
            uint8_t mx = S3_rows[r * (2 * n) + 6 + 2 * j];
            uint8_t mz = S3_rows[r * (2 * n) + 6 + 2 * j + 1];
            H[r][2 * j] = mz;
            H[r][2 * j + 1] = mx;
        }
    }

    /* RREF of H over F_4 to compute basis of Q */
    int piv_cols[6], is_piv[16] = {0};
    int rk = 0;
    for (int c = 0; c < cols && rk < 6; c++) {
        int piv = -1;
        for (int i = rk; i < 6; i++) if (H[i][c]) { piv = i; break; }
        if (piv < 0) continue;
        if (piv != rk) {
            for (int j = c; j < cols; j++) { uint8_t t = H[rk][j]; H[rk][j] = H[piv][j]; H[piv][j] = t; }
        }
        uint8_t inv = INV4[H[rk][c]];
        if (inv != 1) {
            for (int j = c; j < cols; j++) H[rk][j] = MUL4[H[rk][j]][inv];
        }
        for (int i = 0; i < 6; i++) {
            if (i != rk && H[i][c]) {
                uint8_t f = H[i][c];
                for (int j = c; j < cols; j++) H[i][j] ^= MUL4[f][H[rk][j]];
            }
        }
        piv_cols[rk++] = c;
        is_piv[c] = 1;
    }

    int dim_q = cols - rk;
    *out_dim_q = dim_q;
    int free_cols[16], nf = 0;
    for (int c = 0; c < cols; c++) if (!is_piv[c]) free_cols[nf++] = c;

    uint64_t q_basis[10];
    for (int k = 0; k < dim_q; k++) {
        uint8_t vec[16] = {0};
        int fc = free_cols[k];
        vec[fc] = 1;
        for (int i = 0; i < rk; i++) vec[piv_cols[i]] = H[i][fc];
        uint64_t packed = 0;
        for (int j = 0; j < m; j++) {
            uint8_t cell = vec[2 * j] | (uint8_t)(vec[2 * j + 1] << 2);
            packed |= ((uint64_t)cell) << (4 * j);
        }
        q_basis[k] = packed;
    }

    /* 2. Generate all 4,095 nonzero codewords of S_3, bucketed by weight on coords 0..2 (w123 in {1,2,3})!
     * Store only the tail (coords 3..n-1) as uint64_t.
     */
    uint64_t row_tail[6];
    for (int r = 0; r < 6; r++) {
        uint64_t packed = 0;
        for (int j = 0; j < m; j++) {
            uint8_t mx = S3_rows[r * (2 * n) + 6 + 2 * j];
            uint8_t mz = S3_rows[r * (2 * n) + 6 + 2 * j + 1];
            packed |= ((uint64_t)(mx | (mz << 2))) << (4 * j);
        }
        row_tail[r] = packed;
    }

    uint64_t cw_w1[64], cw_w2[768], cw_w3[3500];
    int n_w1 = 0, n_w2 = 0, n_w3 = 0;
    for (int mask = 1; mask < 4096; mask++) {
        uint8_t c0 = mask & 3, c1 = (mask >> 2) & 3;
        uint8_t c2 = (mask >> 4) & 3, c3 = (mask >> 6) & 3;
        uint8_t c4 = (mask >> 8) & 3, c5 = (mask >> 10) & 3;
        int w123 = ((c0 | c1) != 0) + ((c2 | c3) != 0) + ((c4 | c5) != 0);
        uint64_t tail = 0;
        if (c0) tail ^= scale_vec(row_tail[0], c0, m);
        if (c1) tail ^= scale_vec(row_tail[1], c1, m);
        if (c2) tail ^= scale_vec(row_tail[2], c2, m);
        if (c3) tail ^= scale_vec(row_tail[3], c3, m);
        if (c4) tail ^= scale_vec(row_tail[4], c4, m);
        if (c5) tail ^= scale_vec(row_tail[5], c5, m);
        if (w123 == 1) cw_w1[n_w1++] = tail;
        else if (w123 == 2) cw_w2[n_w2++] = tail;
        else cw_w3[n_w3++] = tail;
    }

    /* 3. Enumerate all projective points of PG(Q): leading nonzero coeff == 1! */
    int max_proj = (1 << (2 * dim_q)) / 3 + 4;
    uint64_t *good_proj = (uint64_t *)malloc((size_t)max_proj * sizeof(uint64_t));
    int n_good = 0;

    /* Precompute scalar multiples of q_basis[k] for fast linear combination */
    uint64_t qb_mul[10][4];
    for (int k = 0; k < dim_q; k++) {
        for (int c = 0; c < 4; c++) qb_mul[k][c] = scale_vec(q_basis[k], (uint8_t)c, m);
    }

    /* Projective enumeration: for highest nonzero index hi in 0..dim_q-1, coeff[hi] = 1, lower coeffs in 0..3 */
    for (int hi = 0; hi < dim_q; hi++) {
        int lo_cnt = 1 << (2 * hi);
        uint64_t base_hi = qb_mul[hi][1];
        for (int lo = 0; lo < lo_cnt; lo++) {
            uint64_t v = base_hi;
            for (int k = 0; k < hi; k++) {
                uint8_t ck = (uint8_t)((lo >> (2 * k)) & 3);
                if (ck) v ^= qb_mul[k][ck];
            }
            /* Quick filter 0: full ququad weight m on tail (required since w123=0 for u=0 => wt >= min_wt = m!) */
            int ok = 1;
            for (int j = 0; j < m; j++) {
                if (((v >> (4 * j)) & 15ULL) == 0) { ok = 0; break; }
            }
            if (!ok) continue;

            /* Filter 1: w123 == 1 => need wt(v ^ u) >= min_wt - 1 (i.e. at most 1 matching ququad!) */
            int req1 = min_wt - 1;
            for (int i = 0; i < n_w1; i++) {
                if (ququad_wt(v ^ cw_w1[i], m) < req1) { ok = 0; break; }
            }
            if (!ok) continue;

            /* Filter 2: w123 == 2 => need wt(v ^ u) >= min_wt - 2 */
            int req2 = min_wt - 2;
            for (int i = 0; i < n_w2; i++) {
                if (ququad_wt(v ^ cw_w2[i], m) < req2) { ok = 0; break; }
            }
            if (!ok) continue;

            /* Filter 3: w123 == 3 => need wt(v ^ u) >= min_wt - 3 */
            int req3 = min_wt - 3;
            for (int i = 0; i < n_w3; i++) {
                if (ququad_wt(v ^ cw_w3[i], m) < req3) { ok = 0; break; }
            }
            if (!ok) continue;

            good_proj[n_good++] = canon_proj(v, m);
        }
    }

    *out_n_good_proj = n_good;
    int n_lifts = 0;

    /* 4. Sort good_proj for O(log |P|) membership check and test all symplectic pairs (v1, v2)! */
    /* Insertion/quicksort on n_good (expected small!) */
    for (int i = 1; i < n_good; i++) {
        uint64_t key = good_proj[i];
        int j = i - 1;
        while (j >= 0 && good_proj[j] > key) { good_proj[j + 1] = good_proj[j]; j--; }
        good_proj[j + 1] = key;
    }

    for (int i = 0; i < n_good; i++) {
        uint64_t v1 = good_proj[i];
        for (int j = i + 1; j < n_good; j++) {
            uint64_t v2_raw = good_proj[j];
            uint8_t sp = symp_pair(v1, v2_raw, m);
            if (!sp) continue;
            uint64_t v2 = scale_vec(v2_raw, INV4[sp], m); /* now <v1, v2> == 1 */
            /* Check all 3 nontrivial projective combos: v1 + v2, v1 + w*v2, v1 + w^2*v2 */
            int all_in = 1;
            for (uint8_t c = 1; c <= 3; c++) {
                uint64_t comb = canon_proj(v1 ^ scale_vec(v2, c, m), m);
                /* binary search in good_proj */
                int lo = 0, hi = n_good - 1, found = 0;
                while (lo <= hi) {
                    int mid = (lo + hi) >> 1;
                    if (good_proj[mid] == comb) { found = 1; break; }
                    if (good_proj[mid] < comb) lo = mid + 1;
                    else hi = mid - 1;
                }
                if (!found) { all_in = 0; break; }
            }
            if (all_in) {
                if (n_lifts < max_lifts) {
                    out_lifts[2 * n_lifts] = v1;
                    out_lifts[2 * n_lifts + 1] = v2;
                }
                n_lifts++;
            }
        }
    }

    *out_n_lifts = n_lifts;
    free(good_proj);
}
"""


def compile_lift_lib(so_path: Path) -> None:
    c_path = so_path.with_suffix(".c")
    c_path.write_text(LIFT_C_SOURCE)
    subprocess.run(
        ["cc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
        check=True,
    )


def build_sys_s3_matrix(arc_lines: list[tuple[int, int]], w: list[int]) -> list[int]:
    """Build flat 6 x 2n systematic matrix S_3 = [I_6 | M_3] equivalent to (arc_lines, w).

    Original L_1..L_n scaled on the right by diag(w_j, 1) has on coords 0..2:
      diag(w_1, 1), diag(w_2, 1), diag(w_3, 1).
    To restore I_6 on coords 0..2 while PRESERVING symplectic self-orthogonality,
    left-multiply Row-block r by diag(w_{r+1}^{-1}, 1) — WAIT: scaling a row does NOT change
    the rowspace or symplectic self-orthogonality! And then cols 0..2 ARE I_6!
    Wait: check! Multiplying row 2r by w_{r+1}^{-1} preserves rowspace(S_3) identically,
    and transforms block (r, r) on coord r from diag(w_{r+1}, 1) to I_2!
    """
    n = 4 + len(arc_lines)
    ab_all = [(I2, I2)] + list(arc_lines)
    # Build 6 x 2n with column order: [x0,z0, x1,z1, x2,z2, x3,z3, ..., x_{n-1},z_{n-1}]
    S = [[0] * (2 * n) for _ in range(6)]
    for r in range(6):
        S[r][r] = 1
    row_scale = [INV4[w[0]], 1, INV4[w[1]], 1, INV4[w[2]], 1]
    for j_idx, (a, b) in enumerate(ab_all):
        wj = w[3 + j_idx]
        blk = line_to_6x2(a, b)
        col_base = 6 + 2 * j_idx
        for r in range(6):
            S[r][col_base] = MUL4[row_scale[r]][MUL4[wj][blk[r][0]]]
            S[r][col_base + 1] = MUL4[row_scale[r]][blk[r][1]]
    return [x for row in S for x in row]


def unpack_tail_vec(packed: int, m: int) -> list[int]:
    res = []
    for j in range(m):
        cell = (packed >> (4 * j)) & 15
        res.extend([cell & 3, cell >> 2])
    return res


def verify_lifted_qmds(n: int, s3_flat: list[int], v1_packed: int, v2_packed: int) -> list[list[int]]:
    """Independently verify lifted (n+1, 16^4, n-2)_16 F_4-linear symplectic MDS code!"""
    m = n - 3
    n1 = n + 1
    G = []
    for r in range(6):
        row = s3_flat[r * (2 * n) : (r + 1) * (2 * n)] + [0, 0]
        G.append(row)
    G.append([0] * 6 + unpack_tail_vec(v1_packed, m) + [1, 0])
    G.append([0] * 6 + unpack_tail_vec(v2_packed, m) + [0, 1])

    # 1. Symplectic self-orthogonality over F_4
    for a in range(8):
        for b in range(8):
            acc = 0
            for j in range(n1):
                acc ^= MUL4[G[a][2 * j]][G[b][2 * j + 1]] ^ MUL4[G[a][2 * j + 1]][G[b][2 * j]]
            assert acc == 0, f"Lifted symplectic check failed at ({a},{b})"

    # 2. All C(n+1, 4) 8x8 submatrices have full rank 8!
    for comb in itertools.combinations(range(n1), 4):
        sub = []
        for r in range(8):
            row = []
            for j in comb:
                row.extend([G[r][2 * j], G[r][2 * j + 1]])
            sub.append(row)
        assert f4_rank(sub) == 8, f"Lifted MDS check failed on {comb}"
    return G


def call_c_lift(lib, n: int, s3_flat: list[int], max_lifts: int = 16) -> tuple[int, int, int, list[tuple[int, int]]]:
    arr = (ctypes.c_uint8 * len(s3_flat))(*s3_flat)
    dim_q = ctypes.c_int()
    n_good = ctypes.c_int()
    n_lifts = ctypes.c_int()
    out_lifts = (ctypes.c_uint64 * (2 * max_lifts))()
    lib.find_symplectic_lifts(
        n, arr, max_lifts, ctypes.byref(dim_q), ctypes.byref(n_good), ctypes.byref(n_lifts), out_lifts
    )
    stored = min(int(n_lifts.value), max_lifts)
    lifts = [(int(out_lifts[2 * i]), int(out_lifts[2 * i + 1])) for i in range(stored)]
    return int(dim_q.value), int(n_good.value), int(n_lifts.value), lifts


def build_shortened_g11_control() -> list[int]:
    """Shorten Theorem 1's G_11 = [I_4 | A_11] at coordinate 4 (0-indexed row 3) to get F_4-linear S_3."""
    # F_16 = F_2[a]/(a^4+a+1), F_4 = {0,1,w=6,w^2=7}, basis {1, a=2}: z = X + 2*Z
    def f16_mul(x: int, y: int) -> int:
        res = 0
        for _ in range(4):
            if y & 1:
                res ^= x
            hi = x & 8
            x = (x << 1) & 15
            if hi:
                x ^= 3
            y >>= 1
        return res

    f4_in_f16 = [0, 1, 6, 7]
    decomp = {}
    for ix, x in enumerate(f4_in_f16):
        for iz, z in enumerate(f4_in_f16):
            decomp[x ^ f16_mul(2, z)] = (ix, iz)

    A11 = [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 2, 8, 15, 3, 14, 9],
        [1, 8, 15, 2, 14, 9, 3],
    ]
    # Shortening G_11 at coord 3 (0-indexed) keeps rows 0, 1, 2 on coords {0,1,2, 4..10} => [I_3 | A11[:3]]
    G3 = [[1 if r == c else 0 for c in range(3)] + A11[r] for r in range(3)]
    # Expand each F_16 row r to {r, a*r} in F_4^20 with interleaved [x_j, z_j]
    S3 = []
    for r in range(3):
        for mult in (1, 2):
            row = []
            for j in range(10):
                xj, zj = decomp[f16_mul(mult, G3[r][j])]
                row.extend([xj, zj])
            S3.append(row)
    # Check first 6 cols are I_6 and symplectic self-orthogonal
    for r in range(6):
        assert S3[r][:6] == [1 if r == c else 0 for c in range(6)]
    for a in range(6):
        for b in range(6):
            acc = 0
            for j in range(10):
                acc ^= MUL4[S3[a][2 * j]][S3[b][2 * j + 1]] ^ MUL4[S3[a][2 * j + 1]][S3[b][2 * j]]
            assert acc == 0
    return [x for row in S3 for x in row]


def _worker_collect_and_lift(task: tuple) -> dict:
    (
        arc_so,
        lift_so,
        f16_mask,
        lines,
        orbit_idx,
        gidx5,
        a5,
        b5,
        nbr_a,
        nbr_b,
        nbr_gidx,
        nbr_omin,
        l6_list,
    ) = task
    t0 = time.time()
    arc_lib = ctypes.CDLL(arc_so)
    arc_lib.init_tables.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    arc_lib.search_orbit.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(SearchStats),
    ]
    f16_arr = (ctypes.c_uint64 * 256)(*f16_mask)
    arc_lib.init_tables(f16_arr)

    n_nbrs = len(nbr_a)
    c_a = (ctypes.c_uint8 * n_nbrs)(*nbr_a)
    c_b = (ctypes.c_uint8 * n_nbrs)(*nbr_b)
    c_gidx = (ctypes.c_int32 * n_nbrs)(*nbr_gidx)
    c_omin = (ctypes.c_int32 * n_nbrs)(*nbr_omin)
    c_l6 = (ctypes.c_int32 * len(l6_list))(*l6_list)

    max_save = 5000  # larger than total 4,253 across ALL orbits!
    out_nf16 = (ctypes.c_int32 * (max_save * 6))()
    out_f16 = (ctypes.c_int32 * (max_save * 6))()
    stats = SearchStats()
    arc_lib.search_orbit(
        6,
        0,
        n_nbrs,
        a5,
        b5,
        c_a,
        c_b,
        c_gidx,
        c_omin,
        len(l6_list),
        c_l6,
        max_save,
        out_nf16,
        out_f16,
        gidx5,
        ctypes.byref(stats),
    )
    assert stats.saved_non_f16_symp == stats.non_f16_symp, "Overflowed max_save!"

    lift_lib = ctypes.CDLL(lift_so)
    lift_lib.find_symplectic_lifts.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
    ]

    total_w_tested = 0
    max_good_proj = 0
    sum_good_proj = 0
    total_lifts = 0
    lifted_witnesses = []

    for idx in range(stats.saved_non_f16_symp):
        arc_gidxs = [int(out_nf16[idx * 6 + j]) for j in range(6)]
        arc_lines = [lines[g] for g in arc_gidxs]
        ws = full_symplectic_weight_check_py(arc_lines)
        assert len(ws) >= 1, "C found symplectic arc but Python found 0 weights!"
        for w in ws:
            total_w_tested += 1
            s3_flat = build_sys_s3_matrix(arc_lines, w)
            dim_q, n_good, n_lifts, lifts = call_c_lift(lift_lib, 10, s3_flat, max_lifts=8)
            assert dim_q == 8
            if n_good > max_good_proj:
                max_good_proj = n_good
            sum_good_proj += n_good
            if n_lifts > 0:
                total_lifts += n_lifts
                if len(lifted_witnesses) < 8:
                    lifted_witnesses.append(
                        {"arc_gidxs": arc_gidxs, "w": w, "n_lifts": n_lifts, "sample_lift": list(lifts[0])}
                    )

    return {
        "orbit_idx": orbit_idx,
        "non_f16_symp_arcs": int(stats.non_f16_symp),
        "total_w_tested": total_w_tested,
        "max_good_proj": max_good_proj,
        "sum_good_proj": sum_good_proj,
        "total_lifts_to_11_3_5": total_lifts,
        "lifted_witnesses": lifted_witnesses,
        "elapsed_s": round(time.time() - t0, 3),
    }


def main() -> None:
    t_start = time.time()
    f16_subalgebras, f16_mask = build_f16_subalgebras()
    valid_A = [a for a in GL2 if DET_T[a ^ I2] != 0]
    lines = [(a, b) for a in valid_A for b in valid_A if DET_T[a ^ b] != 0]
    (s4_maps, pf_maps), _ = build_g2880(lines)
    orbit_data = prepare_orbits(lines, s4_maps, pf_maps)

    with tempfile.TemporaryDirectory() as tmpdir:
        arc_so = Path(tmpdir) / "pg5_4_arcs.so"
        lift_so = Path(tmpdir) / "pg5_4_lift.so"
        compile_c_lib(arc_so)
        compile_lift_lib(lift_so)

        lift_lib = ctypes.CDLL(str(lift_so))
        lift_lib.find_symplectic_lifts.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
        ]

        # === CONTROL 1: Shortened G_11 (n=10 -> [[11, 3, 5]]_4) ===
        s3_g11 = build_shortened_g11_control()
        dim_q, n_good, n_lifts, lifts = call_c_lift(lift_lib, 10, s3_g11, max_lifts=16)
        assert dim_q == 8 and n_lifts > 0, f"Control G_11 failed: dim_q={dim_q}, n_good={n_good}, n_lifts={n_lifts}"
        verify_lifted_qmds(10, s3_g11, lifts[0][0], lifts[0][1])
        print(
            f"[CONTROL 1: Shortened G_11 -> [[11,3,5]]_4] dim_Q={dim_q}, |P|={n_good}, "
            f"lifts={n_lifts} — VERIFIED ALL 330 8x8 RANKS == 8!"
        )

        # === CONTROL 2: Shortened non-F_16 [[9, 1, 5]]_4 witness (n=8 -> [[9, 1, 5]]_4) ===
        rig = json.loads(Path("results/f4_rigidity_theorem.json").read_text())
        wit = rig["m5_(1, 1, 1, 1, 1)"]["non_f16_wit"]
        # Shorten at coordinate 3 (drop row-block 3 and col 3), keeping row-blocks 0, 1, 2 on 8 coords!
        S3_9 = [[0] * 16 for _ in range(6)]
        for r in range(6):
            S3_9[r][r] = 1
        for j in range(5):
            S3_9[0][6 + 2 * j] = 1
            S3_9[1][6 + 2 * j + 1] = 1
            for rb, offset in ((1, 0), (2, 5)):
                a0, a1, a2, a3 = m2_unpack(wit[offset + j])
                S3_9[2 * rb][6 + 2 * j] = a0
                S3_9[2 * rb][6 + 2 * j + 1] = a1
                S3_9[2 * rb + 1][6 + 2 * j] = a2
                S3_9[2 * rb + 1][6 + 2 * j + 1] = a3
        s3_8 = [x for row in S3_9 for x in row]
        dq8, ng8, nl8, lf8 = call_c_lift(lift_lib, 8, s3_8, max_lifts=8)
        assert dq8 == 4 and nl8 > 0, f"Control 2 failed: dq8={dq8}, ng8={ng8}, nl8={nl8}"
        verify_lifted_qmds(8, s3_8, lf8[0][0], lf8[0][1])
        n8_lifts_found = nl8
        print(
            f"[CONTROL 2: Shortened non-F_16 [[9,1,5]]_4 -> [[9,1,5]]_4] dim_Q={dq8}, |P|={ng8}, "
            f"lifts={nl8} — VERIFIED ALL 126 8x8 RANKS == 8!"
        )

        # === TARGET: ALL 4,253 strictly non-F_16-linear symplectic (10, 16^3, 8)_16 codes! ===
        tasks = []
        for oidx, rep, sz, stab_sz, nbr_a, nbr_b, nbr_gidx, nbr_omin, l6_list in orbit_data:
            a5, b5 = lines[rep]
            tasks.append(
                (
                    str(arc_so),
                    str(lift_so),
                    f16_mask,
                    lines,
                    oidx,
                    rep,
                    a5,
                    b5,
                    nbr_a,
                    nbr_b,
                    nbr_gidx,
                    nbr_omin,
                    l6_list,
                )
            )
        tasks_sorted = sorted(tasks, key=lambda t: len(t[12]), reverse=True)
        with ProcessPoolExecutor(max_workers=4) as ex:
            res_list = list(ex.map(_worker_collect_and_lift, tasks_sorted))
        res_list.sort(key=lambda r: r["orbit_idx"])

        tot_arcs = sum(r["non_f16_symp_arcs"] for r in res_list)
        tot_w = sum(r["total_w_tested"] for r in res_list)
        max_gp = max(r["max_good_proj"] for r in res_list)
        sum_gp = sum(r["sum_good_proj"] for r in res_list)
        tot_lifts = sum(r["total_lifts_to_11_3_5"] for r in res_list)
        all_wit = [w for r in res_list for w in r["lifted_witnesses"]]

        print(
            f"\n[TARGET: ALL {tot_arcs:,} non-F_16 symplectic (10,16^3,8)_16 arcs x {tot_w:,} weights]\n"
            f"  max |P| = {max_gp}, avg |P| = {sum_gp / max(1, tot_w):.2f}\n"
            f"  TOTAL LIFTS TO [[11, 3, 5]]_4 = {tot_lifts:,}\n"
            f"  Total elapsed = {time.time() - t_start:.2f}s"
        )
        for wit in all_wit[:3]:
            arc_lines = [lines[g] for g in wit["arc_gidxs"]]
            s3_flat = build_sys_s3_matrix(arc_lines, wit["w"])
            verify_lifted_qmds(10, s3_flat, wit["sample_lift"][0], wit["sample_lift"][1])
            print("  VERIFIED NON-F_16 [[11, 3, 5]]_4 LIFT WITNESS!")

        out = {
            "control_g11": {"dim_q": dim_q, "n_good_proj": n_good, "n_lifts": n_lifts},
            "control_non_f16_9_1_5_lifts_found": n8_lifts_found,
            "total_non_f16_symp_10_arcs": tot_arcs,
            "total_weight_vectors_tested": tot_w,
            "proj_cosets_per_weight": 21845,
            "total_proj_cosets_tested": tot_w * 21845,
            "max_good_proj_P": max_gp,
            "avg_good_proj_P": round(sum_gp / max(1, tot_w), 3),
            "total_lifts_to_11_3_5": tot_lifts,
            "lifted_witnesses": all_wit,
            "per_orbit": [{k: v for k, v in r.items() if k != "lifted_witnesses"} for r in res_list],
            "elapsed_s": round(time.time() - t_start, 3),
        }
        out_path = Path("results/lift_pg5_4_f4_m7.json")
        out_path.write_text(json.dumps(out, indent=2))
        print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
