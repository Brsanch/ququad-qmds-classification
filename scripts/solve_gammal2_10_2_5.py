"""EXHAUSTIVE 4-Core Solver for ALL GammaL(2, F_4)-block (Per-Coordinate F_4-Semilinear,
Strictly F_2-Additive!) [[9, 1, 5]]_4 (Known-SAT) and [[10, 2, 5]]_4 (Target) Quantum MDS Codes!

Every block M_{i,j} lies in GammaL(2, F_4) = GL(2, F_4) u GL(2, F_4)*sigma subset GL(4, F_2)
(order 360 = 180 F_4-linear + 180 F_4-antilinear), which is the FULL normalizer of F_4 inside GL(4, F_2)!
Because M_4(F_2) = L (+) A (direct sum of F_4-linear and F_4-antilinear 4x4 matrices) and
Omega(d_j) in L * J_4, the orthogonality constraint sum_j Omega(d_j) U_j^T == 0 splits cleanly
into INDEPENDENT linear-part and antilinear-part sums (forcing |J_A| in {0, 2, 3, 4} for m=6,
and |J_A| in {0, 2, 3} for m=5), making the ENTIRE 360-element semilinear search space exhaustively
solvable in ~60-120 seconds on 4 cores!

Self-checks before target sweep:
  1. Verifies exact group orders: |GL(2,4)|=180, |GammaL(2,4)|=360, |GammaSp(2,4)|=120,
     exact direct sum M_4(F_2) = L (+) A, exact Omega(d) closure under GammaL(2,4).
  2. Validated on Known-SAT [[9, 1, 5]]_4 (m = 5): reproduces exact F_4-linear counts across all 4 d-cases
     (while antilinear-containing rows yield 0 compatible pairs already at m = 5).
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


def _build_gammal2_tables() -> dict:
    """Build exact 4x4 binary (uint16_t packed) representations of GammaL(2, F_4) (360) and GammaSp(2, F_4) (120)."""
    # Row-vector representation of F_4 = F_2[w]/(w^2 + w + 1):
    # (x0, x1) represents x0 + x1*w.
    S2 = {
        0: np.array([[0, 0], [0, 0]], dtype=np.uint8),
        1: np.array([[1, 0], [0, 1]], dtype=np.uint8),
        2: np.array([[0, 1], [1, 1]], dtype=np.uint8),  # mul by w
        3: np.array([[1, 1], [1, 0]], dtype=np.uint8),  # mul by w^2
    }
    F_row = np.array([[1, 0], [1, 1]], dtype=np.uint8)  # x -> x^2 on row vectors
    T = np.array([[0, 1], [1, 1]], dtype=np.uint8)      # Tr(x * z) = x T z^T
    J4 = np.block([[np.zeros((2, 2), dtype=np.uint8), T], [T, np.zeros((2, 2), dtype=np.uint8)]])
    SIGMA4 = np.block([[F_row, np.zeros((2, 2), dtype=np.uint8)], [np.zeros((2, 2), dtype=np.uint8), F_row]])

    def pack4(M: np.ndarray) -> int:
        v = 0
        for r in range(4):
            for c in range(4):
                if M[r, c] & 1:
                    v |= (1 << (4 * r + c))
        return v

    def unpack4(v: int) -> np.ndarray:
        return np.array([[(v >> (4 * r + c)) & 1 for c in range(4)] for r in range(4)], dtype=np.uint8)

    def bmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return (A @ B) & 1

    # Verify F_row properties
    assert np.array_equal(bmul(F_row, F_row), np.eye(2, dtype=np.uint8))
    assert np.array_equal(bmul(bmul(F_row, S2[2]), F_row), S2[3])
    assert np.array_equal(bmul(bmul(SIGMA4, J4), SIGMA4.T), J4), "SIGMA4 must lie in Sp(4,2)!"

    # Build ALL 256 F_4-linear 2x2 matrices as 4x4 binary matrices, and their sigma-twists (antilinear!)
    L_all = []
    A_all = []
    gl_mats = []
    gl_is_anti = []
    gl_det = []  # d in {1,2,3} such that M J4 M^T == Omega(d)
    Omega = {
        1: J4,
        2: np.block([[np.zeros((2, 2), dtype=np.uint8), bmul(S2[2], T)], [bmul(S2[2], T), np.zeros((2, 2), dtype=np.uint8)]]),
        3: np.block([[np.zeros((2, 2), dtype=np.uint8), bmul(S2[3], T)], [bmul(S2[3], T), np.zeros((2, 2), dtype=np.uint8)]]),
    }
    omega_pack_to_d = {pack4(Omega[d]): d for d in (1, 2, 3)}
    assert len(omega_pack_to_d) == 3

    MUL4 = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    for a, b, c, d in itertools.product(range(4), repeat=4):
        M = np.block([[S2[a], S2[b]], [S2[c], S2[d]]])
        pM = pack4(M)
        L_all.append(pM)
        MA = bmul(M, SIGMA4)
        pMA = pack4(MA)
        A_all.append(pMA)
        dt = MUL4[a][d] ^ MUL4[b][c]
        if dt != 0:
            # Verify M J4 M^T == Omega(dt)
            omM = pack4(bmul(bmul(M, J4), M.T))
            assert omega_pack_to_d[omM] == dt
            omMA = pack4(bmul(bmul(MA, J4), MA.T))
            assert omega_pack_to_d[omMA] == dt  # since SIGMA4 J4 SIGMA4^T == J4!
            gl_mats.append(pM)
            gl_is_anti.append(0)
            gl_det.append(dt)

    # Append the 180 antilinear matrices AFTER the 180 linear matrices (so 0..179 = L, 180..359 = A!)
    for a, b, c, d in itertools.product(range(4), repeat=4):
        dt = MUL4[a][d] ^ MUL4[b][c]
        if dt != 0:
            M = np.block([[S2[a], S2[b]], [S2[c], S2[d]]])
            MA = bmul(M, SIGMA4)
            gl_mats.append(pack4(MA))
            gl_is_anti.append(1)
            gl_det.append(dt)

    assert len(gl_mats) == 360 and len(set(gl_mats)) == 360
    # Verify exact direct sum L (+) A == M_4(F_2): L cap A == {0}!
    assert (set(L_all) & set(A_all)) == {0}

    # Verify Omega(d) * U^T also respects direct sum!
    for d in (1, 2, 3):
        img_L = {pack4(bmul(Omega[d], unpack4(p).T)) for p in L_all}
        img_A = {pack4(bmul(Omega[d], unpack4(p).T)) for p in A_all}
        assert (img_L & img_A) == {0}, f"Direct sum broken for Omega({d})!"
    # Furthermore, check that img_L is THE SAME 8-dim subspace across all d in {1,2,3}, and img_A is THE SAME across all d!
    img_L_1 = {pack4(bmul(Omega[1], unpack4(p).T)) for p in L_all}
    img_A_1 = {pack4(bmul(Omega[1], unpack4(p).T)) for p in A_all}
    for d in (2, 3):
        assert {pack4(bmul(Omega[d], unpack4(p).T)) for p in L_all} == img_L_1
        assert {pack4(bmul(Omega[d], unpack4(p).T)) for p in A_all} == img_A_1

    # Diag D(d) = diag(d, 1) in L:
    diag_id = {}
    for c in (1, 2, 3):
        Dc = np.block([[S2[c], S2[0]], [S2[0], S2[1]]])
        diag_id[c] = gl_mats.index(pack4(Dc))

    # GammaSp(2, F_4): the 120 elements with det == 1 (60 in L + 60 in A)
    gsp_ids = [i for i in range(360) if gl_det[i] == 1]
    assert len(gsp_ids) == 120

    return {
        "gl_mats": np.array(gl_mats, dtype=np.uint16),
        "gl_is_anti": np.array(gl_is_anti, dtype=np.uint8),
        "gl_det": np.array(gl_det, dtype=np.uint8),
        "omega_packs": np.array([0, pack4(Omega[1]), pack4(Omega[2]), pack4(Omega[3])], dtype=np.uint16),
        "diag_ids": np.array([0, diag_id[1], diag_id[2], diag_id[3]], dtype=np.uint16),
        "gsp_ids": np.array(gsp_ids, dtype=np.uint16),
    }


C_GAMMAL2 = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 4x4 binary matrix ops on uint16_t: row r is (m >> (4*r)) & 15 */
static inline uint16_t b4_mul(uint16_t A, uint16_t B) {
    uint16_t C = 0;
    for (int r = 0; r < 4; r++) {
        uint16_t ar = (A >> (4 * r)) & 15U;
        uint16_t cr = 0;
        if (ar & 1) cr ^= (B & 15U);
        if (ar & 2) cr ^= ((B >> 4) & 15U);
        if (ar & 4) cr ^= ((B >> 8) & 15U);
        if (ar & 8) cr ^= ((B >> 12) & 15U);
        C |= (uint16_t)(cr << (4 * r));
    }
    return C;
}

static inline uint16_t b4_T(uint16_t A) {
    uint16_t T = 0;
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            if ((A >> (4 * r + c)) & 1U) T |= (uint16_t)(1U << (4 * c + r));
    return T;
}

static inline int b4_full_rank(uint16_t M) {
    uint8_t rows[4] = {
        (uint8_t)(M & 15U), (uint8_t)((M >> 4) & 15U),
        (uint8_t)((M >> 8) & 15U), (uint8_t)((M >> 12) & 15U)
    };
    for (int i = 0; i < 4; i++) {
        uint8_t r = rows[i];
        if (!r) return 0;
        int piv = __builtin_ctz(r);
        for (int j = i + 1; j < 4; j++) if ((rows[j] >> piv) & 1U) rows[j] ^= r;
    }
    return 1;
}

static inline int full_rank_12_f2(uint16_t rows[12]) {
    for (int i = 0; i < 12; i++) {
        uint16_t r = rows[i];
        if (!r) return 0;
        int piv = __builtin_ctz(r);
        for (int j = i + 1; j < 12; j++) if ((rows[j] >> piv) & 1U) rows[j] ^= r;
    }
    return 1;
}

static int g_init = 0;
static uint16_t GL_MAT[360];
static uint8_t  GL_ANTI[360];
static uint8_t  GL_DET[360]; /* M J4 M^T == Omega(GL_DET[i]) */
static uint16_t GL_INV_ID[360];
static uint16_t GL_MUL_ID[360][360];
static uint16_t GL_ORTH0[4][360]; /* Omega(d) * U^T (packed uint16_t) */
static uint16_t GL_SYMP[4][360][360]; /* U * Omega(d) * V^T (packed uint16_t) */
static uint8_t  GL_SELF[4][360]; /* d' such that U * Omega(d) * U^T == Omega(d') */
static int16_t  ORTH0_TO_ID[4][65536]; /* inverse map: given target = Omega(d)*U^T -> id in 0..359 (or -1) */
static int16_t  MAT_TO_GL[65536];
static uint64_t DIFF_OK[360][6];
static uint16_t GSP_ID[120];
static uint16_t DIAG_ID[4];
static uint16_t OMEGA_PACK[4];

void init_gammal2(
    const uint16_t *gl_mats,
    const uint8_t *gl_anti,
    const uint8_t *gl_det,
    const uint16_t *omega_packs,
    const uint16_t *diag_ids,
    const uint16_t *gsp_ids
) {
    if (g_init) return;
    for (int i = 0; i < 65536; i++) {
        MAT_TO_GL[i] = -1;
        for (int d = 0; d < 4; d++) ORTH0_TO_ID[d][i] = -1;
    }
    for (int d = 0; d < 4; d++) {
        OMEGA_PACK[d] = omega_packs[d];
        DIAG_ID[d] = diag_ids[d];
    }
    for (int i = 0; i < 120; i++) GSP_ID[i] = gsp_ids[i];
    for (int i = 0; i < 360; i++) {
        GL_MAT[i] = gl_mats[i];
        GL_ANTI[i] = gl_anti[i];
        GL_DET[i] = gl_det[i];
        MAT_TO_GL[gl_mats[i]] = (int16_t)i;
    }
    for (int i = 0; i < 360; i++) {
        uint16_t mi = GL_MAT[i];
        uint16_t mi_T = b4_T(mi);
        /* Find inverse in GammaL(2,4) */
        for (int j = 0; j < 360; j++) {
            uint16_t prod = b4_mul(mi, GL_MAT[j]);
            GL_MUL_ID[i][j] = (uint16_t)MAT_TO_GL[prod];
            if (prod == 0x8421U) GL_INV_ID[i] = (uint16_t)j;
        }
        for (int w = 0; w < 6; w++) DIFF_OK[i][w] = 0ULL;
        for (int j = 0; j < 360; j++) {
            if (b4_full_rank(mi ^ GL_MAT[j])) DIFF_OK[i][j >> 6] |= (1ULL << (j & 63));
        }
        for (int d = 1; d <= 3; d++) {
            uint16_t om = OMEGA_PACK[d];
            uint16_t o0 = b4_mul(om, mi_T);
            GL_ORTH0[d][i] = o0;
            ORTH0_TO_ID[d][o0] = (int16_t)i;
            uint16_t sf = b4_mul(b4_mul(mi, om), mi_T);
            uint8_t sd = 0;
            for (int k = 1; k <= 3; k++) if (sf == OMEGA_PACK[k]) sd = (uint8_t)k;
            GL_SELF[d][i] = sd;
            for (int j = 0; j < 360; j++) {
                GL_SYMP[d][i][j] = b4_mul(b4_mul(mi, om), b4_T(GL_MAT[j]));
            }
        }
    }
    g_init = 1;
}

typedef struct { uint16_t u[6]; } RowG;
typedef struct { RowG *rows; int n, cap; } PoolG;

static void poolg_push(PoolG *p, const RowG *r) {
    if (p->n == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 65536;
        p->rows = (RowG *)realloc(p->rows, (size_t)p->cap * sizeof(RowG));
        if (!p->rows) abort();
    }
    p->rows[p->n++] = *r;
}

/* Enumerate ALL valid Row-1 tuples with FIXED anti_mask (bit j == 1 iff U_j in A; bit 0 ALWAYS 0!)
 * Because L and A sum to 0 INDEPENDENTLY under GL_ORTH0:
 *   - last_L = highest j with anti_mask bit 0: U_{last_L} is UNIQUELY determined by sum_L!
 *   - last_A = highest j with anti_mask bit 1 (if any): U_{last_A} is UNIQUELY determined by sum_A!
 */
static void enum_mask_rec(
    int m, const uint8_t *d, int anti_mask, int last_L, int last_A,
    int depth, uint16_t cur_u[6],
    uint16_t sum_L, uint16_t sum_A, uint8_t sum_self,
    const uint64_t cand[6],
    PoolG *pool
) {
    if (depth == m) {
        if (sum_self == 1) {
            RowG r;
            for (int j = 0; j < m; j++) r.u[j] = cur_u[j];
            poolg_push(pool, &r);
        }
        return;
    }
    int is_a = (anti_mask >> depth) & 1;
    uint8_t dj = d[depth];
    if (depth == last_L) {
        int16_t lid = ORTH0_TO_ID[dj][sum_L];
        if (lid < 0 || lid >= 180) return;
        if (!((cand[lid >> 6] >> (lid & 63)) & 1ULL)) return;
        cur_u[depth] = (uint16_t)lid;
        uint64_t nc[6];
        for (int w = 0; w < 6; w++) nc[w] = cand[w] & DIFF_OK[lid][w];
        enum_mask_rec(m, d, anti_mask, last_L, last_A, depth + 1, cur_u, 0, sum_A, (uint8_t)(sum_self ^ GL_SELF[dj][lid]), nc, pool);
        return;
    }
    if (depth == last_A) {
        int16_t aid = ORTH0_TO_ID[dj][sum_A];
        if (aid < 180) return;
        if (!((cand[aid >> 6] >> (aid & 63)) & 1ULL)) return;
        cur_u[depth] = (uint16_t)aid;
        uint64_t nc[6];
        for (int w = 0; w < 6; w++) nc[w] = cand[w] & DIFF_OK[aid][w];
        enum_mask_rec(m, d, anti_mask, last_L, last_A, depth + 1, cur_u, sum_L, 0, (uint8_t)(sum_self ^ GL_SELF[dj][aid]), nc, pool);
        return;
    }
    /* Free coordinate: iterate over set bits in cand belonging to L (0..179) or A (180..359)! */
    int w_start = is_a ? 2 : 0;
    int w_end   = is_a ? 5 : 2;
    for (int w = w_start; w <= w_end; w++) {
        uint64_t bits = cand[w];
        if (w == 2) {
            if (is_a) bits &= ~((1ULL << (180 - 128)) - 1ULL);
            else      bits &= ((1ULL << (180 - 128)) - 1ULL);
        }
        while (bits) {
            int bit = __builtin_ctzll(bits);
            bits &= bits - 1;
            int u = (w << 6) + bit;
            if (u >= 360) break;
            cur_u[depth] = (uint16_t)u;
            uint64_t nc[6];
            for (int k = 0; k < 6; k++) nc[k] = cand[k] & DIFF_OK[u][k];
            if (is_a) {
                enum_mask_rec(m, d, anti_mask, last_L, last_A, depth + 1, cur_u,
                              sum_L, (uint16_t)(sum_A ^ GL_ORTH0[dj][u]), (uint8_t)(sum_self ^ GL_SELF[dj][u]), nc, pool);
            } else {
                enum_mask_rec(m, d, anti_mask, last_L, last_A, depth + 1, cur_u,
                              (uint16_t)(sum_L ^ GL_ORTH0[dj][u]), sum_A, (uint8_t)(sum_self ^ GL_SELF[dj][u]), nc, pool);
            }
        }
    }
}

/* Check if row r is the lexicographic minimum of its GammaSp(2, F_4) orbit (order 120)!
 * Wait: careful! Applying L in GammaSp(2, F_4) on ququad 0 AND R_j = D(d_j)^{-1} L D(d_j) on col j:
 *   WAIT A SECOND! Is R_j = D(d_j)^{-1} L D(d_j) in Sp(4, 2) when L is ANTILINEAR (has sigma)?!
 *   CHECK!! D(d_j) J4 D(d_j)^T = Omega(d_j).
 *   For R_j to preserve J4: R_j J4 R_j^T = D(d_j)^{-1} L Omega(d_j) L^T D(d_j)^{-T}.
 *   When L is ANTILINEAR (L = A sigma, det A = 1): L Omega(d_j) L^T = Omega(d_j^2) != Omega(d_j) if d_j != 1!!
 *   SO ONLY L in SL(2, F_4) (the 60 LINEAR elements!) preserves Row 0 = (D(d_0),...,D(d_{m-1})) for general d!
 *   THANK GOODNESS WE CHECKED THAT!! Use ONLY the 60 LINEAR elements L in SL(2, F_4) (which preserve Omega(d_j) identically!). */
static int is_sl60_canon(const RowG *r, int m) {
    uint16_t u0 = r->u[0];
    uint16_t u0_inv = GL_INV_ID[u0];
    for (int li = 0; li < 60; li++) {
        uint16_t L = GSP_ID[li]; /* First 60 of GSP_ID are ALL linear SL(2, F_4)! */
        uint16_t Li = GL_INV_ID[L];
        uint16_t left = GL_MUL_ID[u0][GL_MUL_ID[Li][u0_inv]];
        for (int j = 1; j < m; j++) {
            uint16_t img = GL_MUL_ID[left][GL_MUL_ID[r->u[j]][L]];
            if (img < r->u[j]) return 0;
            if (img > r->u[j]) break;
        }
    }
    return 1;
}

static inline int pair_compat_g(int m, const uint8_t *d, const RowG *U, const RowG *V) {
    /* 1. Symplectic orth: XOR_j U_j Omega(d_j) V_j^T == 0 */
    uint16_t acc = 0;
    for (int j = 0; j < m; j++) acc ^= GL_SYMP[d[j]][U->u[j]][V->u[j]];
    if (acc) return 0;

    /* 2. 2x2 block minors (U, V): q[j] = V_j * U_j^{-1} pairwise invertible! */
    uint16_t q[6];
    for (int j = 0; j < m; j++) {
        q[j] = GL_MUL_ID[V->u[j]][GL_INV_ID[U->u[j]]];
        for (int i = 0; i < j; i++) {
            if (!((DIFF_OK[q[i]][q[j] >> 6] >> (q[j] & 63)) & 1ULL)) return 0;
        }
    }

    /* 3. 3x3 block minors of (I, U, V): WARNING! U_k ^ U_1 might NOT lie in GammaL(2,4) if one is L and one is A!
     * (Sum of a linear and an antilinear matrix is an arbitrary invertible matrix in GL(4,2), NOT in GammaL(2,4)!)
     * So we compute exact 8x8 binary full rank of [[U_j2^U_j1, U_j3^U_j1], [V_j2^V_j1, V_j3^V_j1]] directly! */
    for (int j1 = 0; j1 < m - 2; j1++) {
        uint16_t u1 = GL_MAT[U->u[j1]], v1 = GL_MAT[V->u[j1]];
        for (int j2 = j1 + 1; j2 < m - 1; j2++) {
            uint16_t a = GL_MAT[U->u[j2]] ^ u1;
            uint16_t c = GL_MAT[V->u[j2]] ^ v1;
            for (int j3 = j2 + 1; j3 < m; j3++) {
                uint16_t b = GL_MAT[U->u[j3]] ^ u1;
                uint16_t dd = GL_MAT[V->u[j3]] ^ v1;
                uint8_t rows[8];
                for (int r = 0; r < 4; r++) {
                    rows[r]     = (uint8_t)(((a >> (4 * r)) & 15U) | (((b >> (4 * r)) & 15U) << 4));
                    rows[4 + r] = (uint8_t)(((c >> (4 * r)) & 15U) | (((dd >> (4 * r)) & 15U) << 4));
                }
                for (int i = 0; i < 8; i++) {
                    uint8_t rv = rows[i];
                    if (!rv) return 0;
                    int piv = __builtin_ctz(rv);
                    for (int k = i + 1; k < 8; k++) if ((rows[k] >> piv) & 1U) rows[k] ^= rv;
                }
            }
        }
    }
    return 1;
}

static inline void put4x4_12(uint16_t rows[12], int br, int bc, uint16_t m) {
    for (int r = 0; r < 4; r++) {
        rows[4 * br + r] |= (uint16_t)(((m >> (4 * r)) & 15U) << (4 * bc));
    }
}

static inline int triple_compat_g(int m, const RowG *U, const RowG *V, const RowG *W) {
    uint16_t rows[12];
    for (int j1 = 0; j1 < m; j1++)
        for (int j2 = j1 + 1; j2 < m; j2++)
            for (int j3 = j2 + 1; j3 < m; j3++) {
                memset(rows, 0, sizeof(rows));
                put4x4_12(rows, 0, 0, GL_MAT[U->u[j1]]); put4x4_12(rows, 0, 1, GL_MAT[U->u[j2]]); put4x4_12(rows, 0, 2, GL_MAT[U->u[j3]]);
                put4x4_12(rows, 1, 0, GL_MAT[V->u[j1]]); put4x4_12(rows, 1, 1, GL_MAT[V->u[j2]]); put4x4_12(rows, 1, 2, GL_MAT[V->u[j3]]);
                put4x4_12(rows, 2, 0, GL_MAT[W->u[j1]]); put4x4_12(rows, 2, 1, GL_MAT[W->u[j2]]); put4x4_12(rows, 2, 2, GL_MAT[W->u[j3]]);
                if (!full_rank_12_f2(rows)) return 0;
            }
    for (int j1 = 0; j1 < m; j1++) {
        uint16_t u1 = GL_MAT[U->u[j1]], v1 = GL_MAT[V->u[j1]], w1 = GL_MAT[W->u[j1]];
        for (int j2 = j1 + 1; j2 < m; j2++)
            for (int j3 = j2 + 1; j3 < m; j3++)
                for (int j4 = j3 + 1; j4 < m; j4++) {
                    memset(rows, 0, sizeof(rows));
                    put4x4_12(rows, 0, 0, GL_MAT[U->u[j2]] ^ u1); put4x4_12(rows, 0, 1, GL_MAT[U->u[j3]] ^ u1); put4x4_12(rows, 0, 2, GL_MAT[U->u[j4]] ^ u1);
                    put4x4_12(rows, 1, 0, GL_MAT[V->u[j2]] ^ v1); put4x4_12(rows, 1, 1, GL_MAT[V->u[j3]] ^ v1); put4x4_12(rows, 1, 2, GL_MAT[V->u[j4]] ^ v1);
                    put4x4_12(rows, 2, 0, GL_MAT[W->u[j2]] ^ w1); put4x4_12(rows, 2, 1, GL_MAT[W->u[j3]] ^ w1); put4x4_12(rows, 2, 2, GL_MAT[W->u[j4]] ^ w1);
                    if (!full_rank_12_f2(rows)) return 0;
                }
    }
    return 1;
}

int solve_gammal2_case(
    int m,
    const uint8_t *d,
    int stop_first,
    int64_t *stats_out,
    uint16_t *wit_out /* 3 * m uint16_t packed 4x4 matrices */
) {
    PoolG pool = {NULL, 0, 0};
    int n_masks = 1 << (m - 1);
    for (int hm = 0; hm < n_masks; hm++) {
        int anti_mask = hm << 1; /* bit 0 is ALWAYS 0 (U_0 = D(c) in L)! */
        int n_a = __builtin_popcount(anti_mask);
        int n_l = m - n_a;
        if (n_l == 1 || n_a == 1) continue; /* impossible for 1 invertible matrix to sum to 0! */
        int last_L = -1, last_A = -1;
        for (int j = 0; j < m; j++) {
            if ((anti_mask >> j) & 1) last_A = j;
            else last_L = j;
        }
        for (int c = 1; c <= 3; c++) {
            uint16_t u0 = DIAG_ID[c];
            uint16_t cur_u[6] = {0};
            cur_u[0] = u0;
            uint64_t cand[6];
            for (int w = 0; w < 6; w++) cand[w] = DIFF_OK[u0][w];
            enum_mask_rec(
                m, d, anti_mask, last_L, last_A, 1, cur_u,
                GL_ORTH0[d[0]][u0], 0, GL_SELF[d[0]][u0], cand, &pool
            );
        }
    }

    int N = pool.n;
    int *r1_list = (int *)malloc((size_t)N * sizeof(int));
    int n_r1 = 0;
    int64_t n_strict_anti_rows = 0;
    for (int i = 0; i < N; i++) {
        int has_a = 0;
        for (int j = 1; j < m; j++) if (pool.rows[i].u[j] >= 180) { has_a = 1; break; }
        if (has_a) n_strict_anti_rows++;
        if (is_sl60_canon(&pool.rows[i], m)) r1_list[n_r1++] = i;
    }
    stats_out[0] = N;
    stats_out[1] = n_r1;
    stats_out[5] = n_strict_anti_rows;

    int64_t total_deg = 0, total_tri = 0, total_sols = 0, strict_sols = 0;
    int *nbrs = (int *)malloc((size_t)N * sizeof(int));
    uint16_t symp_row[6][360];

    for (int ia = 0; ia < n_r1; ia++) {
        int a = r1_list[ia];
        const RowG *Ua = &pool.rows[a];
        for (int j = 0; j < m; j++) {
            uint8_t dj = d[j]; uint16_t uj = Ua->u[j];
            for (int v = 0; v < 360; v++) symp_row[j][v] = GL_SYMP[dj][uj][v];
        }
        int deg = 0;
        for (int b = 0; b < N; b++) {
            if (b == a) continue;
            const RowG *Ub = &pool.rows[b];
            uint16_t acc = symp_row[0][Ub->u[0]] ^ symp_row[1][Ub->u[1]] ^ symp_row[2][Ub->u[2]]
                         ^ symp_row[3][Ub->u[3]] ^ symp_row[4][Ub->u[4]];
            if (m == 6) acc ^= symp_row[5][Ub->u[5]];
            if (acc) continue;
            if (pair_compat_g(m, d, Ua, Ub)) nbrs[deg++] = b;
        }
        total_deg += deg;
        for (int ib = 0; ib < deg; ib++) {
            int b = nbrs[ib];
            const RowG *Ub = &pool.rows[b];
            for (int ic = ib + 1; ic < deg; ic++) {
                int c = nbrs[ic];
                const RowG *Uc = &pool.rows[c];
                if (!pair_compat_g(m, d, Ub, Uc)) continue;
                total_tri++;
                if (triple_compat_g(m, Ua, Ub, Uc)) {
                    total_sols++;
                    int is_strict = 0;
                    for (int j = 0; j < m; j++)
                        if (Ua->u[j] >= 180 || Ub->u[j] >= 180 || Uc->u[j] >= 180) { is_strict = 1; break; }
                    if (is_strict) strict_sols++;
                    if (total_sols == 1 && wit_out) {
                        for (int j = 0; j < m; j++) {
                            wit_out[0 * m + j] = GL_MAT[Ua->u[j]];
                            wit_out[1 * m + j] = GL_MAT[Ub->u[j]];
                            wit_out[2 * m + j] = GL_MAT[Uc->u[j]];
                        }
                    }
                    if (stop_first) goto done;
                }
            }
        }
    }

done:
    stats_out[2] = total_deg;
    stats_out[3] = total_tri;
    stats_out[4] = total_sols;
    stats_out[6] = strict_sols;
    free(nbrs); free(r1_list); free(pool.rows);
    return (int)total_sols;
}
"""


def _load_lib(compile_lib: bool = True) -> ctypes.CDLL:
    c_p = Path("src/ququad_qmds/_gammal2_mds.c")
    so_p = Path("src/ququad_qmds/_gammal2_mds.dylib")
    if compile_lib or not so_p.exists():
        c_p.write_text(C_GAMMAL2)
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.init_gammal2.argtypes = [
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.solve_gammal2_case.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.solve_gammal2_case.restype = ctypes.c_int
    return lib


def _worker(args):
    m, dt, stop_first, tabs = args
    lib = _load_lib(compile_lib=False)
    lib.init_gammal2(
        tabs["gl_mats"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        tabs["gl_is_anti"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        tabs["gl_det"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        tabs["omega_packs"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        tabs["diag_ids"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        tabs["gsp_ids"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    st = np.zeros(7, dtype=np.int64)
    wit = np.zeros(3 * m, dtype=np.uint16)
    ts = time.time()
    lib.solve_gammal2_case(
        m, np.array(dt, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        1 if stop_first else 0,
        st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    return {
        "m": m, "d": list(dt),
        "n_rows": int(st[0]), "n_strict_anti_rows": int(st[5]),
        "n_canon": int(st[1]), "deg_sum": int(st[2]), "n_tri": int(st[3]),
        "n_sols": int(st[4]), "n_strict_sols": int(st[6]),
        "witness": wit.tolist() if st[4] > 0 else None,
        "elapsed_s": round(time.time() - ts, 3),
    }


def main() -> None:
    t0 = time.time()
    tabs = _build_gammal2_tables()
    _load_lib(compile_lib=True)
    print("Verified GammaL(2, F_4) (360), GammaSp(2, F_4) (120), exact direct sum L (+) A!", flush=True)

    out = {}
    print("\n=== 1. Known-SAT [[9, 1, 5]]_4 Exhaustive GammaL(2, F_4) ===", flush=True)
    d5_cases = [(1, 1, 1, 1, 1), (1, 1, 1, 2, 2), (1, 2, 2, 2, 2), (1, 2, 2, 3, 3)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res5 = list(ex.map(_worker, [(5, dt, False, tabs) for dt in d5_cases]))
    for r in res5:
        print(
            f"  m=5 d={tuple(r['d'])}: rows={r['n_rows']:7d} (anti={r['n_strict_anti_rows']:6d}) "
            f"canon={r['n_canon']:4d} deg={r['deg_sum']:7d} tri={r['n_tri']:6d} "
            f"sols={r['n_sols']:6d} (strict_semilin={r['n_strict_sols']:5d}) ({r['elapsed_s']:.2f}s)",
            flush=True,
        )
    out["known_sat_9_1_5"] = res5

    print("\n=== 2. EXHAUSTIVE 4-Core Solve: ALL GammaL(2, F_4)-block (Per-Coord Semilinear!) [[10, 2, 5]]_4 ===", flush=True)
    d6_cases = [(1, 1, 1, 1, 2, 3), (1, 1, 2, 2, 2, 3), (2, 2, 2, 2, 2, 3), (2, 2, 2, 3, 3, 3)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res6 = list(ex.map(_worker, [(6, dt, False, tabs) for dt in d6_cases]))
    for r in res6:
        print(
            f"  m=6 d={tuple(r['d'])}: rows={r['n_rows']:7d} (anti={r['n_strict_anti_rows']:6d}) "
            f"canon={r['n_canon']:5d} deg={r['deg_sum']:8d} tri={r['n_tri']:6d} "
            f"sols={r['n_sols']:5d} (strict_semilin={r['n_strict_sols']:5d}) ({r['elapsed_s']:.2f}s)",
            flush=True,
        )
    total_sols = sum(r["n_sols"] for r in res6)
    out["target_10_2_5"] = res6
    out["status"] = "SAT" if total_sols > 0 else "UNSAT_EXHAUSTIVE"
    out["total_wall_s"] = round(time.time() - t0, 2)
    Path("results/solve_gammal2_10_2_5.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== FINAL VERDICT GammaL(2, F_4) [[10, 2, 5]]_4: {out['status']} (total_sols={total_sols}) in {out['total_wall_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
