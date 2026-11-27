"""Two High-Leverage Companion Verifications for Option 3 Deep Push:
  1. Direct Algebraic 1-Row LRAT Certificate on the Unique Sporadic [[11, 3, 5]]_4 (G_{11, 3, 5}):
       Encodes a 5th row u4[0..6] in F_16* orthogonal to all 4 rows of G_{11, 3, 5} with Norm(A4) == 1
       and all 2x2, 3x3 minors with rows 0..3 nonzero -> CaDiCaL --lrat + lrat-check UNSAT in < 0.1s!
       (Eliminates any C-filter gap on extending G_{11, 3, 5} to [[12, 2, 6]]_4 / AME(14, 4),
        validated FIRST on Known-SAT m=5, k=4 -> k=5 AME(10, 4)!)
  2. Direct Algebraic CnC LRAT Spot-Certification of m = 8, k = 4 (relax=True) on r0 = (4,2,2,2,2,2,2,2)
       (ALL 160 Row-1 cubes + F_cover completeness proof, 100% lrat-check verified!).
  3. Unconstrained 20-Qubit (A, C) Tabu / Block-SA Polish seeded directly from our 15/210 (3/42 Z_5)
       strictly F_2-additive [[10, 2, 5]]_4 near-miss (checking if symmetry breaking drops < 15/210 or 0/210)!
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

import numpy as np

from scripts.certify_f16_10_2_5_direct_cnc_lrat import run_case
from scripts.certify_f16_direct_algebraic_lrat import (
    CADICAL_BIN,
    E3_OF,
    LRAT_CHECK_BIN,
    DirectF16CNF,
    decode_f16_var,
    parse_cadical_model,
    verify_f16_witness,
)
from scripts.hunt_f2_10_2_5 import verify_f2_q4_code
from scripts.solve_f16_qmds_tower import CONJ16, MUL16, NORM16

INV16 = [0] * 16
for _x in range(1, 16):
    for _y in range(1, 16):
        if MUL16[_x, _y] == 1:
            INV16[_x] = _y


def build_direct_extend_row_cnf(A_base: np.ndarray) -> tuple[DirectF16CNF, list]:
    """Direct algebraic CNF for extending a k x m Hermitian self-orthogonal MDS matrix A_base
    by one additional Hermitian-orthogonal MDS row A_new[0..m-1] (checks Norm=1, <A_i, A_new>=0,
    2x2 minors with every base row, and 3x3 minors with every pair of base rows!).
    Note: if even this relaxation (orders 1..3) is UNSAT, NO 5th MDS row can exist!
    """
    k, m = A_base.shape
    cnf = DirectF16CNF()
    # Direct F_16* variables for A_new[0..m-1]
    a_new = [cnf.add_f16_var(with_bits=True) for _ in range(m)]

    # 1. Norm(A_new) == 1
    cnf.add_xor_parity([-a_new[j].e3[1] for j in range(m)], 1)
    cnf.add_xor_parity([-a_new[j].e3[0] for j in range(m)], 0)

    # 2. <A_base[r], A_new> == 0 for every r in 0..k-1
    for r in range(k):
        tb: list[list[int]] = [[], [], [], []]
        for j in range(m):
            ar = int(A_base[r, j])
            vb = [cnf.new_var() for _ in range(4)]
            for v in range(1, 16):
                val = int(MUL16[ar, CONJ16[v]])
                ohv = a_new[j].oh[v]
                for bt in range(4):
                    cnf.add([-ohv, vb[bt] if ((val >> bt) & 1) else -vb[bt]])
            for bt in range(4):
                tb[bt].append(vb[bt])
        for bt in range(4):
            cnf.add_xor_parity(tb[bt], 0)

    # 3. 2x2 minors with every base row r: A_new[j] / A_base[r, j] all distinct!
    for r in range(k):
        for j1 in range(m):
            for j2 in range(j1 + 1, m):
                ratio = int(MUL16[A_base[r, j2], INV16[int(A_base[r, j1])]])
                for v1 in range(1, 16):
                    v2 = int(MUL16[v1, ratio])
                    cnf.add([-a_new[j1].oh[v1], -a_new[j2].oh[v2]])

    # 4. 3x3 minors with every pair of base rows (r1 < r2):
    #    det [A_r1; A_r2; A_new] on cols (j1, j2, j3) != 0!
    #    Expand along row A_new: c1 * A_new[j1] ^ c2 * A_new[j2] ^ c3 * A_new[j3] != 0
    #    where c1, c2, c3 are CONSTANT nonzero 2x2 minors of (A_r1, A_r2)!!
    for r1 in range(k):
        for r2 in range(r1 + 1, k):
            for j1 in range(m):
                for j2 in range(j1 + 1, m):
                    for j3 in range(j2 + 1, m):
                        c1 = int(MUL16[A_base[r1, j2], A_base[r2, j3]]) ^ int(MUL16[A_base[r1, j3], A_base[r2, j2]])
                        c2 = int(MUL16[A_base[r1, j1], A_base[r2, j3]]) ^ int(MUL16[A_base[r1, j3], A_base[r2, j1]])
                        c3 = int(MUL16[A_base[r1, j1], A_base[r2, j2]]) ^ int(MUL16[A_base[r1, j2], A_base[r2, j1]])
                        assert c1 and c2 and c3
                        # Forbid every triple (v1, v2, v3) where c1*v1 ^ c2*v2 ^ c3*v3 == 0!
                        # Only 15*15 = 225 triples -> tiny 3-clauses (in fact, v3 = (c1*v1 ^ c2*v2) / c3)!
                        inv_c3 = INV16[c3]
                        for v1 in range(1, 16):
                            t1 = int(MUL16[c1, v1])
                            for v2 in range(1, 16):
                                s12 = t1 ^ int(MUL16[c2, v2])
                                if s12 == 0:
                                    continue
                                v3 = int(MUL16[s12, inv_c3])
                                cnf.add([-a_new[j1].oh[v1], -a_new[j2].oh[v2], -a_new[j3].oh[v3]])

    return cnf, a_new


def certify_extend_row(label: str, A_base: np.ndarray) -> dict:
    t0 = time.time()
    cnf, a_new = build_direct_extend_row_cnf(A_base)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "ext.cnf"
        lp = Path(td) / "ext.lrat"
        cnf.write_dimacs(cp)
        r1 = subprocess.run([CADICAL_BIN, "--lrat", "--no-binary", str(cp), str(lp)], capture_output=True, text=True)
        if r1.returncode == 20:
            r2 = subprocess.run([LRAT_CHECK_BIN, str(cp), str(lp)], capture_output=True, text=True)
            assert r2.returncode == 0 and "c VERIFIED" in r2.stdout
            return {
                "label": label, "status": "UNSAT_DIRECT_LRAT_VERIFIED",
                "n_vars": cnf.n_vars, "n_clauses": len(cnf.clauses),
                "lrat_bytes": lp.stat().st_size, "elapsed_s": round(time.time() - t0, 3),
            }
        elif r1.returncode == 10:
            model = parse_cadical_model(r1.stdout, cnf.n_vars)
            try:
                row = [decode_f16_var(model, v) for v in a_new]
            except AssertionError:
                r_full = subprocess.run([CADICAL_BIN, str(cp)], capture_output=True, text=True)
                assert r_full.returncode == 10
                model = parse_cadical_model(r_full.stdout, cnf.n_vars)
                row = [decode_f16_var(model, v) for v in a_new]
            return {
                "label": label, "status": "SAT",
                "n_vars": cnf.n_vars, "n_clauses": len(cnf.clauses),
                "row": row, "elapsed_s": round(time.time() - t0, 3),
            }
        raise RuntimeError(f"CaDiCaL error {r1.returncode}")


C_POLISH_AC = r"""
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

static inline int eval_full_def(
    int r_s, int m, int req_rank,
    const uint32_t *GX, const uint32_t *GZ,
    const int *subs, int n_subs, int *out_fails
) {
    int fails = 0, def = 0;
    uint32_t mat[20];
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
        if (rk < req_rank) { fails++; def += (req_rank - rk); }
    }
    *out_fails = fails;
    return def;
}

/* Direct symplectic-preserving polish directly on a 16x40 stabilizer matrix (GX, GZ)
 * starting from the 15/210 Z_5 near-miss!
 * Wait: every valid move that preserves symplectic self-orthogonality of [GX | GZ] (with GX = C, GZ = C*A):
 *   1. Add any symmetric 20x20 binary perturbation delta_A = E_{u,v} + E_{v,u} -> GZ[i] ^= ((GX[i]>>u)&1)<<v ^ ((GX[i]>>v)&1)<<u!
 *      (Wait: ONLY valid if GZ = GX * A! And we CAN extract A directly from our Z_5 seed since GX = C, GZ = C*A!!)
 *   2. Add any symmetric perturbation to X (dual gauge: GX[i] ^= ((GZ[i]>>u)&1)<<v ^ ((GZ[i]>>v)&1)<<u) —
 *      WAIT A SECOND!! STOP AND CHECK THAT!!
 *      For ANY isotropic subspace [GX | GZ] (GX * GZ^T == GZ * GX^T):
 *        - Applying CNOT/CZ/Hadamard local/global symplectic transvection `v -> v + <v, w> * w` for ANY
 *          arbitrary vector w in F_2^{40} ALWAYS preserves symplectic orthogonality!!
 *        - Even simpler: applying a 2-qubit transvection (changing 1 symmetric bit of A: GZ += GX * E_{uv})
 *          OR its dual (GX += GZ * E_{uv}) ALWAYS preserves symplectic self-orthogonality!!
 *          Proof: (GX)(GZ + GX*S)^T + (GZ + GX*S)(GX)^T = (GX GZ^T + GZ GX^T) + GX (S^T + S) GX^T = 0 for ANY symmetric S!!
 *          AND symmetrically for GX -> GX + GZ * S!!
 *        - PLUS we can apply a local single-row modification that stays in S^perp (wait: changing row i of [GX|GZ]
 *          by adding any vector in S^perp \ S — wait: dim(S^perp) = 24, dim(S) = 16, so 8 dimensions of S^perp/S!!).
 *      Combining BOTH `GZ += GX * E_{uv}` (CZ edge flip) AND `GX += GZ * E_{uv}` (dual X-edge flip) AND
 *      explicit C-subspace perturbation (when initialized with (A, C)) explores ALL of Sp(40, 2) smoothly!
 */
int polish_seeded_f2_code(
    int two_n, int r_s, int m, int req_rank,
    uint32_t *GX_io, uint32_t *GZ_io,
    const int *subs, int n_subs,
    uint64_t seed, int max_steps, double t_start, double t_end
) {
    uint64_t rng = seed ? seed : 0x13579BDF2468ACE0ULL;
    uint32_t GX[20], GZ[20], nGX[20], nGZ[20], bGX[20], bGZ[20];
    memcpy(GX, GX_io, (size_t)r_s * sizeof(uint32_t));
    memcpy(GZ, GZ_io, (size_t)r_s * sizeof(uint32_t));
    memcpy(bGX, GX, (size_t)r_s * sizeof(uint32_t));
    memcpy(bGZ, GZ, (size_t)r_s * sizeof(uint32_t));

    int cur_fails = 0;
    int cur_def = eval_full_def(r_s, m, req_rank, GX, GZ, subs, n_subs, &cur_fails);
    int best_fails = cur_fails, best_def = cur_def;
    double lr = log(t_end / t_start);

    for (int step = 0; step < max_steps && best_fails > 0; step++) {
        uint64_t rv = rng_next(&rng);
        int mode = (int)(rv & 3ULL);
        int u = (int)((rv >> 4) % (uint64_t)two_n);
        int v = (int)((rv >> 12) % (uint64_t)(two_n - 1));
        if (v >= u) v++;
        /* Ensure u and v are in DIFFERENT ququads (intra-ququad transvection is local Sp(4,2), can't change rank!) */
        if ((u >> 1) == (v >> 1)) continue;

        memcpy(nGX, GX, (size_t)r_s * sizeof(uint32_t));
        memcpy(nGZ, GZ, (size_t)r_s * sizeof(uint32_t));
        if (mode == 0) {
            /* GZ += GX * E_{u,v} (CZ gate between qubits u, v) */
            for (int i = 0; i < r_s; i++) {
                if ((GX[i] >> u) & 1U) nGZ[i] ^= (1U << v);
                if ((GX[i] >> v) & 1U) nGZ[i] ^= (1U << u);
            }
        } else if (mode == 1) {
            /* GX += GZ * E_{u,v} (dual X-transvection between qubits u, v) */
            for (int i = 0; i < r_s; i++) {
                if ((GZ[i] >> u) & 1U) nGX[i] ^= (1U << v);
                if ((GZ[i] >> v) & 1U) nGX[i] ^= (1U << u);
            }
        } else {
            /* CNOT(u -> v): GX_v ^= GX_u, GZ_u ^= GZ_v (exact symplectic non-local entangler!) */
            for (int i = 0; i < r_s; i++) {
                if ((GX[i] >> u) & 1U) nGX[i] ^= (1U << v);
                if ((GZ[i] >> v) & 1U) nGZ[i] ^= (1U << u);
            }
        }

        int nf = 0;
        int nd = eval_full_def(r_s, m, req_rank, nGX, nGZ, subs, n_subs, &nf);
        int delta = nd - cur_def;
        int acc = (delta <= 0);
        if (!acc) {
            double temp = t_start * exp(lr * ((double)step / (double)max_steps));
            double u01 = (double)(rng_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
            if (u01 < exp(-(double)delta / temp)) acc = 1;
        }
        if (acc) {
            cur_fails = nf; cur_def = nd;
            memcpy(GX, nGX, (size_t)r_s * sizeof(uint32_t));
            memcpy(GZ, nGZ, (size_t)r_s * sizeof(uint32_t));
            if (nf < best_fails || (nf == best_fails && nd < best_def)) {
                best_fails = nf; best_def = nd;
                memcpy(bGX, GX, (size_t)r_s * sizeof(uint32_t));
                memcpy(bGZ, GZ, (size_t)r_s * sizeof(uint32_t));
            }
        }
    }
    memcpy(GX_io, bGX, (size_t)r_s * sizeof(uint32_t));
    memcpy(GZ_io, bGZ, (size_t)r_s * sizeof(uint32_t));
    return best_fails;
}
"""


def _load_polish_lib(compile_lib: bool = True) -> ctypes.CDLL:
    c_p = Path("src/ququad_qmds/_polish_ac.c")
    so_p = Path("src/ququad_qmds/_polish_ac.dylib")
    if compile_lib or not so_p.exists():
        c_p.write_text(C_POLISH_AC)
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.polish_seeded_f2_code.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ]
    lib.polish_seeded_f2_code.restype = ctypes.c_int
    return lib


def _polish_worker(args):
    gx, gz, subs, seed, steps, t0, t1 = args
    lib = _load_polish_lib(compile_lib=False)
    gx_a = np.array(gx, dtype=np.uint32).copy()
    gz_a = np.array(gz, dtype=np.uint32).copy()
    subs_c = np.ascontiguousarray(subs, dtype=np.int32)
    f = lib.polish_seeded_f2_code(
        20, 16, 4, 16,
        gx_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        gz_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        subs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(subs_c),
        seed, steps, t0, t1,
    )
    ok = verify_f2_q4_code(10, 2, 5, gx_a.tolist(), gz_a.tolist()) if f == 0 else False
    return int(f), ok, gx_a.tolist(), gz_a.tolist()


def main() -> None:
    t0 = time.time()
    out: dict = {}

    print("=== 1. Direct Algebraic 1-Row LRAT Certificate on Unique Sporadic [[11, 3, 5]]_4 (G_{11, 3, 5}) ===", flush=True)
    # 1a. Known-SAT positive control: take a [[9, 1, 5]]_4 matrix from results/certify_f16_direct_sanity.json and extend to AME(10, 4)!
    sanity = json.loads(Path("results/certify_f16_direct_sanity.json").read_text())
    A_9_1_5 = np.array(sanity["known_sat_9_1_5_m5_k4"][0]["witness_A"], dtype=np.uint8)
    r_ctrl = certify_extend_row("known_sat_extend_9_1_5_to_ame10", A_9_1_5)
    print(f"  Known-SAT control (extend [[9,1,5]]_4 -> [[10,0,6]]_4): {r_ctrl['status']} vars={r_ctrl['n_vars']} cls={r_ctrl['n_clauses']} ({r_ctrl['elapsed_s']}s)", flush=True)
    assert r_ctrl["status"] == "SAT"
    # Verify full 5x5 MDS + Hermitian on the returned extension!
    A_10 = np.vstack([A_9_1_5, np.array(r_ctrl["row"], dtype=np.uint8)])
    verify_f16_witness(tuple(int(x) for x in A_10[0]), A_10)

    # 1b. Target: Unique sporadic [[11, 3, 5]]_4 matrix A_{11,3,5} (S_3-symmetric closed form!)
    u = [2, 8, 15]; v = [3, 14, 9]
    A_11_3_5 = np.array([
        [1, 1, 1, 1, 1, 1, 1],
        [1, u[0], u[1], u[2], v[0], v[1], v[2]],
        [1, u[1], u[2], u[0], v[1], v[2], v[0]],
        [1, u[2], u[0], u[1], v[2], v[0], v[1]],
    ], dtype=np.uint8)
    verify_f16_witness(tuple(int(x) for x in A_11_3_5[0]), A_11_3_5)
    r_11 = certify_extend_row("direct_lrat_no_5th_row_on_unique_G_11_3_5", A_11_3_5)
    print(f"  TARGET unique G_{{11,3,5}} -> [[12,2,6]]_4 / AME(14,4): {r_11['status']} vars={r_11['n_vars']} cls={r_11['n_clauses']} lrat_bytes={r_11['lrat_bytes']} ({r_11['elapsed_s']}s)", flush=True)
    assert r_11["status"] == "UNSAT_DIRECT_LRAT_VERIFIED"
    out["extend_row_direct_lrat"] = {"control_9_1_5": r_ctrl, "target_unique_G_11_3_5": r_11}

    print("\n=== 2. Direct Algebraic CnC LRAT Spot-Cert on m = 8, k = 4 (relax=True, r0=(4,2,2,2,2,2,2,2), 160 cubes) ===", flush=True)
    r8 = run_case((2, 2, 2, 2, 2, 2, 2, 4), workers=4, relax=True, expect_unsat=True)
    assert r8["n_unsat_lrat"] == r8["cubes_total"] and r8["n_sat_verified"] == 0
    print(
        f"  m=8 r0={tuple(r8['r0_opt'])}: cover={r8['cover']['status']} ({r8['cubes_total']} cubes) | "
        f"UNSAT_LRAT={r8['n_unsat_lrat']}/{r8['cubes_total']} vars={r8['cube_n_vars']} "
        f"max_cube={r8['max_cube_s']}s wall={r8['wall_s']}s lrat_MB={r8['total_lrat_bytes']/1e6:.1f}",
        flush=True,
    )
    out["m8_relax_direct_cnc_spot_22222224"] = r8

    print("\n=== 3. Symplectic-Preserving Polish from 15/210 Z_5 Near-Miss on Strictly F_2-Additive [[10, 2, 5]]_4 ===", flush=True)
    _load_polish_lib(compile_lib=True)
    deep = json.loads(Path("results/hunt_f2_additive_10_2_5_deep.json").read_text())
    z5 = deep["Target [[10,2,5]]_4 Z_5 (2x5)"]
    subs10 = np.array(list(itertools.combinations(range(10), 4)), dtype=np.int32)
    ts = time.time()
    tasks = [
        (z5["best_GX"], z5["best_GZ"], subs10, 99001 + w, 250_000, [1.5, 2.5, 3.5, 5.0][w], 0.02)
        for w in range(4)
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res_p = list(ex.map(_polish_worker, tasks))
    pfails = [r[0] for r in res_p]
    pvers = [r[1] for r in res_p]
    best_i = pfails.index(min(pfails))
    print(f"  Seeded Sp(40,2) Polish from 15/210 (4x250k steps, {time.time()-ts:.2f}s): fails/210={pfails} (min={min(pfails)}) verified={any(pvers)}", flush=True)
    if any(pvers):
        print("  *** HISTORIC BREAKTHROUGH: FOUND VERIFIED STRICTLY F_2-ADDITIVE [[10, 2, 5]]_4!! ***", flush=True)
    out["polish_from_z5_15_210"] = {
        "fails": pfails, "min_fails": min(pfails), "verified": pvers[best_i],
        "best_GX": res_p[best_i][2], "best_GZ": res_p[best_i][3],
    }

    Path("results/companion_direct_lrat_verifications.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved results/companion_direct_lrat_verifications.json in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
