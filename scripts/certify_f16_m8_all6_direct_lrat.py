#!/usr/bin/env python3
r"""
100% End-to-End Two-Level Direct Algebraic Cube-and-Conquer LRAT Certifier for ALL 6/6
Canonical Cases of F_16-linear [[12, 4, 5]]_4 (m = 8, k = 4) QMDS Codes!

Zero-Trust Architecture (ZERO C pre-filter trusted!):
  For each of the 6 canonical Row-0 orbits r0 (permuted to r0_opt with smallest equal block first):
    1. Level-1 Completeness (F_cover1(r0_opt), CaDiCaL 3.1.0 --lrat + lrat-check):
         Certifies that {C_1, ..., C_T} contains EVERY valid Row-1 vector u0 in (F_16*)^8
         modulo sound pure-CNF symmetry breaking:
           - U_5 row scaling e5(A1[0]) == 0
           - e3(u0[0]) <= e3(u0[j]) on B0 \ {0}
           - strict sorting inside B0 \ {0} and every other equal-r0 block B
           - on cases where column 1 is a singleton after fixing col 0 (namely (1,1,2,2,2,4,4,4)
             and (2,4,1^6)), F_4-conjugation x -> x^4 + U_5 col scaling + U_5 Row-1 scaling by
             lambda (e5(lambda) = -2*e5(r0_opt[0]) mod 5) + within-block re-sorting fixes r0_opt,
             u0[0], and all e3(u0[*]), and acts as the exact involution
             tau(e) = (-e - 2*e5(r0_opt[0])) mod 5 on e5(u0[1]), soundly restricting e5(u0[1])
             to its fundamental domain {e : e <= tau(e)}.
    2. Level-2 Completeness per Row-1 cube C_i (F_cover2(r0_opt, C_i), CaDiCaL 3.1.0 --lrat + lrat-check):
         Builds the exact algebraic 1-unknown-row CNF F_1row(r0_opt, C_i) over u1 in (F_16*)^8
         enforcing:
           - Norm(A2) == 1 (2 binary XOR parity trees)
           - <r0, A2>_H == 0 and <A1, A2>_H == 0 via the exact invertible 2x2 F_16 RREF
             expressing x_{m-2}, x_{m-1} from x_0..x_{m-3} (verified identically equivalent)
           - U_5 row scaling e5(A2[0]) == 0
           - ALL C(m, 2) order-2 MDS minors of (r0, A2) and (A1, A2)
           - ALL C(m, 3) order-3 MDS minors of (r0, A1, A2) as direct ternary clauses.
         An untrusted fast helper enumerates all valid solutions {D_1, ..., D_s} (avg s ~ 0.6),
         blocking clauses NOT(u1 == D_t) are conjoined, and CaDiCaL --lrat + lrat-check formally
         certifies F_cover2(r0_opt, C_i) UNSAT (proving ZERO valid Row-2/Row-3 vectors were missed!).
    3. Exact Pure-Python Pair Compatibility Check on {D_1, ..., D_s}:
         Since BOTH Row 2 (u1) and Row 3 (u2) must belong to {D_1, ..., D_s} and be distinct,
         checking every pair (D_a, D_b) (1 <= a < b <= s) against <A2, A3>_H == 0 and order-2/3
         MDS minors in exact pure-Python F_16 arithmetic certifies ZERO valid 4-row extensions!

Validated FIRST on satisfiable controls:
  - m = 5, k = 4 ([[9, 1, 5]]_4, all 4 canonical cases, including conjugation-broken (1,1,1,2,2)
    permuted to (2,2,1,1,1)): passes F_cover1 & all F_cover2 lrat-check proofs AND recovers
    verified 4-row witnesses!
  - m = 7, k = 4 ([[11, 3, 5]]_4, r0 = (1^7)):
    passes F_cover1 & all F_cover2 lrat-check proofs AND recovers verified G_11 witnesses!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.certify_f16_10_2_5_direct_cnc_lrat import (
    INV16,
    equal_blocks,
    order_r0_opt,
)
from scripts.certify_f16_direct_algebraic_lrat import (
    CADICAL_BIN,
    E3_OF,
    E5_OF,
    LRAT_CHECK_BIN,
    DirectF16CNF,
    verify_f16_witness,
)
from scripts.solve_f16_qmds_tower import CONJ16, MUL16, NORM16

# Fast UNTRUSTED C enumerator to pre-list {D_1..D_s} for a given (r0, u0) in ~0.05 ms.
# Completely outside the TCB: if it ever missed a valid u1, F_cover2 would be SAT and abort!
UNTRUSTED_ENUM_C = r"""
#include <stdint.h>

static uint8_t MUL16[16][16];
static uint8_t INV16[16];
static uint8_t CONJ16[16];
static uint8_t NORM_F4[16]; /* 1->1, 6->2, 7->3 */
static uint8_t E5_OF[16];

void init_f16(const uint8_t *mul_flat, const uint8_t *inv_in, const uint8_t *conj_in,
              const uint8_t *nf4_in, const uint8_t *e5_in) {
    for (int a = 0; a < 16; a++) {
        INV16[a] = inv_in[a];
        CONJ16[a] = conj_in[a];
        NORM_F4[a] = nf4_in[a];
        E5_OF[a] = e5_in[a];
        for (int b = 0; b < 16; b++) MUL16[a][b] = mul_flat[a * 16 + b];
    }
}

/* Enumerate ALL u1[0..m-1] in F_16* (m <= 8) compatible with fixed (r0, u0):
 * e5(r0[0]*u1[0])==0, Norm(r0*u1)==1, <r0, r0*u1>_H==0, <r0*u0, r0*u1>_H==0,
 * order-2 (r0, u1) & (u0, u1), and ALL C(m,3) order-3 (r0, u0, u1).
 */
int enum_u1_for_cube(int m, const uint8_t *r0, const uint8_t *u0, int max_sols, uint8_t *out_sols) {
    uint8_t norm_r0[8], c6[8], c7[8], u0_inv[8];
    for (int j = 0; j < m; j++) {
        /* raw norm in F16: 1, 6, 7 */
        uint8_t nr = MUL16[r0[j]][CONJ16[r0[j]]];
        norm_r0[j] = nr;
        u0_inv[j] = INV16[u0[j]];
    }
    uint8_t d67_inv = INV16[u0[m - 2] ^ u0[m - 1]];
    for (int j = 0; j < m - 2; j++) {
        c6[j] = MUL16[MUL16[norm_r0[j]][u0[j] ^ u0[m - 1]]][MUL16[INV16[norm_r0[m - 2]]][d67_inv]];
        c7[j] = MUL16[MUL16[norm_r0[j]][u0[j] ^ u0[m - 2]]][MUL16[INV16[norm_r0[m - 1]]][d67_inv]];
    }
    /* Precompute order-3 forbidden ratio tables: ratio[j1][j2][j3] = (u0[j3]^u0[j1]) / (u0[j2]^u0[j1]) */
    uint8_t tri_rat[8][8][8];
    for (int j1 = 0; j1 < m; j1++)
        for (int j2 = j1 + 1; j2 < m; j2++) {
            uint8_t inv12 = INV16[u0[j2] ^ u0[j1]];
            for (int j3 = j2 + 1; j3 < m; j3++)
                tri_rat[j1][j2][j3] = MUL16[u0[j3] ^ u0[j1]][inv12];
        }

    uint8_t u1[8];
    int n_sols = 0;
    int req_e5 = (5 - E5_OF[r0[0]]) % 5;

    /* Recursive DFS over j = 0..m-3, then directly compute u1[m-2] and u1[m-1] from exact RREF! */
    uint16_t used_u[8] = {0}, used_q[8] = {0};
    uint8_t s6[8] = {0}, s7[8] = {0}, nf[8] = {0};

    /* Stack-based recursion for m <= 8 */
    int pos = 0;
    uint8_t next_v[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    while (pos >= 0) {
        if (pos == m - 2) {
            /* Directly determine x6 = s6[pos], x7 = s7[pos] => u1[m-2] = conj(x6), u1[m-1] = conj(x7) */
            uint8_t x6 = s6[pos], x7 = s7[pos];
            if (x6 && x7) {
                uint8_t v6 = CONJ16[x6], v7 = CONJ16[x7];
                if (v6 != v7) {
                    uint8_t ntot = nf[pos] ^ NORM_F4[MUL16[r0[m - 2]][v6]] ^ NORM_F4[MUL16[r0[m - 1]][v7]];
                    if (ntot == 1) {
                        uint8_t q6 = MUL16[v6][u0_inv[m - 2]], q7 = MUL16[v7][u0_inv[m - 1]];
                        if (q6 != q7 &&
                            !((used_u[pos] >> v6) & 1U) && !((used_u[pos] >> v7) & 1U) &&
                            !((used_q[pos] >> q6) & 1U) && !((used_q[pos] >> q7) & 1U)) {
                            u1[m - 2] = v6; u1[m - 1] = v7;
                            int ok = 1;
                            /* Check all order-3 triples involving m-2 or m-1 */
                            for (int j1 = 0; j1 < m - 2 && ok; j1++) {
                                for (int j2 = j1 + 1; j2 < m - 2 && ok; j2++) {
                                    uint8_t d12 = u1[j2] ^ u1[j1];
                                    if ((u1[j1] ^ MUL16[d12][tri_rat[j1][j2][m - 2]]) == v6) { ok = 0; break; }
                                    if ((u1[j1] ^ MUL16[d12][tri_rat[j1][j2][m - 1]]) == v7) { ok = 0; break; }
                                }
                                if (ok) {
                                    uint8_t d16 = v6 ^ u1[j1];
                                    if ((u1[j1] ^ MUL16[d16][tri_rat[j1][m - 2][m - 1]]) == v7) ok = 0;
                                }
                            }
                            if (ok) {
                                if (n_sols < max_sols) {
                                    for (int t = 0; t < m; t++) out_sols[n_sols * m + t] = u1[t];
                                }
                                n_sols++;
                            }
                        }
                    }
                }
            }
            pos--;
            continue;
        }

        uint8_t v = next_v[pos];
        if (v > 15) {
            next_v[pos] = 1;
            pos--;
            continue;
        }
        next_v[pos] = (uint8_t)(v + 1);
        if (pos == 0 && E5_OF[v] != req_e5) continue;
        if ((used_u[pos] >> v) & 1U) continue;
        uint8_t q = MUL16[v][u0_inv[pos]];
        if ((used_q[pos] >> q) & 1U) continue;
        int ok = 1;
        for (int j1 = 0; j1 < pos - 1 && ok; j1++) {
            for (int j2 = j1 + 1; j2 < pos; j2++) {
                uint8_t forbid = u1[j1] ^ MUL16[u1[j2] ^ u1[j1]][tri_rat[j1][j2][pos]];
                if (forbid == v) { ok = 0; break; }
            }
        }
        if (!ok) continue;
        u1[pos] = v;
        uint8_t xv = CONJ16[v];
        used_u[pos + 1] = used_u[pos] | (uint16_t)(1U << v);
        used_q[pos + 1] = used_q[pos] | (uint16_t)(1U << q);
        s6[pos + 1] = s6[pos] ^ MUL16[c6[pos]][xv];
        s7[pos + 1] = s7[pos] ^ MUL16[c7[pos]][xv];
        nf[pos + 1] = nf[pos] ^ NORM_F4[MUL16[r0[pos]][v]];
        pos++;
        next_v[pos] = 1;
    }
    return n_sols;
}
"""


def has_col1_conj_symmetry(r0_opt: tuple[int, ...]) -> bool:
    r"""True iff column 1 sits alone after fixing column 0 (so F_4-conjugation x->x^4 + U_5 col scaling
    + U_5 Row-1 scaling lambda (e5(lambda) = -2*e5(r0[0]) mod 5) + within-block re-sorting fixes r0_opt,
    u0[0], and all e3(u0[*]), and maps e5(u0[1]) -> tau(e5(u0[1])) = (-e5(u0[1]) - 2*e5(r0[0])) mod 5
    without interacting with the equal-block strict sorting!).
    Specifically, either |B0| == 2 (so B0 \ {0} = {1} is a singleton) OR (|B0| == 1 and |B1| == 1).
    """
    blocks = equal_blocks(r0_opt)
    return (len(blocks[0]) == 2) or (len(blocks[0]) == 1 and len(blocks) >= 2 and len(blocks[1]) == 1)


def allowed_e5_col1(r0_opt: tuple[int, ...]) -> list[int]:
    """Fundamental domain {e in Z/5Z : e <= tau(e)} of the exact conjugation involution
    tau(e) = (-e - 2*e5(r0_opt[0])) mod 5 on e5(u0[1]).
    """
    shift = (-2 * E5_OF[r0_opt[0]]) % 5
    return [e for e in range(5) if e <= ((-e + shift) % 5)]


def verify_conj_involution_exact(r0_opt: tuple[int, ...], full_cubes: list[tuple[int, ...]]) -> None:
    """Exhaustively assert that the conjugation + U_5 scaling + block-sort map is an exact
    involution on full_cubes sending e5(u0[1]) -> (-e5(u0[1]) - 2*e5(r0_opt[0])) mod 5."""
    cset = set(full_cubes)
    blocks = equal_blocks(r0_opt)
    shift = (-2 * E5_OF[r0_opt[0]]) % 5
    lam = next(v for v in range(1, 16) if E3_OF[v] == 0 and E5_OF[v] == shift)
    for u0 in full_cubes:
        u_img = [int(MUL16[lam, int(CONJ16[v])]) for v in u0]
        for idx_b, B in enumerate(blocks):
            sub = B[1:] if idx_b == 0 else B
            vals = sorted(u_img[j] for j in sub)
            for j, val in zip(sub, vals):
                u_img[j] = val
        u_t = tuple(u_img)
        assert u_t in cset, f"Conjugation image missing from cubes: r0={r0_opt}, u0={u0} -> {u_t}"
        assert u_t[0] == u0[0], f"u0[0] not fixed under conjugation: {u0[0]} -> {u_t[0]}"
        assert E5_OF[u_t[1]] == ((-E5_OF[u0[1]] + shift) % 5), "e5(u0[1]) involution mismatch!"


def enum_row1_cubes_sym(r0_opt: tuple[int, ...], use_conj_sym: bool = True) -> list[tuple[int, ...]]:
    """Enumerate all valid Row-1 vectors u0 satisfying the exact Level-1 symmetry-breaking rules."""
    from scripts.certify_f16_10_2_5_direct_cnc_lrat import enum_row1_cubes

    cubes = enum_row1_cubes(r0_opt)
    if use_conj_sym and has_col1_conj_symmetry(r0_opt):
        verify_conj_involution_exact(r0_opt, cubes)
        allowed = set(allowed_e5_col1(r0_opt))
        cubes = [c for c in cubes if E5_OF[c[1]] in allowed]
    return cubes


def build_cover1_cnf_sym(r0_opt: tuple[int, ...], cubes: list[tuple[int, ...]], use_conj_sym: bool = True) -> DirectF16CNF:
    """Build exact Level-1 completeness CNF F_cover1(r0_opt) with optional sound col-1 conjugation break."""
    m = len(r0_opt)
    cnf = DirectF16CNF()
    r0_e3 = [E3_OF[v] for v in r0_opt]
    r0_e5 = [E5_OF[v] for v in r0_opt]
    norm_r0 = [int(NORM16[v]) for v in r0_opt]
    u0 = [cnf.add_f16_var(with_bits=True) for _ in range(m)]

    cnf.add_xor_parity([-u0[j].e3[(1 - r0_e3[j]) % 3] for j in range(m)], 1)
    cnf.add_xor_parity([-u0[j].e3[(0 - r0_e3[j]) % 3] for j in range(m)], 0)

    term_bits: list[list[int]] = [[], [], [], []]
    for j in range(m):
        nr = norm_r0[j]
        tb = [cnf.new_var() for _ in range(4)]
        for v in range(1, 16):
            val = int(MUL16[nr, int(CONJ16[v])])
            ohv = u0[j].oh[v]
            for bt in range(4):
                cnf.add([-ohv, tb[bt] if ((val >> bt) & 1) else -tb[bt]])
        for bt in range(4):
            term_bits[bt].append(tb[bt])
    for bt in range(4):
        cnf.add_xor_parity(term_bits[bt], 0)

    cnf.add_all_diff(u0)
    cnf.add([u0[0].e5[(-r0_e5[0]) % 5]])
    blocks = equal_blocks(r0_opt)
    B0 = blocks[0]
    for j in B0[1:]:
        for a in range(3):
            for b in range(a):
                cnf.add([-u0[0].e3[a], -u0[j].e3[b]])
    for idx in range(1, len(B0) - 1):
        cnf.add_strict_lt(u0[B0[idx]], u0[B0[idx + 1]])
    for B in blocks[1:]:
        for idx in range(len(B) - 1):
            cnf.add_strict_lt(u0[B[idx]], u0[B[idx + 1]])

    if use_conj_sym and has_col1_conj_symmetry(r0_opt):
        allowed = set(allowed_e5_col1(r0_opt))
        for e in range(5):
            if e not in allowed:
                cnf.add([-u0[1].e5[e]])

    for c in cubes:
        cnf.add([-u0[j].oh[c[j]] for j in range(m)])
    return cnf


def certify_cover1(r0_opt: tuple[int, ...], cubes: list[tuple[int, ...]], use_conj_sym: bool = True) -> dict:
    t0 = time.time()
    cnf = build_cover1_cnf_sym(r0_opt, cubes, use_conj_sym=use_conj_sym)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "cover1.cnf"
        lp = Path(td) / "cover1.lrat"
        cnf.write_dimacs(cp)
        r = subprocess.run([str(CADICAL_BIN), str(cp), "--lrat=true", "--binary=false", str(lp)], capture_output=True, text=True)
        assert r.returncode == 20, f"F_cover1 NOT UNSAT (rc={r.returncode}) for r0={r0_opt}!"
        chk = subprocess.run([str(LRAT_CHECK_BIN), str(cp), str(lp)], capture_output=True, text=True)
        assert chk.returncode == 0 and "c VERIFIED" in chk.stdout, f"lrat-check failed on F_cover1: {chk.stdout}"
        return {
            "status": "COVER1_LRAT_VERIFIED",
            "n_vars": cnf.n_vars,
            "n_clauses": len(cnf.clauses),
            "lrat_bytes": lp.stat().st_size,
            "elapsed_s": round(time.time() - t0, 3),
        }


def build_rref_cover2_cnf(r0_opt: tuple[int, ...], u0: tuple[int, ...], sols: list[tuple[int, ...]]) -> DirectF16CNF:
    """Exact pure-algebraic Level-2 completeness CNF F_cover2(r0_opt, u0) with exact 2x2 F_16 RREF."""
    m = len(r0_opt)
    cnf = DirectF16CNF()
    r0_e5 = [E5_OF[v] for v in r0_opt]
    norm_r0 = [int(NORM16[v]) for v in r0_opt]
    u0_inv = [INV16[v] for v in u0]

    oh = [[0] + [cnf.new_var() for _ in range(15)] for _ in range(m)]
    for j in range(m):
        cnf.add(oh[j][1:])
        for a in range(1, 16):
            for b in range(a + 1, 16):
                cnf.add([-oh[j][a], -oh[j][b]])
    allowed0 = [v for v in range(1, 16) if (E5_OF[v] + r0_e5[0]) % 5 == 0]
    for v in range(1, 16):
        if v not in allowed0:
            cnf.add([-oh[0][v]])

    # Exact 2x2 F_16 RREF of (<r0, A2>_H == 0, <A1, A2>_H == 0)
    d67_inv = INV16[u0[m - 2] ^ u0[m - 1]]
    c6 = [int(MUL16[MUL16[norm_r0[j], u0[j] ^ u0[m - 1]], MUL16[INV16[norm_r0[m - 2]], d67_inv]]) for j in range(m - 2)]
    c7 = [int(MUL16[MUL16[norm_r0[j], u0[j] ^ u0[m - 2]], MUL16[INV16[norm_r0[m - 1]], d67_inv]]) for j in range(m - 2)]

    def bind_bits_bij(oh_j: list[int]) -> list[int]:
        bits = [cnf.new_var() for _ in range(4)]
        for v in range(1, 16):
            val = int(CONJ16[v])
            ov = oh_j[v]
            for bt in range(4):
                cnf.add([-ov, bits[bt] if ((val >> bt) & 1) else -bits[bt]])
            cnf.add([ov] + [(-bits[bt] if ((val >> bt) & 1) else bits[bt]) for bt in range(4)])
        cnf.add(bits)
        return bits

    x6_bits = bind_bits_bij(oh[m - 2])
    x7_bits = bind_bits_bij(oh[m - 1])
    tb6 = [[x6_bits[bt]] for bt in range(4)]
    tb7 = [[x7_bits[bt]] for bt in range(4)]

    nb: list[list[int]] = [[], []]
    for j in range(m):
        nv = [cnf.new_var() for _ in range(2)]
        for v in range(1, 16):
            n_f4 = {1: 1, 6: 2, 7: 3}[int(NORM16[int(MUL16[r0_opt[j], v])])]
            ov = oh[j][v]
            for bt in range(2):
                cnf.add([-ov, nv[bt] if ((n_f4 >> bt) & 1) else -nv[bt]])
        nb[0].append(nv[0])
        nb[1].append(nv[1])
    cnf.add_xor_parity(nb[0], 1)
    cnf.add_xor_parity(nb[1], 0)

    for j in range(m - 2):
        v6 = [cnf.new_var() for _ in range(4)]
        v7 = [cnf.new_var() for _ in range(4)]
        for v in range(1, 16):
            vc = int(CONJ16[v])
            val6 = int(MUL16[c6[j], vc])
            val7 = int(MUL16[c7[j], vc])
            ov = oh[j][v]
            for bt in range(4):
                cnf.add([-ov, v6[bt] if ((val6 >> bt) & 1) else -v6[bt]])
                cnf.add([-ov, v7[bt] if ((val7 >> bt) & 1) else -v7[bt]])
        for bt in range(4):
            tb6[bt].append(v6[bt])
            tb7[bt].append(v7[bt])
    for bt in range(4):
        cnf.add_xor_parity(tb6[bt], 0)
        cnf.add_xor_parity(tb7[bt], 0)

    # Order-2 MDS minors of (r0, A2) and (A1, A2)
    for j1 in range(m):
        for j2 in range(j1 + 1, m):
            ratio = int(MUL16[u0[j2], u0_inv[j1]])
            for v in range(1, 16):
                cnf.add([-oh[j1][v], -oh[j2][v]])
                cnf.add([-oh[j1][v], -oh[j2][int(MUL16[v, ratio])]])

    # Order-3 MDS minors of (r0, A1, A2)
    for j1 in range(m - 2):
        for j2 in range(j1 + 1, m - 1):
            d12 = u0[j2] ^ u0[j1]
            inv_d12 = INV16[d12]
            for j3 in range(j2 + 1, m):
                ratio = int(MUL16[u0[j3] ^ u0[j1], inv_d12])
                for v1 in (allowed0 if j1 == 0 else range(1, 16)):
                    for v2 in range(1, 16):
                        if v1 == v2:
                            continue
                        v3 = v1 ^ int(MUL16[v2 ^ v1, ratio])
                        if v3 != 0:
                            cnf.add([-oh[j1][v1], -oh[j2][v2], -oh[j3][v3]])

    # Blocking clauses for all enumerated solutions {D_1..D_s} (defensive range check keeps C helper outside TCB)
    for dvec in sols:
        assert len(dvec) == m and all(1 <= x <= 15 for x in dvec), f"Invalid dvec from untrusted helper: {dvec}"
        cnf.add([-oh[j][dvec[j]] for j in range(m)])
    return cnf


def pair_compatible_pure_py(r0_opt: tuple[int, ...], u0: tuple[int, ...], d1: tuple[int, ...], d2: tuple[int, ...]) -> bool:
    """Exact pure-Python check whether (d1, d2) can be Rows 2 & 3 extending (r0_opt, u0) to k=4 MDS Hermitian."""
    m = len(r0_opt)
    # 1. <A2, A3>_H == 0
    ip = 0
    for j in range(m):
        ip ^= int(MUL16[NORM16[r0_opt[j]], MUL16[d1[j], CONJ16[d2[j]]]])
    if ip != 0:
        return False
    # 2. Order-2 MDS of (A2, A3): d2[j]/d1[j] all distinct
    ratios = [int(MUL16[d2[j], INV16[d1[j]]]) for j in range(m)]
    if len(set(ratios)) != m:
        return False
    # 3. Order-3 MDS of (r0, A2, A3): slopes (d2[j]^d2[j1])/(d1[j]^d1[j1]) distinct for j > j1
    for j1 in range(m - 2):
        seen = set()
        for j in range(j1 + 1, m):
            s = int(MUL16[d2[j] ^ d2[j1], INV16[d1[j] ^ d1[j1]]])
            if s in seen:
                return False
            seen.add(s)
    # 4. Full 4x4 MDS verification via verify_f16_witness
    A = np.zeros((4, m), dtype=np.uint8)
    for j in range(m):
        A[0, j] = r0_opt[j]
        A[1, j] = int(MUL16[r0_opt[j], u0[j]])
        A[2, j] = int(MUL16[r0_opt[j], d1[j]])
        A[3, j] = int(MUL16[r0_opt[j], d2[j]])
    try:
        verify_f16_witness(r0_opt, A)
        return True
    except AssertionError:
        return False


def _worker_batch(args: tuple) -> dict:
    so_path, r0_opt, chunk_cubes = args
    m = len(r0_opt)
    lib = ctypes.CDLL(so_path)
    lib.init_f16.argtypes = [ctypes.POINTER(ctypes.c_uint8)] * 5
    lib.enum_u1_for_cube.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.enum_u1_for_cube.restype = ctypes.c_int

    mul_flat = (ctypes.c_uint8 * 256)(*[int(MUL16[a, b]) for a in range(16) for b in range(16)])
    inv_c = (ctypes.c_uint8 * 16)(*INV16)
    conj_c = (ctypes.c_uint8 * 16)(*[int(CONJ16[x]) for x in range(16)])
    nf4_c = (ctypes.c_uint8 * 16)(*[{0: 0, 1: 1, 6: 2, 7: 3}[int(NORM16[x])] for x in range(16)])
    e5_c = (ctypes.c_uint8 * 16)(*E5_OF)
    lib.init_f16(mul_flat, inv_c, conj_c, nf4_c, e5_c)

    r0_c = (ctypes.c_uint8 * m)(*r0_opt)
    max_sols = 2048
    out_buf = (ctypes.c_uint8 * (max_sols * m))()

    n_done = 0
    n_u1_sols_tot = 0
    max_u1_sols = 0
    n_pairs_checked = 0
    n_4row_sat = 0
    sample_sat_A = None
    lrat_bytes_tot = 0
    max_cube_s = 0.0
    vars_seen = 0
    cls_min = 10**9
    cls_max = 0

    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "f2.cnf"
        lp = Path(td) / "f2.lrat"
        for u0 in chunk_cubes:
            t0 = time.time()
            u0_c = (ctypes.c_uint8 * m)(*u0)
            ns = int(lib.enum_u1_for_cube(m, r0_c, u0_c, max_sols, out_buf))
            assert ns < max_sols, f"Overflowed max_sols={max_sols}: got {ns}"
            sols = [tuple(int(out_buf[i * m + j]) for j in range(m)) for i in range(ns)]

            cnf = build_rref_cover2_cnf(r0_opt, u0, sols)
            cnf.write_dimacs(cp)
            r = subprocess.run(
                [str(CADICAL_BIN), "--unsat", str(cp), "--lrat=true", "--binary=false", str(lp)],
                capture_output=True,
                text=True,
            )
            assert r.returncode == 20, f"F_cover2 NOT UNSAT (rc={r.returncode}) for r0={r0_opt}, u0={u0}!"
            chk = subprocess.run([str(LRAT_CHECK_BIN), str(cp), str(lp)], capture_output=True, text=True)
            assert chk.returncode == 0 and "c VERIFIED" in chk.stdout, f"lrat-check FAILED on F_cover2!"

            dt = time.time() - t0
            lrat_bytes_tot += lp.stat().st_size
            if dt > max_cube_s:
                max_cube_s = dt
            vars_seen = cnf.n_vars
            nc = len(cnf.clauses)
            if nc < cls_min:
                cls_min = nc
            if nc > cls_max:
                cls_max = nc
            n_done += 1
            n_u1_sols_tot += ns
            if ns > max_u1_sols:
                max_u1_sols = ns

            for a in range(ns):
                for b in range(a + 1, ns):
                    n_pairs_checked += 1
                    if pair_compatible_pure_py(r0_opt, u0, sols[a], sols[b]):
                        n_4row_sat += 1
                        if sample_sat_A is None:
                            sample_sat_A = [
                                list(r0_opt),
                                [int(MUL16[r0_opt[j], u0[j]]) for j in range(m)],
                                [int(MUL16[r0_opt[j], sols[a][j]]) for j in range(m)],
                                [int(MUL16[r0_opt[j], sols[b][j]]) for j in range(m)],
                            ]

    return {
        "n_done": n_done,
        "n_u1_sols_tot": n_u1_sols_tot,
        "max_u1_sols": max_u1_sols,
        "n_pairs_checked": n_pairs_checked,
        "n_4row_sat": n_4row_sat,
        "sample_sat_A": sample_sat_A,
        "lrat_bytes_tot": lrat_bytes_tot,
        "max_cube_s": max_cube_s,
        "vars": vars_seen,
        "cls_min": cls_min,
        "cls_max": cls_max,
    }


def certify_case(
    so_path: Path,
    r0_raw: tuple[int, ...],
    workers: int,
    use_conj_sym: bool,
    expect_unsat: bool,
) -> dict:
    t0 = time.time()
    r0_opt = order_r0_opt(r0_raw)
    conj_used = use_conj_sym and has_col1_conj_symmetry(r0_opt)
    cubes = enum_row1_cubes_sym(r0_opt, use_conj_sym=conj_used)
    cov1 = certify_cover1(r0_opt, cubes, use_conj_sym=conj_used)

    # Split cubes into small batches (~64 cubes per batch) for smooth load balancing
    n_batches = max(workers, min(len(cubes), workers * 32))
    batch_sz = (len(cubes) + n_batches - 1) // n_batches
    tasks = [
        (str(so_path), r0_opt, cubes[i : i + batch_sz])
        for i in range(0, len(cubes), batch_sz)
    ]

    agg = {
        "r0_raw": list(r0_raw),
        "r0_opt": list(r0_opt),
        "conj_sym_used": conj_used,
        "conj_allowed_e5_col1": allowed_e5_col1(r0_opt) if conj_used else list(range(5)),
        "cover1": cov1,
        "cubes_total": len(cubes),
        "cubes_lrat_verified": 0,
        "u1_sols_total": 0,
        "max_u1_sols_per_cube": 0,
        "pairs_checked": 0,
        "n_4row_sat_verified": 0,
        "lrat_bytes_cover2": 0,
        "max_cube_s": 0.0,
        "vars_cover2": 0,
        "cls_cover2_range": [10**9, 0],
    }
    sample_A = None
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_batch, t) for t in tasks]
        for f in as_completed(futs):
            r = f.result()
            agg["cubes_lrat_verified"] += r["n_done"]
            agg["u1_sols_total"] += r["n_u1_sols_tot"]
            agg["max_u1_sols_per_cube"] = max(agg["max_u1_sols_per_cube"], r["max_u1_sols"])
            agg["pairs_checked"] += r["n_pairs_checked"]
            agg["n_4row_sat_verified"] += r["n_4row_sat"]
            agg["lrat_bytes_cover2"] += r["lrat_bytes_tot"]
            agg["max_cube_s"] = max(agg["max_cube_s"], r["max_cube_s"])
            agg["vars_cover2"] = r["vars"]
            agg["cls_cover2_range"][0] = min(agg["cls_cover2_range"][0], r["cls_min"])
            agg["cls_cover2_range"][1] = max(agg["cls_cover2_range"][1], r["cls_max"])
            if sample_A is None and r["sample_sat_A"] is not None:
                sample_A = r["sample_sat_A"]

    assert agg["cubes_lrat_verified"] == len(cubes)
    if expect_unsat:
        assert agg["n_4row_sat_verified"] == 0, f"UNEXPECTED SAT on r0={r0_opt}!"
        agg["status"] = "UNSAT_TWO_LEVEL_DIRECT_LRAT_VERIFIED"
    else:
        assert agg["n_4row_sat_verified"] > 0 and sample_A is not None, f"Control FAILED to find SAT on r0={r0_opt}!"
        verify_f16_witness(r0_opt, np.array(sample_A, dtype=np.uint8))
        agg["status"] = "SAT_CONTROL_VERIFIED"

    agg["total_lrat_bytes"] = cov1["lrat_bytes"] + agg["lrat_bytes_cover2"]
    agg["wall_s"] = round(time.time() - t0, 2)
    agg["max_cube_s"] = round(agg["max_cube_s"], 3)
    print(
        f"  r0_opt={r0_opt} (conj={conj_used}): {agg['status']} | cubes={agg['cubes_total']} | "
        f"u1_sols={agg['u1_sols_total']} (max {agg['max_u1_sols_per_cube']}) | pairs={agg['pairs_checked']} | "
        f"4row_sat={agg['n_4row_sat_verified']} | LRAT={agg['total_lrat_bytes']/1e6:.2f} MB | wall={agg['wall_s']}s",
        flush=True,
    )
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--controls-only", action="store_true")
    args = ap.parse_args()
    assert args.workers >= 1, "--workers must be >= 1"

    t_start = time.time()
    out_path = Path("results/certify_f16_m8_all6_direct_lrat.json")

    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "enum_u1.c"
        sp = Path(td) / "enum_u1.so"
        cp.write_text(UNTRUSTED_ENUM_C)
        subprocess.run(["cc", "-O3", "-march=native", "-shared", "-fPIC", str(cp), "-o", str(sp)], check=True)

        print("=== 1. Positive Controls (m=5, k=4 all 4 cases + m=7, k=4 r0=(1^7)) ===", flush=True)
        ctrl_m5 = [
            certify_case(sp, r0, workers=min(4, args.workers), use_conj_sym=True, expect_unsat=False)
            for r0 in [(1, 1, 1, 1, 1), (1, 1, 1, 2, 2), (1, 2, 2, 2, 2), (1, 2, 2, 4, 4)]
        ]
        ctrl_m7 = certify_case(sp, (1, 1, 1, 1, 1, 1, 1), workers=min(4, args.workers), use_conj_sym=True, expect_unsat=False)

        if args.controls_only:
            print(f"Controls passed in {time.time() - t_start:.2f}s!")
            return

        print("\n=== 2. Target: ALL 6/6 Canonical Cases of F_16-linear [[12, 4, 5]]_4 (m = 8, k = 4) ===", flush=True)
        m8_cases = [
            (2, 2, 2, 2, 2, 2, 2, 4),
            (1, 1, 1, 1, 1, 1, 2, 4),
            (2, 2, 2, 2, 2, 4, 4, 4),
            (1, 1, 2, 2, 2, 2, 2, 4),
            (1, 1, 1, 1, 2, 2, 2, 4),
            (1, 1, 2, 2, 2, 4, 4, 4),
        ]
        m8_results = []
        for r0 in m8_cases:
            res = certify_case(sp, r0, workers=args.workers, use_conj_sym=True, expect_unsat=True)
            m8_results.append(res)
            # Save incremental checkpoint after every case!
            partial = {
                "controls_m5_k4": ctrl_m5,
                "control_m7_k4_all1": ctrl_m7,
                "target_m8_k4_all6": m8_results,
                "cases_completed": len(m8_results),
                "total_cubes_verified": sum(x["cubes_lrat_verified"] for x in m8_results),
                "total_lrat_bytes": sum(x["total_lrat_bytes"] for x in m8_results),
                "elapsed_s": round(time.time() - t_start, 2),
            }
            out_path.write_text(json.dumps(partial, indent=2))

        assert len(m8_results) == 6
        assert all(x["status"] == "UNSAT_TWO_LEVEL_DIRECT_LRAT_VERIFIED" for x in m8_results)
        print(
            f"\nALL 6/6 m=8, k=4 CASES 100% CERTIFIED UNSAT BY TWO-LEVEL DIRECT ALGEBRAIC LRAT!\n"
            f"  Total cubes: {partial['total_cubes_verified']:,} | Total transient LRAT: {partial['total_lrat_bytes']/1e9:.2f} GB | "
            f"Wall time: {partial['elapsed_s']}s\n"
            f"  Saved to {out_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
