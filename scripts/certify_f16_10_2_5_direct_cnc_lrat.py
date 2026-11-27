"""100% End-to-End Direct Algebraic Cube-and-Conquer SAT + CaDiCaL 3.1.0 --lrat + lrat-check Certifier
for ALL F_16-linear Hermitian Self-Orthogonal [[10, 2, 5]]_4 (m = 6, k = 4) QMDS Codes
(GRS AND non-GRS!), with ZERO C pre-filtering and ZERO unverified enumeration!

Zero-Trust Heule-Style Cube-and-Conquer Architecture:
  For each of the 4 canonical Row-0 cases r0 (ordered smallest equal-r0 block first -> pure column perm):
    1. Completeness Proof (F_cover, lrat-check verified):
         Build pure algebraic Row-1 CNF F_row1(r0) over u0[0..m-1] in F_16* enforcing:
           - Norm(A1) == 1, <r0, A1> == 0, AllDifferent(u0)
           - Sound pure-CNF symmetry breaking: U_5 row scaling e5(A1[0]) == 0,
             e3(u0[0]) <= e3(u0[j]) on B0\\{0}, strict sorting on B0\\{0} and every other equal-r0 block B.
         Conjoin blocking clauses for every cube c in C_1..C_T and prove F_cover UNSAT via
         CaDiCaL 3.1.0 --lrat + standalone lrat-check ('c VERIFIED')!
         -> Formally certifies (ZERO trust in enumeration!) that EVERY valid Row 1 is in {C_1..C_T}.
    2. Direct Algebraic Per-Cube Refutation (F_cube(r0, u0), lrat-check verified):
         For each cube u0 in {C_1..C_T}, emit the pure algebraic CNF F_cube(r0, u0) over the two
         remaining variable rows (u1, u2) directly encoding:
           - Exact Hermitian self-orthogonality: Norm(A2)=Norm(A3)=1, <r0,A2>=<r0,A3>=<A1,A2>=<A1,A3>=<A2,A3>=0
           - Exact MDS minor non-vanishing of ALL orders 1, 2, 3, 4 via Schur-complement AllDifferent
             (with constant-substituted u0 eliminating all redundant u0/slope0 variables!)
           - Sound row symmetry breaking on (u1, u2): e5(A2[0])=e5(A3[0])=0, (u1[0],u1[1]) < (u2[0],u2[1]).
         Run CaDiCaL 3.1.0 --lrat + standalone lrat-check ('c VERIFIED') on EVERY cube!

Validated FIRST on Known-SAT m = 5, k = 4 ([[9, 1, 5]]_4, all 4 r0 cases -> F_cover UNSAT_LRAT_VERIFIED
and exact SAT_VERIFIED witnesses decoded and checked independently on all minors & Hermitian products!).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.certify_f16_direct_algebraic_lrat import (
    CADICAL_BIN,
    E3_OF,
    E5_OF,
    LRAT_CHECK_BIN,
    DirectF16CNF,
    F16Var,
    decode_f16_var,
    parse_cadical_model,
    verify_f16_witness,
)
from scripts.solve_f16_qmds_tower import CONJ16, MUL16, NORM16, canonical_r0_cases

INV16 = [0] * 16
for _x in range(1, 16):
    for _y in range(1, 16):
        if MUL16[_x, _y] == 1:
            INV16[_x] = _y


def order_r0_opt(r0: tuple[int, ...]) -> tuple[int, ...]:
    """Permute r0 so the smallest equal-value block comes first (pure S_m column perm -> maximizes
    Stab_{S_m}(r0) strict sorting on all remaining blocks without interacting with col 0 U_5 fixing!)."""
    cnt = Counter(r0)
    return tuple(sorted(r0, key=lambda v: (cnt[v], v)))


def equal_blocks(r0: tuple[int, ...]) -> list[list[int]]:
    blocks: list[list[int]] = []
    for j, val in enumerate(r0):
        if not blocks or r0[blocks[-1][0]] != val:
            blocks.append([j])
        else:
            blocks[-1].append(j)
    return blocks


def enum_row1_cubes(r0: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Enumerate candidate Row-1 u0 tuples (verified 100% exhaustive by F_cover + lrat-check!)."""
    m = len(r0)
    blocks = equal_blocks(r0)
    B0 = blocks[0]
    t_e5 = (-E5_OF[r0[0]]) % 5
    u0_cands = [v for v in range(1, 16) if E5_OF[v] == t_e5]
    out: list[tuple[int, ...]] = []

    def rec(j: int, cur: list[int], used: int, h_acc: int, n_acc: int) -> None:
        if j == m - 1:
            if h_acc == 0:
                return
            u4 = int(MUL16[h_acc, INV16[int(NORM16[r0[j]])]])
            u_last = int(CONJ16[u4])
            if u_last == 0 or (used & (1 << u_last)):
                return
            if j in B0[1:] and E3_OF[u_last] < E3_OF[cur[0]]:
                return
            if j > 1 and j in B0 and u_last <= cur[j - 1]:
                return
            for B in blocks[1:]:
                if j in B and j > B[0] and u_last <= cur[j - 1]:
                    return
            if (n_acc ^ int(NORM16[int(MUL16[r0[j], u_last])])) != 1:
                return
            out.append(tuple(cur + [u_last]))
            return
        if j == 0:
            cands = u0_cands
        else:
            lo = 1
            if j in B0 and j > 1:
                lo = cur[j - 1] + 1
            for B in blocks[1:]:
                if j in B and j > B[0]:
                    lo = cur[j - 1] + 1
            cands = [v for v in range(lo, 16) if not (used & (1 << v))]
            if j in B0[1:]:
                cands = [v for v in cands if E3_OF[v] >= E3_OF[cur[0]]]
        for v in cands:
            nr = int(NORM16[r0[j]])
            rec(
                j + 1, cur + [v], used | (1 << v),
                h_acc ^ int(MUL16[nr, CONJ16[v]]),
                n_acc ^ int(NORM16[int(MUL16[r0[j], v])]),
            )

    rec(0, [], 0, 0, 0)
    return out


def build_row1_cover_cnf(r0: tuple[int, ...], cubes: list[tuple[int, ...]]) -> DirectF16CNF:
    """Build pure algebraic Row-1 CNF F_row1(r0) conjoined with blocking clauses for all `cubes`."""
    m = len(r0)
    cnf = DirectF16CNF()
    r0_e3 = [E3_OF[v] for v in r0]
    r0_e5 = [E5_OF[v] for v in r0]

    u0 = [cnf.add_f16_var(with_bits=False) for _ in range(m)]
    # 1. Norm(A1) == 1
    b0_lits = [-u0[j].e3[(1 - r0_e3[j]) % 3] for j in range(m)]
    b1_lits = [-u0[j].e3[(0 - r0_e3[j]) % 3] for j in range(m)]
    cnf.add_xor_parity(b0_lits, 1)
    cnf.add_xor_parity(b1_lits, 0)

    # 2. <r0, A1> == 0
    t_bits: list[list[int]] = [[], [], [], []]
    for j in range(m):
        nr0 = int(NORM16[r0[j]])
        tb = [cnf.new_var() for _ in range(4)]
        for v in range(1, 16):
            val = int(MUL16[nr0, CONJ16[v]])
            ohv = u0[j].oh[v]
            for bt in range(4):
                cnf.add([-ohv, tb[bt] if ((val >> bt) & 1) else -tb[bt]])
        for bt in range(4):
            t_bits[bt].append(tb[bt])
    for bt in range(4):
        cnf.add_xor_parity(t_bits[bt], 0)

    # 3. AllDifferent(u0)
    cnf.add_all_diff(u0)

    # 4. Sound pure-CNF symmetry breaking
    cnf.add([u0[0].e5[(-r0_e5[0]) % 5]])
    blocks = equal_blocks(r0)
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

    # 5. Blocking clauses: NOT(u0 == c) for every cube c
    for c in cubes:
        cnf.add([-u0[j].oh[c[j]] for j in range(m)])
    return cnf


def build_cube_k4_cnf(
    r0: tuple[int, ...],
    u0: tuple[int, ...],
    relax_r0_triples_only: bool = False,
) -> tuple[DirectF16CNF, list[list[F16Var]]]:
    """Build ultra-compact 100% direct algebraic CNF for Rows 2 & 3 (u1, u2) given fixed (r0, u0)!
    Substitutes the known constants r0[j] and u0[j] directly so zero redundant u0/slope0 vars exist!
    """
    m = len(r0)
    cnf = DirectF16CNF()
    r0_e3 = [E3_OF[v] for v in r0]
    r0_e5 = [E5_OF[v] for v in r0]
    norm_r0 = [int(NORM16[v]) for v in r0]
    norm_r0_e3 = [E3_OF[nv] for nv in norm_r0]
    A1 = [int(MUL16[r0[j], u0[j]]) for j in range(m)]
    u0_inv = [INV16[v] for v in u0]

    # Primary variables: u[0] = Row 2 (u1), u[1] = Row 3 (u2)
    u: list[list[F16Var]] = [[cnf.add_f16_var(with_bits=True) for _ in range(m)] for _ in range(2)]

    # 1. Norm(A_r) == 1 (r = 0, 1 -> matrix rows 2, 3)
    for r in range(2):
        cnf.add_xor_parity([-u[r][j].e3[(1 - r0_e3[j]) % 3] for j in range(m)], 1)
        cnf.add_xor_parity([-u[r][j].e3[(0 - r0_e3[j]) % 3] for j in range(m)], 0)

    # 2. <r0, A_r> == 0 AND <A1, A_r> == 0 (BOTH linear in u[r] -> direct 4-bit lookup from u[r].oh!)
    for r in range(2):
        tb_r0: list[list[int]] = [[], [], [], []]
        tb_a1: list[list[int]] = [[], [], [], []]
        for j in range(m):
            nr0 = norm_r0[j]
            # A1[j] * (r0[j] * v)^4 = A1[j] * r0[j]^4 * v^4 = norm_r0[j] * u0[j] * v^4
            c_a1 = int(MUL16[nr0, u0[j]])
            v0 = [cnf.new_var() for _ in range(4)]
            v1 = [cnf.new_var() for _ in range(4)]
            for v in range(1, 16):
                vc = int(CONJ16[v])
                val0 = int(MUL16[nr0, vc])
                val1 = int(MUL16[c_a1, vc])
                ohv = u[r][j].oh[v]
                for bt in range(4):
                    cnf.add([-ohv, v0[bt] if ((val0 >> bt) & 1) else -v0[bt]])
                    cnf.add([-ohv, v1[bt] if ((val1 >> bt) & 1) else -v1[bt]])
            for bt in range(4):
                tb_r0[bt].append(v0[bt])
                tb_a1[bt].append(v1[bt])
        for bt in range(4):
            cnf.add_xor_parity(tb_r0[bt], 0)
            cnf.add_xor_parity(tb_a1[bt], 0)

    # 3. <A2, A3> == 0
    tb_23: list[list[int]] = [[], [], [], []]
    for j in range(m):
        tj = cnf.herm_prod_var(u[0][j], u[1][j], norm_r0_e3[j])
        assert tj.bits is not None
        for bt in range(4):
            tb_23[bt].append(tj.bits[bt])
    for bt in range(4):
        cnf.add_xor_parity(tb_23[bt], 0)

    # 4. Order-2 MDS minors:
    #   - (r0, r2) & (r0, r3): AllDifferent(u[0]), AllDifferent(u[1])
    cnf.add_all_diff(u[0])
    cnf.add_all_diff(u[1])
    #   - (r1, r2) & (r1, r3): u[r][j] / u0[j] all distinct! (ZERO extra vars — direct binary clauses!)
    for r in range(2):
        for j1 in range(m):
            for j2 in range(j1 + 1, m):
                # u[r][j1] / u0[j1] == u[r][j2] / u0[j2]  <=>  u[r][j2] == u[r][j1] * (u0[j2] / u0[j1])
                ratio = int(MUL16[u0[j2], u0_inv[j1]])
                for v1 in range(1, 16):
                    v2 = int(MUL16[v1, ratio])
                    cnf.add([-u[r][j1].oh[v1], -u[r][j2].oh[v2]])
    #   - (r2, r3): q12[j] = u[1][j] / u[0][j], AllDifferent(q12)
    q12 = [cnf.div_var(u[1][j], u[0][j], with_bits=False) for j in range(m)]
    cnf.add_all_diff(q12)

    # 5. Order-3 MDS minors containing r0:
    #   du[r][j1][idx] = u[r][j] XOR u[r][j1] for j > j1
    du: list[list[list[F16Var]]] = []
    for r in range(2):
        du_r = []
        for j1 in range(m - 2):
            du_r.append([cnf.xor_pair_nonzero(u[r][j], u[r][j1]) for j in range(j1 + 1, m)])
        du.append(du_r)

    #   - (r0, r1, r2) & (r0, r1, r3): slope s[j1][j] = du[r][j1][j] / (u0[j] ^ u0[j1]) all distinct!
    #     ZERO extra vars — direct binary clauses on du[r][j1].oh!!
    for r in range(2):
        for j1 in range(m - 2):
            L = m - 1 - j1
            du0_list = [u0[j] ^ u0[j1] for j in range(j1 + 1, m)]
            for i1 in range(L):
                for i2 in range(i1 + 1, L):
                    ratio = int(MUL16[du0_list[i2], INV16[du0_list[i1]]])
                    for v1 in range(1, 16):
                        v2 = int(MUL16[v1, ratio])
                        cnf.add([-du[r][j1][i1].oh[v1], -du[r][j1][i2].oh[v2]])

    #   - (r0, r2, r3): slope s023[j1][idx] = du[1][j1][idx] / du[0][j1][idx], AllDifferent!
    for j1 in range(m - 2):
        row_s = [cnf.div_var(du[1][j1][idx], du[0][j1][idx], with_bits=False) for idx in range(m - 1 - j1)]
        cnf.add_all_diff(row_s)

    if not relax_r0_triples_only:
        # 6. Order-3 MDS minors NOT containing r0: (r1, r2, r3)!
        #    Rows [1; w0; w1] where w_r[j] = u[r][j] / u0[j] (constant scaling of u[r][j] -> 4 bits via lookup!)
        w_bits: list[list[list[int]]] = [[], []]
        for r in range(2):
            for j in range(m):
                wb = [cnf.new_var() for _ in range(4)]
                inv_u0j = u0_inv[j]
                for v in range(1, 16):
                    wv = int(MUL16[v, inv_u0j])
                    ohv = u[r][j].oh[v]
                    for bt in range(4):
                        cnf.add([-ohv, wb[bt] if ((wv >> bt) & 1) else -wb[bt]])
                w_bits[r].append(wb)
        for j1 in range(m - 2):
            row_s123 = []
            for j in range(j1 + 1, m):
                dw0 = cnf.add_f16_var(with_bits=True)
                dw1 = cnf.add_f16_var(with_bits=True)
                assert dw0.bits is not None and dw1.bits is not None
                for bt in range(4):
                    cnf.add_xor2(w_bits[0][j][bt], w_bits[0][j1][bt], dw0.bits[bt])
                    cnf.add_xor2(w_bits[1][j][bt], w_bits[1][j1][bt], dw1.bits[bt])
                row_s123.append(cnf.div_var(dw1, dw0, with_bits=False))
            cnf.add_all_diff(row_s123)

        # 7. Order-4 MDS minors (r0, r1, r2, r3):
        #    Schur complement of s01[j1][idx] = du[0][j1][idx] / du0[j1][idx] and s02[j1][idx] = du[1][j1][idx] / du0[j1][idx]!
        for j1 in range(m - 3):
            L = m - 1 - j1
            du0_inv = [INV16[u0[j] ^ u0[j1]] for j in range(j1 + 1, m)]
            # Build 4-bit vectors for s01[idx] and s02[idx] directly via lookup on du[r][j1][idx].oh!
            s_bits: list[list[list[int]]] = [[], []]
            for r in range(2):
                for idx in range(L):
                    sb = [cnf.new_var() for _ in range(4)]
                    fac = du0_inv[idx]
                    for v in range(1, 16):
                        sv = int(MUL16[v, fac])
                        ohv = du[r][j1][idx].oh[v]
                        for bt in range(4):
                            cnf.add([-ohv, sb[bt] if ((sv >> bt) & 1) else -sb[bt]])
                    s_bits[r].append(sb)
            for i2 in range(L - 2):
                row_t = []
                for idx in range(i2 + 1, L):
                    ds0 = cnf.add_f16_var(with_bits=True)
                    ds1 = cnf.add_f16_var(with_bits=True)
                    assert ds0.bits is not None and ds1.bits is not None
                    for bt in range(4):
                        cnf.add_xor2(s_bits[0][idx][bt], s_bits[0][i2][bt], ds0.bits[bt])
                        cnf.add_xor2(s_bits[1][idx][bt], s_bits[1][i2][bt], ds1.bits[bt])
                    row_t.append(cnf.div_var(ds1, ds0, with_bits=False))
                cnf.add_all_diff(row_t)

    # 8. Sound pure-CNF symmetry breaking on Rows 2 & 3 (u[0], u[1]):
    #    - U_5 row scaling: e5(A_r[0]) == 0 <=> e5(u[r][0]) == (-r0_e5[0]) % 5
    #    - Row swap symmetry (Row 2 <-> Row 3): (u[0][0], u[0][1]) < (u[1][0], u[1][1])
    t_e5_0 = (-r0_e5[0]) % 5
    cnf.add([u[0][0].e5[t_e5_0]])
    cnf.add([u[1][0].e5[t_e5_0]])
    cnf.add_lex_lt_pair(u[0][0], u[0][1], u[1][0], u[1][1])

    return cnf, u


def certify_cover(r0: tuple[int, ...], cubes: list[tuple[int, ...]]) -> dict:
    """Certify with CaDiCaL --lrat + lrat-check that `cubes` covers 100% of F_row1(r0)!"""
    t0 = time.time()
    cnf = build_row1_cover_cnf(r0, cubes)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "cover.cnf"
        lp = Path(td) / "cover.lrat"
        cnf.write_dimacs(cp)
        r1 = subprocess.run([CADICAL_BIN, "--lrat", "--no-binary", str(cp), str(lp)], capture_output=True, text=True)
        assert r1.returncode == 20, f"F_cover NOT UNSAT (rc={r1.returncode}) for r0={r0} — missing cube!"
        r2 = subprocess.run([LRAT_CHECK_BIN, str(cp), str(lp)], capture_output=True, text=True)
        assert r2.returncode == 0 and "c VERIFIED" in r2.stdout, f"lrat-check cover failed: {r2.stdout}"
        return {
            "status": "COVER_LRAT_VERIFIED",
            "n_cubes": len(cubes),
            "n_vars": cnf.n_vars,
            "n_clauses": len(cnf.clauses),
            "lrat_bytes": lp.stat().st_size,
            "elapsed_s": round(time.time() - t0, 3),
        }


def _certify_cube_worker(args):
    r0, u0, relax, expect_unsat = args
    m = len(r0)
    t0 = time.time()
    cnf, u = build_cube_k4_cnf(r0, u0, relax_r0_triples_only=relax)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "cube.cnf"
        lp = Path(td) / "cube.lrat"
        cnf.write_dimacs(cp)
        ts = time.time()
        r1 = subprocess.run([CADICAL_BIN, "--lrat", "--no-binary", str(cp), str(lp)], capture_output=True, text=True)
        solve_s = time.time() - ts
        if r1.returncode == 20:
            tl = time.time()
            r2 = subprocess.run([LRAT_CHECK_BIN, str(cp), str(lp)], capture_output=True, text=True)
            lrat_s = time.time() - tl
            assert r2.returncode == 0 and "c VERIFIED" in r2.stdout, f"lrat-check cube failed: {r2.stdout}"
            return ("UNSAT_LRAT", cnf.n_vars, len(cnf.clauses), solve_s, lrat_s, lp.stat().st_size, None)
        elif r1.returncode == 10:
            if expect_unsat:
                raise RuntimeError(f"UNEXPECTED SAT at r0={r0}, u0={u0}!")
            model = parse_cadical_model(r1.stdout, cnf.n_vars)
            A = np.zeros((4, m), dtype=np.uint8)
            A[0] = np.array(r0, dtype=np.uint8)
            A[1] = np.array([MUL16[r0[j], u0[j]] for j in range(m)], dtype=np.uint8)
            try:
                for r in range(2):
                    for j in range(m):
                        A[r + 2, j] = MUL16[r0[j], decode_f16_var(model, u[r][j])]
            except AssertionError:
                r_full = subprocess.run([CADICAL_BIN, str(cp)], capture_output=True, text=True)
                assert r_full.returncode == 10
                model = parse_cadical_model(r_full.stdout, cnf.n_vars)
                for r in range(2):
                    for j in range(m):
                        A[r + 2, j] = MUL16[r0[j], decode_f16_var(model, u[r][j])]
            verify_f16_witness(r0, A)
            return ("SAT_VERIFIED", cnf.n_vars, len(cnf.clauses), solve_s, 0.0, 0, A.tolist())
        raise RuntimeError(f"CaDiCaL error {r1.returncode}: {r1.stderr[:300]}")


def run_case(r0_orig: tuple[int, ...], workers: int, relax: bool, expect_unsat: bool, max_cubes: int | None = None) -> dict:
    t0 = time.time()
    r0 = order_r0_opt(r0_orig)
    cubes = enum_row1_cubes(r0)
    cov = certify_cover(r0, cubes)
    run_cubes = cubes[:max_cubes] if max_cubes is not None else cubes
    n_unsat = 0
    n_sat = 0
    tot_solve = 0.0
    tot_lrat = 0.0
    tot_bytes = 0
    max_cube_s = 0.0
    n_vars_sample = 0
    n_cls_sample = 0
    first_wit = None
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_certify_cube_worker, (r0, u0, relax, expect_unsat)) for u0 in run_cubes]
        done_cnt = 0
        for fut in as_completed(futs):
            st, nv, nc, ss, ls, lb, wit = fut.result()
            done_cnt += 1
            n_vars_sample = nv; n_cls_sample = nc
            tot_solve += ss; tot_lrat += ls; tot_bytes += lb
            if ss + ls > max_cube_s:
                max_cube_s = ss + ls
            if st == "UNSAT_LRAT":
                n_unsat += 1
            else:
                n_sat += 1
                if first_wit is None:
                    first_wit = wit
            if done_cnt % 200 == 0 and done_cnt < len(run_cubes):
                print(f"    ... r0={r0}: {done_cnt}/{len(run_cubes)} cubes LRAT-verified ({time.time()-t0:.1f}s)", flush=True)
    wall_s = round(time.time() - t0, 2)
    return {
        "r0_orig": list(r0_orig),
        "r0_opt": list(r0),
        "cover": cov,
        "cubes_tested": len(run_cubes),
        "cubes_total": len(cubes),
        "n_unsat_lrat": n_unsat,
        "n_sat_verified": n_sat,
        "cube_n_vars": n_vars_sample,
        "cube_n_clauses": n_cls_sample,
        "sum_solve_s": round(tot_solve, 2),
        "sum_lrat_s": round(tot_lrat, 2),
        "max_cube_s": round(max_cube_s, 3),
        "total_lrat_bytes": tot_bytes + cov["lrat_bytes"],
        "wall_s": wall_s,
        "sample_witness": first_wit,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "m6_all", "m8_sample"], default="sanity")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    out: dict = {}

    if args.mode in ("sanity", "m6_all"):
        print("=== 1. Known-SAT Control: m = 5, k = 4 ([[9, 1, 5]]_4, all 4 canonical r0 cases) ===", flush=True)
        res5 = []
        for r0 in canonical_r0_cases(5):
            r = run_case(r0, args.workers, relax=False, expect_unsat=False)
            print(
                f"  m=5 r0={tuple(r['r0_opt'])}: cover={r['cover']['status']} ({r['cubes_total']} cubes) | "
                f"SAT={r['n_sat_verified']} UNSAT_LRAT={r['n_unsat_lrat']} vars={r['cube_n_vars']} wall={r['wall_s']}s",
                flush=True,
            )
            assert r["n_sat_verified"] > 0, f"Known-SAT [[9,1,5]]_4 missed witness on {r0}!"
            res5.append(r)
        out["known_sat_9_1_5_m5_k4"] = res5

    if args.mode == "sanity":
        print("\n=== 2. Pilot: m = 6, k = 4 ([[10, 2, 5]]_4) on r0=(4,2,2,2,2,2) (ALL 95 cubes!) ===", flush=True)
        r6_pilot = run_case((2, 2, 2, 2, 2, 4), args.workers, relax=False, expect_unsat=True)
        print(
            f"  m=6 r0={tuple(r6_pilot['r0_opt'])}: cover={r6_pilot['cover']['status']} ({r6_pilot['cubes_total']} cubes) | "
            f"UNSAT_LRAT={r6_pilot['n_unsat_lrat']}/{r6_pilot['cubes_total']} vars={r6_pilot['cube_n_vars']} "
            f"cls={r6_pilot['cube_n_clauses']} max_cube={r6_pilot['max_cube_s']}s wall={r6_pilot['wall_s']}s "
            f"lrat_MB={r6_pilot['total_lrat_bytes']/1e6:.1f}",
            flush=True,
        )
        out["pilot_m6_222224"] = r6_pilot

    if args.mode == "m6_all":
        print("\n=== 2. FULL DIRECT ALGEBRAIC CUBE-AND-CONQUER LRAT PROOF: [[10, 2, 5]]_4 (ALL 4 r0 cases, 1,972 cubes!) ===", flush=True)
        res6 = []
        for r0 in canonical_r0_cases(6):
            r = run_case(r0, args.workers, relax=False, expect_unsat=True)
            assert r["n_unsat_lrat"] == r["cubes_total"] and r["n_sat_verified"] == 0
            print(
                f"  m=6 r0={tuple(r['r0_opt'])}: cover={r['cover']['status']} ({r['cubes_total']} cubes) | "
                f"UNSAT_LRAT={r['n_unsat_lrat']}/{r['cubes_total']} vars={r['cube_n_vars']} cls={r['cube_n_clauses']} "
                f"max_cube={r['max_cube_s']}s wall={r['wall_s']}s lrat_MB={r['total_lrat_bytes']/1e6:.1f}",
                flush=True,
            )
            res6.append(r)
        out["target_10_2_5_m6_k4_direct_cnc_lrat"] = res6
        tot_cubes = sum(r["cubes_total"] for r in res6)
        tot_mb = sum(r["total_lrat_bytes"] for r in res6) / 1e6
        print(f"\n  *** 100% DIRECT ALGEBRAIC LRAT VERIFIED FOR ALL F_16-LINEAR [[10,2,5]]_4: {tot_cubes}/{tot_cubes} cubes + 4/4 covers ({tot_mb:.1f} MB LRAT) in {time.time()-t0:.1f}s! ***", flush=True)

    if args.mode == "m8_sample":
        print("\n=== Pilot: m = 8, k = 4 (relax=True) on r0=(4,2,2,2,2,2,2,2) (ALL 160 cubes!) ===", flush=True)
        r8 = run_case((2, 2, 2, 2, 2, 2, 2, 4), args.workers, relax=True, expect_unsat=True)
        print(
            f"  m=8 r0={tuple(r8['r0_opt'])}: cover={r8['cover']['status']} ({r8['cubes_total']} cubes) | "
            f"UNSAT_LRAT={r8['n_unsat_lrat']}/{r8['cubes_total']} vars={r8['cube_n_vars']} "
            f"max_cube={r8['max_cube_s']}s wall={r8['wall_s']}s lrat_MB={r8['total_lrat_bytes']/1e6:.1f}",
            flush=True,
        )
        out["pilot_m8_relax_22222224"] = r8

    p = Path(f"results/certify_f16_10_2_5_direct_cnc_{args.mode}.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
