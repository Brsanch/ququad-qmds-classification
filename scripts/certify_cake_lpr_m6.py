#!/usr/bin/env python3
"""Formally verified CakeML (cake_lpr) + standalone lrat-check certification of:
  1. All 4 completeness proofs F_cover(r0) and all 1,972 cube proofs F_cube(r0, C_i)
     for F_16-linear [[10, 2, 5]]_4 (m = 6, k = 4).
  2. Companion compact proofs: G_11 1-row non-extendability (m = 7, k = 4 -> 5) and
     all 6 Level-1 completeness proofs F_cover,1(r0) for F_16-linear [[12, 4, 5]]_4 (m = 8, k = 4).

Fails closed (non-zero exit) if cadical, lrat-check, or cake_lpr is missing, or if any
single proof fails UNSAT / lrat-check / cake_lpr verification.

Outputs per-proof CNF SHA256, LRAT SHA256, byte sizes, checker verdicts, and timings to
results/cake_lpr_m6.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.certify_f16_10_2_5_direct_cnc_lrat import (
    build_cube_k4_cnf,
    build_row1_cover_cnf,
    enum_row1_cubes,
    order_r0_opt,
)
from scripts.certify_f16_direct_algebraic_lrat import CADICAL_BIN, LRAT_CHECK_BIN
from scripts.certify_f16_m8_all6_direct_lrat import (
    build_cover1_cnf_sym,
    enum_row1_cubes_sym,
    has_col1_conj_symmetry,
)
from scripts.polish_z5_and_certify_m7_m8_spot import build_direct_extend_row_cnf
from scripts.solve_f16_qmds_tower import canonical_r0_cases

CAKE_LPR_BIN = shutil.which("cake_lpr") or str(Path.home() / ".local/bin/cake_lpr")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_binaries() -> None:
    for name, path in (("cadical", CADICAL_BIN), ("lrat-check", LRAT_CHECK_BIN), ("cake_lpr", CAKE_LPR_BIN)):
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Required binary {name} not found at {path}")


def _solve_and_check(cnf_path: Path, lrat_path: Path, cadical_extra: list[str] | None = None) -> dict:
    cnf_sha = _sha256_file(cnf_path)
    cmd = [str(CADICAL_BIN)]
    if cadical_extra:
        cmd.extend(cadical_extra)
    cmd.extend(["--lrat", "--no-binary", str(cnf_path), str(lrat_path)])

    t0 = time.perf_counter()
    r_sat = subprocess.run(cmd, capture_output=True, text=True)
    solve_s = time.perf_counter() - t0
    if r_sat.returncode != 20:
        raise RuntimeError(f"CaDiCaL expected UNSAT (rc=20), got rc={r_sat.returncode}: {r_sat.stderr[:300]}")

    lrat_bytes = lrat_path.stat().st_size
    lrat_sha = _sha256_file(lrat_path)

    t1 = time.perf_counter()
    r_lrat = subprocess.run([str(LRAT_CHECK_BIN), str(cnf_path), str(lrat_path)], capture_output=True, text=True)
    lrat_s = time.perf_counter() - t1
    if r_lrat.returncode != 0 or "c VERIFIED" not in r_lrat.stdout:
        raise RuntimeError(f"lrat-check FAILED (rc={r_lrat.returncode}): {r_lrat.stdout[:300]} {r_lrat.stderr[:300]}")

    t2 = time.perf_counter()
    r_cake = subprocess.run([str(CAKE_LPR_BIN), str(cnf_path), str(lrat_path)], capture_output=True, text=True)
    cake_s = time.perf_counter() - t2
    cake_out = r_cake.stdout.strip()
    if r_cake.returncode != 0 or "s VERIFIED UNSAT" not in cake_out:
        raise RuntimeError(f"cake_lpr FAILED (rc={r_cake.returncode}): {cake_out[:300]} {r_cake.stderr[:300]}")

    return {
        "cnf_sha256": cnf_sha,
        "lrat_sha256": lrat_sha,
        "lrat_bytes": lrat_bytes,
        "lrat_check": "VERIFIED",
        "cake_lpr": "s VERIFIED UNSAT",
        "solve_s": round(solve_s, 4),
        "lrat_s": round(lrat_s, 4),
        "cake_s": round(cake_s, 4),
    }


def _m6_cube_worker(args: tuple[tuple[int, ...], int, tuple[int, ...]]) -> dict:
    r0_opt, cube_idx, u0 = args
    cnf, _ = build_cube_k4_cnf(r0_opt, u0, relax_r0_triples_only=False)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "cube.cnf"
        lp = Path(td) / "cube.lrat"
        cnf.write_dimacs(cp)
        rec = _solve_and_check(cp, lp)
    rec["cube_idx"] = cube_idx
    rec["u0"] = list(u0)
    rec["n_vars"] = cnf.n_vars
    rec["n_clauses"] = len(cnf.clauses)
    return rec


def run_m6_case(r0_orig: tuple[int, ...], workers: int) -> dict:
    t0 = time.perf_counter()
    r0_opt = order_r0_opt(r0_orig)
    cubes = enum_row1_cubes(r0_opt)

    # 1. Completeness proof F_cover(r0_opt)
    cov_cnf = build_row1_cover_cnf(r0_opt, cubes)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "cover.cnf"
        lp = Path(td) / "cover.lrat"
        cov_cnf.write_dimacs(cp)
        cov_rec = _solve_and_check(cp, lp)
    cov_rec["n_cubes"] = len(cubes)
    cov_rec["n_vars"] = cov_cnf.n_vars
    cov_rec["n_clauses"] = len(cov_cnf.clauses)

    # 2. All per-cube proofs F_cube(r0_opt, u0)
    cube_recs: list[dict] = [{}] * len(cubes)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_m6_cube_worker, (r0_opt, idx, u0)) for idx, u0 in enumerate(cubes)]
        for fut in as_completed(futs):
            rec = fut.result()
            cube_recs[rec["cube_idx"]] = rec
            done += 1
            if done % 150 == 0 or done == len(cubes):
                print(
                    f"  [m=6 r0={r0_opt}] {done}/{len(cubes)} cubes verified by lrat-check + cake_lpr "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "r0_orig": list(r0_orig),
        "r0_opt": list(r0_opt),
        "cover": cov_rec,
        "cubes_total": len(cubes),
        "cubes_lrat_verified": sum(1 for r in cube_recs if r["lrat_check"] == "VERIFIED"),
        "cubes_cake_lpr_verified": sum(1 for r in cube_recs if r["cake_lpr"] == "s VERIFIED UNSAT"),
        "total_lrat_bytes": cov_rec["lrat_bytes"] + sum(r["lrat_bytes"] for r in cube_recs),
        "sum_solve_s": round(cov_rec["solve_s"] + sum(r["solve_s"] for r in cube_recs), 2),
        "sum_lrat_s": round(cov_rec["lrat_s"] + sum(r["lrat_s"] for r in cube_recs), 2),
        "sum_cake_s": round(cov_rec["cake_s"] + sum(r["cake_s"] for r in cube_recs), 2),
        "max_cube_cake_s": round(max(r["cake_s"] for r in cube_recs), 4),
        "wall_s": wall_s,
        "cubes": cube_recs,
    }


def run_companion_proofs() -> dict:
    """Run both lrat-check and cake_lpr on G_11 1-row non-extendability and all 6 m=8 Level-1 covers."""
    t0 = time.perf_counter()
    # 1. G_11 1-row non-extendability
    A11 = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1],
            [1, 2, 8, 15, 3, 14, 9],
            [1, 8, 15, 2, 14, 9, 3],
            [1, 15, 2, 8, 9, 3, 14],
        ],
        dtype=np.uint8,
    )
    g11_cnf, _ = build_direct_extend_row_cnf(A11)
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "g11_ext.cnf"
        lp = Path(td) / "g11_ext.lrat"
        g11_cnf.write_dimacs(cp)
        g11_rec = _solve_and_check(cp, lp)
    g11_rec["n_vars"] = g11_cnf.n_vars
    g11_rec["n_clauses"] = len(g11_cnf.clauses)
    print(f"  [G_11 1-row] lrat-check + cake_lpr VERIFIED ({g11_rec['cake_s']}s)", flush=True)

    # 2. All 6 m=8 Level-1 completeness proofs F_cover,1(r0_opt)
    m8_covers = []
    for r0_raw in canonical_r0_cases(8):
        r0_opt = order_r0_opt(r0_raw)
        conj_used = has_col1_conj_symmetry(r0_opt)
        cubes = enum_row1_cubes_sym(r0_opt, use_conj_sym=conj_used)
        cnf = build_cover1_cnf_sym(r0_opt, cubes, use_conj_sym=conj_used)
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "cover1.cnf"
            lp = Path(td) / "cover1.lrat"
            cnf.write_dimacs(cp)
            rec = _solve_and_check(cp, lp)
        rec["r0_raw"] = list(r0_raw)
        rec["r0_opt"] = list(r0_opt)
        rec["conj_sym_used"] = conj_used
        rec["n_cubes"] = len(cubes)
        rec["n_vars"] = cnf.n_vars
        rec["n_clauses"] = len(cnf.clauses)
        m8_covers.append(rec)
        print(f"  [m=8 cover1 r0={r0_opt}] n_cubes={len(cubes)} cake_lpr VERIFIED ({rec['cake_s']}s)", flush=True)

    return {
        "g11_1row_non_extendability": g11_rec,
        "m8_level1_covers": m8_covers,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default="results/cake_lpr_m6.json")
    args = ap.parse_args()

    _verify_binaries()
    t_all = time.perf_counter()
    print(f"=== Companion cake_lpr checks (G_11 1-row + 6/6 m=8 Level-1 covers) ===", flush=True)
    comp = run_companion_proofs()

    print(f"\n=== Full m=6 cake_lpr check (4/4 covers + 1,972/1,972 cubes, workers={args.workers}) ===", flush=True)
    m6_cases = []
    for r0_orig in canonical_r0_cases(6):
        m6_cases.append(run_m6_case(r0_orig, workers=args.workers))

    tot_wall = round(time.perf_counter() - t_all, 2)
    tot_covers = len(m6_cases)
    tot_cubes = sum(c["cubes_total"] for c in m6_cases)
    tot_cubes_ok = sum(c["cubes_cake_lpr_verified"] for c in m6_cases)
    assert tot_covers == 4 and tot_cubes == 1972 and tot_cubes_ok == 1972

    out = {
        "schema_version": 1,
        "checkers": {
            "solver": "CaDiCaL 3.1.0",
            "lrat_check": "lrat-check",
            "cake_lpr": "cake_lpr (CakeML formally verified)",
        },
        "workers": args.workers,
        "m6_summary": {
            "covers_total": tot_covers,
            "covers_cake_lpr_verified": sum(1 for c in m6_cases if c["cover"]["cake_lpr"] == "s VERIFIED UNSAT"),
            "cubes_total": tot_cubes,
            "cubes_lrat_verified": sum(c["cubes_lrat_verified"] for c in m6_cases),
            "cubes_cake_lpr_verified": tot_cubes_ok,
            "total_lrat_bytes": sum(c["total_lrat_bytes"] for c in m6_cases),
            "sum_solve_s": round(sum(c["sum_solve_s"] for c in m6_cases), 2),
            "sum_lrat_s": round(sum(c["sum_lrat_s"] for c in m6_cases), 2),
            "sum_cake_s": round(sum(c["sum_cake_s"] for c in m6_cases), 2),
            "m6_wall_s": round(sum(c["wall_s"] for c in m6_cases), 2),
            "total_wall_s": tot_wall,
            "status": "ALL_VERIFIED_LRAT_AND_CAKE_LPR",
        },
        "m6_cases": m6_cases,
        "companion_cake_lpr_proofs": comp,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"\nDONE: 4/4 m=6 covers + 1,972/1,972 m=6 cubes + G_11 + 6/6 m=8 Level-1 covers "
        f"VERIFIED by lrat-check and cake_lpr in {tot_wall}s -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
