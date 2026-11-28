"""EXHAUSTIVE 4-Core Solver & Verification Suite for ALL F_4-linear [[10, 2, 5]]_4 Quantum MDS Codes.

Self-verification tests run BEFORE the target sweep:
  1. Exhaustive orbit-reduction check: verifies EVERY m-tuple in {1,2,3}^m with XOR == 1 reduces
     under S_m column permutation + global Frobenius (2 <-> 3) to the 4 canonical cases.
  2. Known-SAT [[9, 1, 5]]_4 exhaustive validation: runs all 4 m=5 cases with stop_first=0 and
     independently verifies witnesses via full f4_rref over all C(9, 4) = 126 subsets.
  (See tests/test_ququad_qmds.py for the use_sl_sym=0 vs 1 orbit-stabilizer verification.)

Then solves ALL 4 canonical cases of F_4-linear [[10, 2, 5]]_4 in parallel across 4 workers
(max_canon=0, stop_first=0 — EXHAUSTIVE).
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

from ququad_qmds.ame_odd_f4 import MUL4, f4_matmul, f4_rref

try:  # run as `python3 scripts/solve_f4_10_2_5.py` or imported as `scripts.solve_f4_10_2_5`
    from scripts.probe_f4_10_2_5 import build_f4_mds_lib
except ImportError:
    from probe_f4_10_2_5 import build_f4_mds_lib

SO_PATH = Path("src/ququad_qmds/_f4_mds.dylib")


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SO_PATH))
    lib.solve_f4_mds_case.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.solve_f4_mds_case.restype = ctypes.c_int
    return lib


def _unpack2x2(p: int) -> np.ndarray:
    return np.array([[p & 3, (p >> 2) & 3], [(p >> 4) & 3, (p >> 6) & 3]], dtype=np.uint8)


def _diag2(d: int) -> np.ndarray:
    return np.array([[d, 0], [0, 1]], dtype=np.uint8)


def verify_f4_mds_witness(d_tup: tuple[int, ...], wit_flat: np.ndarray) -> bool:
    m = len(d_tup)
    n = 4 + m
    G = np.zeros((8, 2 * n), dtype=np.uint8)
    for i in range(4):
        G[2 * i, i] = 1
        G[2 * i + 1, n + i] = 1
    for j in range(m):
        Dj = _diag2(d_tup[j])
        G[0:2, 4 + j] = Dj[:, 0]
        G[0:2, n + 4 + j] = Dj[:, 1]
        for r in range(3):
            Ur = _unpack2x2(int(wit_flat[r * m + j]))
            Mrj = f4_matmul(Ur, Dj)
            G[2 * (r + 1) : 2 * (r + 2), 4 + j] = Mrj[:, 0]
            G[2 * (r + 1) : 2 * (r + 2), n + 4 + j] = Mrj[:, 1]
    X = G[:, :n]
    Z = G[:, n:]
    if np.any(f4_matmul(X, Z.T) ^ f4_matmul(Z, X.T)):
        return False
    for sub in itertools.combinations(range(n), 4):
        cols = list(sub) + [n + q for q in sub]
        rr, _ = f4_rref(G[:, cols])
        if rr.shape[0] != 8:
            return False
    return True


def verify_d_case_completeness(m: int, canonical: list[tuple[int, ...]]) -> None:
    """Exhaustively check EVERY tuple in {1, 2, 3}^m with XOR == 1 reduces to `canonical`."""
    frob = {1: 1, 2: 3, 3: 2}
    canon_set = set(canonical)
    total = 0
    for tup in itertools.product((1, 2, 3), repeat=m):
        xr = 0
        for v in tup:
            xr ^= v
        if xr != 1:
            continue
        total += 1
        t1 = tuple(sorted(tup))
        t2 = tuple(sorted(frob[v] for v in tup))
        rep = min(t1, t2)
        assert rep in canon_set, f"MISSING canonical d-tuple {rep} from {tup}"
    print(f"  [PASS] Exhaustive d-tuple completeness for m={m}: all {total} valid tuples reduce to {len(canonical)} cases.", flush=True)


def _solve_one_d_case(args):
    m, dt, use_sl_sym, stop_first = args
    lib = _load_lib()
    d_arr = np.array(dt, dtype=np.uint8)
    stats = np.zeros(5, dtype=np.int64)
    wit = np.zeros(3 * m, dtype=np.uint8)
    ts = time.time()
    nsol = lib.solve_f4_mds_case(
        m,
        d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        1 if use_sl_sym else 0,
        1 if stop_first else 0,
        0,  # ALL canonical rows — EXHAUSTIVE.
        stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        wit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    el = time.time() - ts
    ok = verify_f4_mds_witness(dt, wit) if nsol > 0 else False
    if nsol > 0:
        assert ok, f"BUG: witness for {dt} failed independent verification"
    return {
        "m": m,
        "d": list(dt),
        "use_sl_sym": use_sl_sym,
        "stop_first": stop_first,
        "n_rows": int(stats[0]),
        "n_canon": int(stats[1]),
        "deg_sum": int(stats[2]),
        "n_tri": int(stats[3]),
        "n_sols": int(stats[4]),
        "verified": ok,
        "witness": wit.tolist() if ok else None,
        "elapsed_s": round(el, 3),
    }


def main() -> None:
    t0 = time.time()
    # Build the shared library from its embedded source, so this script runs from a clean clone.
    so_built = build_f4_mds_lib()
    assert so_built == SO_PATH

    d5_cases = [
        (1, 1, 1, 1, 1),
        (1, 1, 1, 2, 2),
        (1, 2, 2, 2, 2),
        (1, 2, 2, 3, 3),
    ]
    d6_cases = [
        (1, 1, 1, 1, 2, 3),
        (1, 1, 2, 2, 2, 3),
        (2, 2, 2, 2, 2, 3),
        (2, 2, 2, 3, 3, 3),
    ]

    print("=== 1. Exhaustive Algebraic Self-Verification ===", flush=True)
    verify_d_case_completeness(5, d5_cases)
    verify_d_case_completeness(6, d6_cases)

    # Full count on Known-SAT [[9, 1, 5]]_4 d=(1,2,2,2,2): use_sl_sym=1 (exhaustive) AND verify witness.
    # Also check ALL 4 m=5 cases with stop_first=0, use_sl_sym=1 (fast: ~1.5s total)
    print("\n=== 2. Known-SAT [[9, 1, 5]]_4 Exhaustive Count (use_sl_sym=1, stop_first=0) ===", flush=True)
    m5_res = []
    for dt in d5_cases:
        r = _solve_one_d_case((5, dt, True, False))
        print(
            f"  m=5 d={dt}: rows={r['n_rows']:6d} canon={r['n_canon']:4d} deg_sum={r['deg_sum']:7d} "
            f"tri={r['n_tri']:6d} sols={r['n_sols']:5d} verified={r['verified']} ({r['elapsed_s']:.2f}s)",
            flush=True,
        )
        assert r["n_sols"] > 0 and r["verified"]
        m5_res.append(r)

    print("\n=== 3. EXHAUSTIVE 4-Core Solve: ALL F_4-linear [[10, 2, 5]]_4 (m = 6, ALL 4 cases, stop_first=0) ===", flush=True)
    m6_res = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_solve_one_d_case, (6, dt, True, False)): dt for dt in d6_cases}
        for fut in as_completed(futs):
            r = fut.result()
            print(
                f"  m=6 d={tuple(r['d'])}: rows={r['n_rows']:7d} canon={r['n_canon']:5d} "
                f"deg_sum={r['deg_sum']:8d} tri={r['n_tri']:7d} sols={r['n_sols']:5d} "
                f"verified={r['verified']} ({r['elapsed_s']:.2f}s)",
                flush=True,
            )
            if r["n_sols"] > 0:
                print(f"  *** FOUND VERIFIED F_4-LINEAR [[10, 2, 5]]_4 IN d={r['d']}. ***", flush=True)
            m6_res.append(r)
    m6_res.sort(key=lambda x: x["d"])

    total_sols = sum(r["n_sols"] for r in m6_res)
    summary = {
        "status": "SAT_VERIFIED" if total_sols > 0 else "UNSAT_EXHAUSTIVE",
        "total_sols": total_sols,
        "known_sat_9_1_5": m5_res,
        "target_10_2_5": m6_res,
        "total_wall_s": round(time.time() - t0, 2),
    }
    Path("results/solve_f4_10_2_5_exhaustive.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== FINAL VERDICT F_4-linear [[10, 2, 5]]_4: {summary['status']} (total_sols={total_sols}) in {summary['total_wall_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
