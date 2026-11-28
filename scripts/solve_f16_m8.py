"""EXHAUSTIVE 4-Core C Solver for ALL F_16-linear Hermitian Self-Orthogonal [n, k, n-k+1]_16 MDS Codes
at m = 8:
  - k = 4 -> [[12, 4, 5]]_4 ([12, 4, 9]_16)   [codetables.de OPEN 4-5]
  - k = 5 -> [[13, 3, 6]]_4 ([13, 5, 9]_16)   [codetables.de OPEN 5-6]
  - k = 6 -> [[14, 2, 7]]_4 ([14, 6, 9]_16)   (already known closed at d=6)

Uses the _f16_m7_ext.dylib library (which already handles m <= 8, since Row16 has v[8]).
"""

from __future__ import annotations

import ctypes
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.solve_f16_qmds_tower import canonical_r0_cases, stab_perms
from scripts.solve_f16_m7_full_tower import _load_lib as build_and_load_m7_ext
from scripts.solve_f16_m7_full_tower import check_grs_schur_dim

SO_PATH = Path("src/ququad_qmds/_f16_m7_ext.dylib")


def _worker_m8(r0):
    lib = ctypes.CDLL(str(SO_PATH))
    lib.solve_m7_full_tower.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint8),
    ]
    perms = stab_perms(r0)
    counts = np.zeros(8, dtype=np.int64)
    wits = np.zeros(4 * 56, dtype=np.uint8)
    ts = time.time()
    lib.solve_m7_full_tower(
        8,
        np.array(r0, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(perms),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        wits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    res = {
        "r0": list(r0),
        "n_perms": int(len(perms)),
        "counts_k4_to_k7": [int(counts[k]) for k in (4, 5, 6, 7)],
        "elapsed_s": round(time.time() - ts, 3),
    }
    for idx, k in enumerate((4, 5, 6, 7)):
        if counts[k] > 0:
            A = wits[idx * 56 : idx * 56 + k * 8].reshape(k, 8)
            G = np.hstack([np.eye(k, dtype=np.uint8), A])
            res[f"wit_k{k}"] = A.tolist()
            res[f"schur_dim_k{k}"] = check_grs_schur_dim(G)
    return res


def main() -> None:
    t0 = time.time()
    build_and_load_m7_ext(compile_lib=True)  # build the shared library before the workers load it
    cases = canonical_r0_cases(8)
    # Sort largest |Stab| first so fastest cases finish immediately.
    cases.sort(key=lambda r: -len(stab_perms(r)))
    print(f"=== EXHAUSTIVE F_16-Linear m=8 Tower: [[12,4,5]]_4 & [[13,3,6]]_4 ({len(cases)} canon r0 cases) ===", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_worker_m8, r0): r0 for r0 in cases}
        for fut in as_completed(futs):
            r = fut.result()
            c = r["counts_k4_to_k7"]
            sd = {k: r.get(f"schur_dim_k{k}") for k in (4, 5, 6, 7) if f"schur_dim_k{k}" in r}
            print(
                f"  r0={tuple(r['r0'])} (|Stab|={r['n_perms']:4d}): "
                f"k4([[12,4,5]])={c[0]:5d}  k5([[13,3,6]])={c[1]:4d}  k6={c[2]:4d}  schur={sd} ({r['elapsed_s']}s)",
                flush=True,
            )
            results.append(r)
    results.sort(key=lambda x: x["r0"])
    totals = [sum(r["counts_k4_to_k7"][i] for r in results) for i in range(4)]
    print(f"\n  TOTALS m=8: [[12,4,5]]_4={totals[0]}, [[13,3,6]]_4={totals[1]}, [[14,2,7]]_4={totals[2]} in {time.time()-t0:.2f}s", flush=True)
    Path("results/solve_f16_m8_tower.json").write_text(json.dumps({"totals": totals, "cases": results, "wall_s": round(time.time() - t0, 2)}, indent=2))


if __name__ == "__main__":
    main()
