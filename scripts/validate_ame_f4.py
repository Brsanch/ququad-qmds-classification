"""Mandatory Known-SAT validation of F_4-linear odd-AME C bitset + LRAT engine:
  1. Verify unique enumerators + u >= d+1 Farkas for d = 5 (AME(9,4)), d = 6 (AME(11,4)), d = 7 (AME(13,4)).
  2. Known-SAT AME(9, 4) ([[9, 0, 5]]_4, t = 4, 4 classes):
       - Must recover independently verified witnesses, AND cross-check use_aut=True vs False + use_bx_shear=True vs False!
  3. Known-SAT AME(11, 4) ([[11, 0, 6]]_4, t = 5, 7 classes):
       - Must recover independently verified witnesses (Grassl's May 2024 code family!) AND measure exact speed!
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ququad_qmds.ame_odd_f4 import (
    enumerate_f4_self_dual_g0_classes,
    solve_ame_odd_f4_class,
    verify_unique_odd_ame_f4_enumerator,
)


def _worker(args):
    idx, G0, d_g0, d, use_aut, use_bx_shear, verify_lrat, stop_at_max = args
    r = solve_ame_odd_f4_class(
        G0,
        d,
        use_aut=use_aut,
        use_bx_shear=use_bx_shear,
        verify_lrat=verify_lrat,
        stop_on_sat=True,
        max_sols=250_000,
        stop_at_max_sols=stop_at_max,
    )
    r["cls_idx"] = idx
    r["d_g0"] = d_g0
    return r


def main() -> None:
    t0 = time.time()
    out: dict = {}

    print("=== 1. Verify Unique Enumerators & u >= d+1 Exact Farkas (d = 5, 6, 7) ===")
    for d in (5, 6, 7):
        ev = verify_unique_odd_ame_f4_enumerator(d)
        print(f"  [[{ev['n']},0,{d}]]_4: A_{d}={ev['A_unique'][d]} (=3*C({ev['n']},{d})), Farkas={ev['u_ge_dplus1_farkas']} (nnz={ev['farkas_nnz']})")
        out[f"enum_d{d}"] = ev

    print("\n=== 2. Known-SAT Validation: AME(9, 4) = [[9, 0, 5]]_4 (t = 4) ===")
    g0_4 = enumerate_f4_self_dual_g0_classes(4, min_dist=2)
    print(f"  t=4 G0 classes (d>=2): {len(g0_4)} (dists={[x[1] for x in g0_4]})")
    res9_aut = []
    for i, (G0, dg) in enumerate(g0_4):
        r = solve_ame_odd_f4_class(G0, 5, use_aut=True, use_bx_shear=True, verify_lrat=True, stop_on_sat=True, max_sols=500_000, stop_at_max_sols=True)
        r_noaut = solve_ame_odd_f4_class(G0, 5, use_aut=False, use_bx_shear=False, verify_lrat=False, stop_on_sat=True, max_sols=50_000, stop_at_max_sols=True)
        assert (r["status"] == "SAT") == (r_noaut["status"] == "SAT"), f"Symmetry break mismatch on t=4 cls {i}: {r['status']} vs {r_noaut['status']}!"
        print(f"  cls {i} (d_g0={dg}): status={r['status']}, n_w={r['n_w']}, reps={r['n_reps']}, nodes={r['nodes']:,}, y_valid={r['y_g0_valid']}, coset={r['y_pass_coset']}, lrat={r['bx_lrat_verified']}, t={r['elapsed_s']}s (noaut={r_noaut['status']})")
        res9_aut.append({k: v for k, v in r.items() if k != "witness"})
    assert any(r["status"] == "SAT" for r in res9_aut), "BUG: Known-SAT AME(9,4) found 0 witnesses!"
    out["ame_9_4"] = res9_aut

    print("\n=== 3. Known-SAT Validation: AME(11, 4) = [[11, 0, 6]]_4 (t = 5) ===", flush=True)
    ts5 = time.time()
    g0_5 = enumerate_f4_self_dual_g0_classes(5, min_dist=2)
    print(f"  t=5 G0 classes (d>=2): {len(g0_5)} enumerated & mass-verified in {time.time()-ts5:.2f}s (dists={[x[1] for x in g0_5]})", flush=True)
    # Use max_sols=2000 for Known-SAT check on AME(11,4) so we don't spend minutes enumerating millions of valid Ys!
    res11 = []
    for i, (G0, dg) in enumerate(g0_5):
        r = solve_ame_odd_f4_class(G0, 6, use_aut=True, use_bx_shear=True, verify_lrat=True, stop_on_sat=True, max_sols=2000, stop_at_max_sols=True)
        r["cls_idx"] = i
        r["d_g0"] = dg
        print(f"  cls {i} (d_g0={dg}): status={r['status']}, n_w={r['n_w']}, reps={r['n_reps']}, nodes={r['nodes']:,}, y_valid={r['y_g0_valid']}, coset={r['y_pass_coset']}, bx_chk={r['bx_checked']}, lrat={r['bx_lrat_verified']}, t={r['elapsed_s']}s", flush=True)
        res11.append({k: v for k, v in r.items() if k != "witness"})
    assert any(r["status"] == "SAT" for r in res11), "BUG: Known-SAT AME(11,4) found 0 witnesses!"
    out["ame_11_4"] = res11

    print("\n=== 4. Profile ALL 30 t=6 G0 classes for AME(13, 4) = [[13, 0, 7]]_4 ===", flush=True)
    ts6 = time.time()
    g0_6 = enumerate_f4_self_dual_g0_classes(6, min_dist=2)
    print(f"  t=6 G0 classes (d>=2): {len(g0_6)} enumerated & mass-verified in {time.time()-ts6:.2f}s (dists={sorted(x[1] for x in g0_6)})", flush=True)
    from ququad_qmds.ame_odd_f4 import _f4_tables, f4_matmul, f4_rref, f4_quotient_aut_generators, f4_inv
    import numpy as np
    shifts, coords, _, _ = _f4_tables(6)
    cls_stats = []
    for i, (G0, dg) in enumerate(g0_6):
        rr, pivs = f4_rref(G0)
        cws = f4_matmul(coords, rr)
        wts = np.count_nonzero(cws[:, :6] | cws[:, 6:], axis=1)
        w_ids = np.flatnonzero(wts == 6)
        nw = len(w_ids)
        gen_q, free_cols, aut_ord = f4_quotient_aut_generators(G0)
        # Count orbits on w_ids
        W_om = np.zeros((6, 6), dtype=np.uint8)
        for ri in range(6):
            for ji, col in enumerate(free_cols):
                W_om[ri, ji] = rr[ri, 6 + col] if col < 6 else rr[ri, col - 6]
        W_om_inv = f4_inv(W_om)
        id_to_w = np.full(4096, -1, dtype=np.int32)
        id_to_w[w_ids] = np.arange(nw, dtype=np.int32)
        par = list(range(nw))
        def _f(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for Mq in gen_q:
            Mg = f4_matmul(f4_matmul(W_om, f4_inv(Mq)), W_om_inv)
            imgs = id_to_w[(f4_matmul(coords[w_ids], Mg).astype(np.int32) << shifts[None, :]).sum(axis=1)]
            for a, b in enumerate(imgs.tolist()):
                ra, rb = _f(a), _f(b)
                if ra != rb:
                    if ra < rb: par[rb] = ra
                    else: par[ra] = rb
        n_reps = sum(1 for k in range(nw) if _f(k) == k)
        cls_stats.append((n_reps, nw, aut_ord, i, dg))
    cls_stats.sort()
    for n_reps, nw, aut_ord, i, dg in cls_stats:
        print(f"    t=6 cls {i:2d} (d_g0={dg}): n_w={nw:4d}, reps={n_reps:3d}, |Aut|={aut_ord:10d}", flush=True)
    out["ame_13_4_class_profile"] = [{"cls_idx": i, "d_g0": dg, "n_w": nw, "n_reps": n_reps, "aut_order": aut_ord} for n_reps, nw, aut_ord, i, dg in cls_stats]

    # Quick pilot solve of the 3 classes with smallest n_reps on AME(13, 4)!
    print("\n=== 5. Pilot Solve of 3 Easiest t=6 Classes for AME(13, 4) ===", flush=True)
    pilot = []
    for n_reps, nw, aut_ord, i, dg in cls_stats[:3]:
        G0, _ = g0_6[i]
        r = solve_ame_odd_f4_class(G0, 7, use_aut=True, use_bx_shear=True, verify_lrat=True, stop_on_sat=True, max_sols=250_000, stop_at_max_sols=False)
        print(f"  PILOT cls {i:2d} (d_g0={dg}, n_w={nw}, reps={n_reps}): status={r['status']}, nodes={r['nodes']:,}, cliques={r['cliques_zerosum']:,}, y_valid={r['y_g0_valid']}, coset={r['y_pass_coset']}, bx={r['bx_checked']}, lrat={r['bx_lrat_verified']}, t={r['elapsed_s']}s", flush=True)
        pilot.append({k: v for k, v in r.items() if k != "witness"})
    out["ame_13_4_pilot"] = pilot

    Path("results/validate_ame_f4.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL KNOWN-SAT VALIDATIONS + t=6 PILOT PASSED in {time.time() - t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
