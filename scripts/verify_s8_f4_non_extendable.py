#!/usr/bin/env python3
"""
Direct exhaustive F_4-linear non-extendability verification on S_8 (the unique F_4-linear
[[11, 3, 5]]_4 stabilizer code G_11 expanded over F_4) to [[12, 2, 6]]_4.

Proves directly — without even needing a second invocation of Ball-Gamboa-Lavrauw Theorem 14
at (n = 12, k = 5) — that ZERO F_4-linear vectors v in S_8^perp / S_8 (linear or non-F_16)
attain ququad distance >= 7 from S_8 across all (4^6 - 1)/3 = 1,365 projective cosets in PG(Q_4).
In fact, all 875 full-weight-7 cosets are eliminated at stage w_sys = 1 (by the 60 single-row-block
codewords of S_8 alone).

Validated on the positive control [[9, 1, 5]]_4 -> AME(10, 4) (dim Q = 2, |PG(Q)| = 5,
|P| = 5, 10 verified 2-row lifts).
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

MUL4 = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
INV4 = np.array([0, 1, 3, 2], dtype=np.uint8)


def f16_mul(a: int, b: int) -> int:
    res = 0
    for _ in range(4):
        if b & 1:
            res ^= a
        hi = a & 8
        a = (a << 1) & 15
        if hi:
            a ^= 3
        b >>= 1
    return res


F4_IN_F16 = [0, 1, 6, 7]
DECOMP = {x ^ f16_mul(2, z): (ix, iz) for ix, x in enumerate(F4_IN_F16) for iz, z in enumerate(F4_IN_F16)}


def f4_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int]]:
    M = mat.copy()
    rows, cols = M.shape
    pivs: list[int] = []
    r = 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if M[i, c]), None)
        if p is None:
            continue
        if p != r:
            M[[r, p]] = M[[p, r]]
        inv = INV4[M[r, c]]
        if inv != 1:
            M[r, c:] = MUL4[M[r, c:], inv]
        for i in range(rows):
            if i != r and M[i, c]:
                M[i, c:] ^= MUL4[M[i, c], M[r, c:]]
        pivs.append(c)
        r += 1
    return M[:r], pivs


def expand_f16_to_f4_sys(A16: list[list[int]]) -> np.ndarray:
    """Expand systematic G = [I_k | A16] over F_16 to 2k x 2(k+m) systematic F_4 matrix [I_{2k} | M_4]."""
    k, m = len(A16), len(A16[0])
    n = k + m
    S = np.zeros((2 * k, 2 * n), dtype=np.uint8)
    for r in range(k):
        S[2 * r, 2 * r] = 1
        S[2 * r + 1, 2 * r + 1] = 1
        for j in range(m):
            x0, z0 = DECOMP[A16[r][j]]
            x1, z1 = DECOMP[f16_mul(2, A16[r][j])]
            S[2 * r, 2 * k + 2 * j] = x0
            S[2 * r, 2 * k + 2 * j + 1] = z0
            S[2 * r + 1, 2 * k + 2 * j] = x1
            S[2 * r + 1, 2 * k + 2 * j + 1] = z1
    # Verify exact F_4 symplectic self-orthogonality
    X, Z = S[:, 0::2], S[:, 1::2]
    for a in range(2 * k):
        for b in range(2 * k):
            acc = 0
            for j in range(n):
                acc ^= int(MUL4[X[a, j], Z[b, j]]) ^ int(MUL4[Z[a, j], X[b, j]])
            assert acc == 0
    return S


def check_f4_extendability(name: str, S_sys: np.ndarray, k: int, m: int) -> dict:
    """Exhaustively enumerate ALL projective cosets in PG(Q) = PG(S^perp / S) with dist(v, S) >= m."""
    t0 = time.time()
    H = np.zeros((2 * k, 2 * m), dtype=np.uint8)
    for j in range(m):
        H[:, 2 * j] = S_sys[:, 2 * k + 2 * j + 1]
        H[:, 2 * j + 1] = S_sys[:, 2 * k + 2 * j]
    R, pivs = f4_rref(H)
    dim_q = 2 * m - len(pivs)
    frees = [c for c in range(2 * m) if c not in pivs]
    basis = np.zeros((dim_q, 2 * m), dtype=np.uint8)
    for idx, fc in enumerate(frees):
        basis[idx, fc] = 1
        for ri, pc in enumerate(pivs):
            basis[idx, pc] = R[ri, fc]

    proj_x, proj_z = [], []
    for hi in range(dim_q):
        lo = np.array(list(itertools.product(range(4), repeat=hi)), dtype=np.uint8)
        vx = np.broadcast_to(basis[hi, 0::2], (len(lo), m)).copy()
        vz = np.broadcast_to(basis[hi, 1::2], (len(lo), m)).copy()
        for b in range(hi):
            vx ^= MUL4[lo[:, b : b + 1], basis[b, 0::2]]
            vz ^= MUL4[lo[:, b : b + 1], basis[b, 1::2]]
        proj_x.append(vx)
        proj_z.append(vz)
    PX = np.vstack(proj_x)
    PZ = np.vstack(proj_z)
    PQ = PX | (PZ << 2)
    n_proj = int(len(PQ))
    mask_full = np.all(PQ != 0, axis=1)
    cand_q = PQ[mask_full]
    cand_x = PX[mask_full]
    cand_z = PZ[mask_full]

    c_all = np.array(list(itertools.product(range(4), repeat=2 * k)), dtype=np.uint8)[1:]
    w_sys = np.zeros(len(c_all), dtype=np.int32)
    for r in range(k):
        w_sys += ((c_all[:, 2 * r] | c_all[:, 2 * r + 1]) != 0).astype(np.int32)
    cx = np.zeros((len(c_all), m), dtype=np.uint8)
    cz = np.zeros((len(c_all), m), dtype=np.uint8)
    for r in range(2 * k):
        cx ^= MUL4[c_all[:, r : r + 1], S_sys[r, 2 * k :: 2]]
        cz ^= MUL4[c_all[:, r : r + 1], S_sys[r, 2 * k + 1 :: 2]]
    cws_q = cx | (cz << 2)

    surv_idx = np.arange(len(cand_q))
    stage_counts = {"all_proj": n_proj, "full_wt_m": int(len(cand_q))}
    for ws in range(1, k + 1):
        req = m - ws
        if req <= 0 or len(surv_idx) == 0:
            stage_counts[f"after_wsys_{ws}"] = int(len(surv_idx))
            continue
        grp = cws_q[w_sys == ws]
        sub_q = cand_q[surv_idx]
        keep = np.ones(len(sub_q), dtype=bool)
        for i in range(0, len(sub_q), 64):
            blk = sub_q[i : i + 64]
            ok_blk = np.ones(len(blk), dtype=bool)
            for g0 in range(0, len(grp), 2048):
                gblk = grp[g0 : g0 + 2048]
                wts = (blk[:, None, :] != gblk[None, :, :]).sum(axis=2)
                ok_blk &= wts.min(axis=1) >= req
                if not np.any(ok_blk):
                    break
            keep[i : i + 64] = ok_blk
        surv_idx = surv_idx[keep]
        stage_counts[f"after_wsys_{ws}"] = int(len(surv_idx))

    n_good = int(len(surv_idx))
    n_lifts = 0
    if n_good >= 2:
        gx, gz = cand_x[surv_idx], cand_z[surv_idx]

        def canon_row(rx: np.ndarray, rz: np.ndarray) -> tuple[int, ...]:
            for j in range(m):
                if rx[j] or rz[j]:
                    lead = int(rx[j]) if rx[j] else int(rz[j])
                    inv = int(INV4[lead])
                    return tuple((int(MUL4[inv, rx[t]]) | (int(MUL4[inv, rz[t]]) << 2)) for t in range(m))
            return ()

        gset = {canon_row(gx[i], gz[i]) for i in range(n_good)}
        for i in range(n_good):
            for j in range(i + 1, n_good):
                sp = 0
                for t in range(m):
                    sp ^= int(MUL4[gx[i, t], gz[j, t]]) ^ int(MUL4[gz[i, t], gx[j, t]])
                if not sp:
                    continue
                inv = int(INV4[sp])
                vx2, vz2 = MUL4[inv, gx[j]], MUL4[inv, gz[j]]
                ok2 = True
                for c in (1, 2, 3):
                    if canon_row(gx[i] ^ MUL4[c, vx2], gz[i] ^ MUL4[c, vz2]) not in gset:
                        ok2 = False
                        break
                if ok2:
                    n_lifts += 1
                    # On first lift, independently verify all C(k+m+1, k+1) full ranks!
                    if n_lifts == 1:
                        n1 = k + m + 1
                        G = np.zeros((2 * (k + 1), 2 * n1), dtype=np.uint8)
                        G[: 2 * k, : 2 * (k + m)] = S_sys
                        G[2 * k, 2 * k : 2 * (k + m) : 2] = gx[i]
                        G[2 * k, 2 * k + 1 : 2 * (k + m) : 2] = gz[i]
                        G[2 * k, 2 * (k + m)] = 1
                        G[2 * k + 1, 2 * k : 2 * (k + m) : 2] = vx2
                        G[2 * k + 1, 2 * k + 1 : 2 * (k + m) : 2] = vz2
                        G[2 * k + 1, 2 * (k + m) + 1] = 1
                        # Verify symplectic self-orthogonality
                        X1, Z1 = G[:, 0::2], G[:, 1::2]
                        for a in range(2 * (k + 1)):
                            for b in range(2 * (k + 1)):
                                acc = 0
                                for t in range(n1):
                                    acc ^= int(MUL4[X1[a, t], Z1[b, t]]) ^ int(MUL4[Z1[a, t], X1[b, t]])
                                assert acc == 0
                        # Verify MDS: every (k+1)-ququad submatrix has full rank 2*(k+1)
                        for comb in itertools.combinations(range(n1), k + 1):
                            cols = [2 * q + s for q in comb for s in (0, 1)]
                            assert f4_rref(G[:, cols])[0].shape[0] == 2 * (k + 1)

    res = {
        "name": name,
        "k": k,
        "m": m,
        "dim_q": dim_q,
        "n_proj": n_proj,
        "stage_counts": stage_counts,
        "n_good_proj_P": n_good,
        "n_2row_lifts": n_lifts,
        "elapsed_s": round(time.time() - t0, 4),
    }
    print(f"[{name}] dim_Q={dim_q}, stages={stage_counts}, |P|={n_good}, 2-row lifts={n_lifts} ({res['elapsed_s']}s)")
    return res


def main() -> None:
    dsan = json.loads(Path("results/certify_f16_direct_sanity.json").read_text())
    A9 = dsan["known_sat_9_1_5_m5_k4"][0]["witness_A"]
    S9 = expand_f16_to_f4_sys(A9)
    r_ctrl = check_f4_extendability("control_9_1_5_to_ame10", S9, 4, 5)
    assert r_ctrl["n_good_proj_P"] == 5 and r_ctrl["n_2row_lifts"] == 10

    A11 = [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 2, 8, 15, 3, 14, 9],
        [1, 8, 15, 2, 14, 9, 3],
        [1, 15, 2, 8, 9, 3, 14],
    ]
    S8 = expand_f16_to_f4_sys(A11)
    # Independently confirm S8 itself is a valid [[11, 3, 5]]_4 MDS stabilizer code (all C(11,4)=330 full ranks)
    for comb in itertools.combinations(range(11), 4):
        cols = [2 * q + s for q in comb for s in (0, 1)]
        assert f4_rref(S8[:, cols])[0].shape[0] == 8
    r_tgt = check_f4_extendability("target_S8_G11_to_12_2_6", S8, 4, 7)
    assert r_tgt["dim_q"] == 6 and r_tgt["n_proj"] == 1365
    assert r_tgt["stage_counts"]["full_wt_m"] == 875
    assert r_tgt["stage_counts"]["after_wsys_1"] == 0
    assert r_tgt["n_good_proj_P"] == 0 and r_tgt["n_2row_lifts"] == 0

    out = {"control_9_1_5_to_ame10": r_ctrl, "target_S8_G11_to_12_2_6": r_tgt}
    out_path = Path("results/s8_f4_non_extendable.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
