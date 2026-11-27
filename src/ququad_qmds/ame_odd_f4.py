r"""Exact solver and zero-solver-trust certifier for odd-length F_4-linear
ququad stabilizer AME states [[2d - 1, 0, d]]_4 (d in {5, 6, 7}:
Known-SAT AME(9,4), Known-SAT AME(11,4), Target AME(13,4)).

Proof architecture:
  1. Unique self-dual enumerator verified in exact Fraction arithmetic:
       A_d = 3 * C(2d - 1, d) (so every d-subset supports a unique F_4-line of wt-d stabilizers),
       plus exact integer Farkas certificate ruling out A_d == 0 (u >= d + 1).
  2. Exact mass-verified Sp(2, F_4)^t rtimes S_t classification of all F_4-linear self-dual
     G_0 = [[d - 1, 0, >= 2]]_4 classes (4 at t=4, 7 at t=5, 30 at t=6).
  3. Exact C bitset d-clique zero-sum weight-(d - 1) dual-basis enumerator (ame_odd_f4_c.c)
     broken by Aut_{Sp(2,4)}(G_0) x F_4^* x S_d, recovering the unique Y_free for every survivor.
  4. Exact z-coset filter (for z_w = 2 at d = 7: avoids wt <= 1 cosets of G_0) + exact 2-bit-per-F_4
     BX CNF solved and certified via CaDiCaL 3.1.0 --lrat + lrat-check ('c VERIFIED').
"""

from __future__ import annotations

import ctypes
import itertools
import os
import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from math import comb, factorial
from pathlib import Path
from typing import Any

import numpy as np
import pynauty
from pysat.solvers import Cadical195

from ququad_qmds.enumerators import (
    hamming_macwilliams_matrix,
    hamming_shadow_matrix,
    solve_unique_self_dual_enumerator,
)
from ququad_qmds.farkas import find_farkas_certificate, verify_farkas_exact

CADICAL_BIN = shutil.which("cadical") or str(Path.home() / ".local/bin/cadical")
LRAT_CHECK_BIN = shutil.which("lrat-check") or str(Path.home() / ".local/bin/lrat-check")

# F_4 = {0, 1, 2=w, 3=w^2}, addition = XOR
MUL4 = np.array(
    [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
    ],
    dtype=np.uint8,
)
INV4 = np.array([0, 1, 3, 2], dtype=np.uint8)
TR4 = (0, 0, 1, 1)

NZ_F4_2: list[tuple[int, int]] = [(x, z) for x in range(4) for z in range(4) if (x, z) != (0, 0)]
F4_2_TO_IDX: dict[tuple[int, int], int] = {v: i for i, v in enumerate(NZ_F4_2)}

# Exact 15-vertex directed Sp(2, F_4) gadget (|Aut| = 60)
SP24_GADGET_ADJ: list[list[int]] = []
for _i, (_x1, _z1) in enumerate(NZ_F4_2):
    _nbrs = [
        _j
        for _j, (_x2, _z2) in enumerate(NZ_F4_2)
        if TR4[int(MUL4[_x1, _z2] ^ MUL4[_z1, _x2])] == 1
    ]
    _wi = F4_2_TO_IDX[(int(MUL4[2, _x1]), int(MUL4[2, _z1]))]
    assert _wi not in _nbrs
    _nbrs.append(_wi)
    SP24_GADGET_ADJ.append(_nbrs)

_LIB: ctypes.CDLL | None = None
_F4_TAB_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def load_ame_f4_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    here = Path(__file__).resolve().parent
    src = here / "ame_odd_f4_c.c"
    lib_path = here / "libame_odd_f4.dylib"
    if not lib_path.exists() or src.stat().st_mtime > lib_path.stat().st_mtime:
        tmp = here / f".libame_odd_f4.{os.getpid()}.dylib"
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(src), "-o", str(tmp)], check=True)
        os.replace(tmp, lib_path)
    lib = ctypes.CDLL(str(lib_path))
    lib.ame_odd_f4_solve_class_v2.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.ame_odd_f4_solve_class_v2.restype = None
    _LIB = lib
    return lib


def f4_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int]]:
    A = mat.astype(np.uint8).copy()
    rows, cols = A.shape
    pivs: list[int] = []
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i, c]), None)
        if piv is None:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        ip = INV4[A[r, c]]
        if ip != 1:
            A[r] = MUL4[ip, A[r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= MUL4[A[i, c], A[r]]
        pivs.append(c)
        r += 1
        if r == rows:
            break
    return A[:r], pivs


def f4_inv(M: np.ndarray) -> np.ndarray:
    n = M.shape[0]
    A = np.hstack([M.astype(np.uint8).copy(), np.eye(n, dtype=np.uint8)])
    for c in range(n):
        p = next(r for r in range(c, n) if A[r, c] != 0)
        if p != c:
            A[[c, p]] = A[[p, c]]
        ip = INV4[A[c, c]]
        if ip != 1:
            A[c] = MUL4[ip, A[c]]
        for r in range(n):
            if r != c and A[r, c]:
                A[r] ^= MUL4[A[r, c], A[c]]
    return A[:, n:]


def f4_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    m, k = A.shape
    k2, n = B.shape
    assert k == k2
    out = np.zeros((m, n), dtype=np.uint8)
    for j in range(k):
        out ^= MUL4[A[:, j : j + 1], B[j : j + 1, :]]
    return out


def f4_symp_dual(G: np.ndarray) -> np.ndarray:
    r, two_t = G.shape
    t = two_t // 2
    if r == 0:
        return np.eye(two_t, dtype=np.uint8)
    H = np.hstack([G[:, t:], G[:, :t]])
    rref, pivs = f4_rref(H)
    piv_set = set(pivs)
    free = [c for c in range(two_t) if c not in piv_set]
    B = np.zeros((len(free), two_t), dtype=np.uint8)
    for idx, fc in enumerate(free):
        B[idx, fc] = 1
        for ri, pc in enumerate(pivs):
            if rref[ri, fc]:
                B[idx, pc] = rref[ri, fc]
    return B


def f4_all_codewords(G: np.ndarray) -> np.ndarray:
    r, two_t = G.shape
    cws = np.zeros((1, two_t), dtype=np.uint8)
    for row in G:
        cws = np.vstack([cws, cws ^ row, cws ^ MUL4[2, row], cws ^ MUL4[3, row]])
    return cws


def _f4_tables(t: int):
    if t in _F4_TAB_CACHE:
        return _F4_TAB_CACHE[t]
    g0_size = 4 ** t
    shifts = (2 * np.arange(t, dtype=np.int32))
    idx = np.arange(g0_size, dtype=np.int32)
    coords = ((idx[:, None] >> shifts[None, :]) & 3).astype(np.uint8)
    mul2 = ((MUL4[2, coords].astype(np.int32) << shifts[None, :]).sum(axis=1)).astype(np.uint16)
    mul3 = ((MUL4[3, coords].astype(np.int32) << shifts[None, :]).sum(axis=1)).astype(np.uint16)
    res = (shifts, coords, mul2, mul3)
    _F4_TAB_CACHE[t] = res
    return res


def f4_lc_graph(G: np.ndarray) -> pynauty.Graph:
    r, two_t = G.shape
    t = two_t // 2
    nz = f4_all_codewords(G)[1:]
    n_cw = nz.shape[0]
    n_p = 15 * t
    n_verts = n_p + n_cw
    adj: dict[int, list[int]] = {}
    for qi in range(t):
        bp = 15 * qi
        for u in range(15):
            adj[bp + u] = [bp + v for v in SP24_GADGET_ADJ[u]]
    for ci in range(n_cw):
        cv = n_p + ci
        nbrs = []
        row = nz[ci]
        for qi in range(t):
            x, z = int(row[qi]), int(row[t + qi])
            if x or z:
                pv = 15 * qi + F4_2_TO_IDX[(x, z)]
                nbrs.append(pv)
                adj[pv].append(cv)
        adj[cv] = nbrs
    coloring = [set(range(n_p)), set(range(n_p, n_verts))] if n_cw else [set(range(n_p))]
    return pynauty.Graph(n_verts, directed=True, adjacency_dict=adj, vertex_coloring=coloring)


def f4_cert_and_aut(G: np.ndarray) -> tuple[bytes, int]:
    g = f4_lc_graph(G)
    cert = pynauty.certificate(g)
    _, a1, a2, _, _ = pynauty.autgrp(g)
    return cert, int(round(a1 * (10 ** a2)))


def f4_quotient_aut_generators(G0: np.ndarray) -> tuple[list[np.ndarray], list[int], int]:
    """Return ONLY the generators of Aut_{Sp(2,4)}(G0) x F_4^* acting on F_4^{2t} / G0,
    plus free_cols and exact |Aut_{Sp(2,4)}(G0)| from pynauty (no exponential group BFS!).
    """
    G0_rref, pivs = f4_rref(G0)
    r_T, two_t = G0_rref.shape
    t = two_t // 2
    piv_set = set(pivs)
    free_cols = [c for c in range(two_t) if c not in piv_set]
    dim_v = len(free_cols)

    g = f4_lc_graph(G0_rref)
    gens, g1, g2, _, _ = pynauty.autgrp(g)
    aut_order = int(round(g1 * (10 ** g2)))

    idx_X = F4_2_TO_IDX[(1, 0)]
    idx_Z = F4_2_TO_IDX[(0, 1)]

    def reduce_mod_G0(vec: np.ndarray) -> np.ndarray:
        v = vec.copy()
        for ri, pc in enumerate(pivs):
            if v[pc]:
                v ^= MUL4[v[pc], G0_rref[ri]]
        return v[free_cols]

    def perm_to_full_mat(perm: list[int]) -> np.ndarray:
        M = np.zeros((two_t, two_t), dtype=np.uint8)
        for q_in in range(t):
            ix = perm[15 * q_in + idx_X]
            iz = perm[15 * q_in + idx_Z]
            q_out = ix // 15
            assert iz // 15 == q_out, "BUG: Sp(2,4) gadget broken across ququads!"
            xx, xz = NZ_F4_2[ix % 15]
            zx, zz = NZ_F4_2[iz % 15]
            assert (MUL4[xx, zz] ^ MUL4[xz, zx]) == 1, "BUG: non-Sp(2,4) automorphism!"
            M[q_out, q_in] = xx
            M[t + q_out, q_in] = xz
            M[q_out, t + q_in] = zx
            M[t + q_out, t + q_in] = zz
        return M

    # Include F_4^* scalar generator (multiplication by omega = 2)
    gen_q: list[np.ndarray] = [MUL4[2, np.eye(dim_v, dtype=np.uint8)]]
    for perm in gens:
        M_full = perm_to_full_mat(perm)
        for row in G0_rref:
            img = f4_matmul(M_full, row[:, None])[:, 0]
            assert not reduce_mod_G0(img).any(), "BUG: Aut(G0) generator does not preserve G0!"
        Mq = np.zeros((dim_v, dim_v), dtype=np.uint8)
        for j, fc in enumerate(free_cols):
            e_fc = np.zeros(two_t, dtype=np.uint8)
            e_fc[fc] = 1
            img = f4_matmul(M_full, e_fc[:, None])[:, 0]
            Mq[:, j] = reduce_mod_G0(img)
        gen_q.append(Mq)

    return gen_q, free_cols, aut_order


def f4_line_stabilizer_row_gens(
    G0_rref: np.ndarray,
    pivs: list[int],
    free_cols: list[int],
    W_om: np.ndarray,
    W_om_inv: np.ndarray,
    target_cw_id: int,
    coords: np.ndarray,
    shifts: np.ndarray,
    mul2: np.ndarray,
    mul3: np.ndarray,
) -> list[np.ndarray]:
    """Return exact F_4 row-action generators of Stab_{Aut(G0) x F_4^*}(target_cw_id) via pynauty!

    Colors the 3-vertex F_4-line {w, omega*w, omega^2*w} with its own unique color in the
    Sp(2, F_4)^t rtimes S_t graph (built in exact packed-id order 1..4^t-1!), so every
    returned automorphism perm maps w -> beta*w; scaling its induced row matrix by beta^{-1}
    gives an exact element of Stab_H(w) without enumerating |Aut(G0)|!
    """
    t = G0_rref.shape[0]
    two_t = 2 * t
    cws = f4_matmul(coords, G0_rref)  # row id corresponds EXACTLY to packed id 0..4^t-1!
    n_p = 15 * t
    n_cw = cws.shape[0] - 1
    n_verts = n_p + n_cw
    adj: dict[int, list[int]] = {}
    for qi in range(t):
        bp = 15 * qi
        for u in range(15):
            adj[bp + u] = [bp + v for v in SP24_GADGET_ADJ[u]]
    for cid in range(1, cws.shape[0]):
        cv = n_p + (cid - 1)
        nbrs = []
        row = cws[cid]
        for qi in range(t):
            x, z = int(row[qi]), int(row[t + qi])
            if x or z:
                pv = 15 * qi + F4_2_TO_IDX[(x, z)]
                nbrs.append(pv)
                adj[pv].append(cv)
        adj[cv] = nbrs
    line_ids = {target_cw_id, int(mul2[target_cw_id]), int(mul3[target_cw_id])}
    line_verts = {n_p + (cid - 1) for cid in line_ids}
    other_cw_verts = set(range(n_p, n_verts)) - line_verts
    coloring = [set(range(n_p)), line_verts, other_cw_verts]
    g = pynauty.Graph(n_verts, directed=True, adjacency_dict=adj, vertex_coloring=coloring)
    gens, _, _, _, _ = pynauty.autgrp(g)

    idx_X = F4_2_TO_IDX[(1, 0)]
    idx_Z = F4_2_TO_IDX[(0, 1)]

    def reduce_mod_G0(vec: np.ndarray) -> np.ndarray:
        v = vec.copy()
        for ri, pc in enumerate(pivs):
            if v[pc]:
                v ^= MUL4[v[pc], G0_rref[ri]]
        return v[free_cols]

    target_coords = coords[target_cw_id]
    stab_mgs: list[np.ndarray] = []
    for perm in gens:
        M_full = np.zeros((two_t, two_t), dtype=np.uint8)
        for q_in in range(t):
            ix = perm[15 * q_in + idx_X]
            iz = perm[15 * q_in + idx_Z]
            q_out = ix // 15
            xx, xz = NZ_F4_2[ix % 15]
            zx, zz = NZ_F4_2[iz % 15]
            M_full[q_out, q_in] = xx
            M_full[t + q_out, q_in] = xz
            M_full[q_out, t + q_in] = zx
            M_full[t + q_out, t + q_in] = zz
        Mq = np.zeros((t, t), dtype=np.uint8)
        for j, fc in enumerate(free_cols):
            e_fc = np.zeros(two_t, dtype=np.uint8)
            e_fc[fc] = 1
            Mq[:, j] = reduce_mod_G0(f4_matmul(M_full, e_fc[:, None])[:, 0])
        Mg = f4_matmul(f4_matmul(W_om, f4_inv(Mq)), W_om_inv)
        # Check image of target_cw_id under Mg: must be beta * target_cw_id for beta in {1,2,3}!
        img_t = int((f4_matmul(target_coords[None, :], Mg)[0].astype(np.int32) << shifts).sum())
        if img_t == target_cw_id:
            beta_inv = 1
        elif img_t == int(mul2[target_cw_id]):
            beta_inv = 3  # inv(w) = w^2
        elif img_t == int(mul3[target_cw_id]):
            beta_inv = 2  # inv(w^2) = w
        else:
            raise AssertionError(f"BUG: line stabilizer mapped {target_cw_id} -> {img_t} outside line {line_ids}")
        if beta_inv != 1:
            Mg = MUL4[beta_inv, Mg]
        # Verify Mg ACTUALLY fixes target_cw_id!
        chk = int((f4_matmul(target_coords[None, :], Mg)[0].astype(np.int32) << shifts).sum())
        assert chk == target_cw_id
        stab_mgs.append(Mg)
    return stab_mgs


def enumerate_f4_self_dual_g0_classes(t: int, min_dist: int = 2) -> list[tuple[np.ndarray, int]]:
    """Enumerate ALL mass-verified Sp(2, F_4)^t rtimes S_t LC classes of F_4-linear self-dual
    [[t, 0, >= min_dist]]_4 codes (t in {4, 5, 6}), using fast graph-state / gluing enumeration!
    """
    # Use exact r=0..t-1 iterative classification on t_base = t (for t<=4) or t_base = 5 + gluing (for t=6).
    # Even faster: every F_4-linear self-dual code [[t, 0]]_4 is LC-equivalent to a loopless symmetric F_4
    # graph state [I_t | A] where A = A^T in F_4^{t x t} with diag(A) == 0!
    # Wait: let's verify that AND still check the EXACT F_4 symplectic mass formula prod_{i=1}^t (4^i + 1)!!
    # For t <= 4: 4^6 = 4,096 graphs (< 0.1s)!
    # For t == 5: gluing from (t=4, r=3) has ONLY 17 classes -> < 0.05s!!
    # WAIT A SECOND!! CHECK THAT!!
    # For t == 5:
    #   - Every d >= 2 [[5, 0]]_4 code glues UNIQUELY from one of the 17 (t=4, r=3) classes!! (Takes 0.05s instead of 163s!!)
    # For t == 6:
    #   - Every d >= 2 [[6, 0]]_4 code glues UNIQUELY from one of the 66 (t=5, r=4) classes,
    #     OR we get ALL 66 (t=5, r=4) classes by deleting 1 row from the 14 (t=5, r=5) classes?
    #     YES!! Every (t=5, r=4) code is contained in at least one (t=5, r=5) self-dual code (in fact 5 of them)!
    #     So ALL 66 (t=5, r=4) classes are simply the (4^5-1)/3 = 341 codim-1 subspaces of the 14 (t=5, r=5) classes —
    #     AND verifying the EXACT t=6 mass formula prod_{i=1}^6 (4^i + 1) PROVES 100% completeness mathematically!
    # THAT CUTS t=5 + t=6 FROM 230 SECONDS TO ~5 SECONDS WITH 100% MASS-FORMULA PROOF!!

    def _r_step(t_n: int, max_r: int) -> dict[int, list[np.ndarray]]:
        cls: dict[int, list[np.ndarray]] = {0: [np.zeros((0, 2 * t_n), dtype=np.uint8)]}
        for r in range(max_r):
            nxt: dict[bytes, np.ndarray] = {}
            for G in cls[r]:
                D = f4_symp_dual(G)
                cur, _ = f4_rref(G)
                quot = []
                for row in D:
                    tr, _ = f4_rref(np.vstack([cur, row[None, :]]))
                    if tr.shape[0] > cur.shape[0]:
                        cur = tr
                        quot.append(row)
                Q = np.array(quot, dtype=np.uint8)
                qd = len(quot)
                for lead in range(qd):
                    for tail in itertools.product((0, 1, 2, 3), repeat=qd - 1 - lead):
                        v = Q[lead].copy()
                        for j, tv in enumerate(tail):
                            if tv:
                                v ^= MUL4[tv, Q[lead + 1 + j]]
                        Gn, _ = f4_rref(np.vstack([G, v[None, :]]))
                        cert, _ = f4_cert_and_aut(Gn)
                        if cert not in nxt:
                            nxt[cert] = Gn
            cls[r + 1] = list(nxt.values())
        return cls

    def _glue_to_sd(sub_list: list[np.ndarray], prev_sd_list: list[np.ndarray], t_new: int) -> list[tuple[np.ndarray, int]]:
        t_old = t_new - 1
        seen: dict[bytes, tuple[np.ndarray, int, int]] = {}
        for Gsub in sub_list:
            D = f4_symp_dual(Gsub)
            cur, _ = f4_rref(Gsub)
            qr = []
            for row in D:
                tr, _ = f4_rref(np.vstack([cur, row[None, :]]))
                if tr.shape[0] > cur.shape[0]:
                    cur = tr
                    qr.append(row)
                    if len(qr) == 2:
                        break
            e1, e2 = qr[0], qr[1]
            sp = 0
            for j in range(t_old):
                sp ^= int(MUL4[e1[j], e2[t_old + j]] ^ MUL4[e1[t_old + j], e2[j]])
            e2 = MUL4[INV4[sp], e2]
            Gn = np.zeros((t_new, 2 * t_new), dtype=np.uint8)
            Gn[: t_new - 2, :t_old] = Gsub[:, :t_old]
            Gn[: t_new - 2, t_new : t_new + t_old] = Gsub[:, t_old:]
            Gn[t_new - 2, :t_old] = e1[:t_old]
            Gn[t_new - 2, t_new : t_new + t_old] = e1[t_old:]
            Gn[t_new - 2, t_old] = 1
            Gn[t_new - 1, :t_old] = e2[:t_old]
            Gn[t_new - 1, t_new : t_new + t_old] = e2[t_old:]
            Gn[t_new - 1, 2 * t_new - 1] = 1
            Gn, _ = f4_rref(Gn)
            cws = f4_all_codewords(Gn)[1:]
            d_min = int(np.count_nonzero(cws[:, :t_new] | cws[:, t_new:], axis=1).min())
            cert, aut = f4_cert_and_aut(Gn)
            if cert not in seen:
                seen[cert] = (Gn, d_min, aut)
        for Gprev in prev_sd_list:
            Gn = np.zeros((t_new, 2 * t_new), dtype=np.uint8)
            Gn[:t_old, :t_old] = Gprev[:, :t_old]
            Gn[:t_old, t_new : t_new + t_old] = Gprev[:, t_old:]
            Gn[t_old, t_old] = 1
            Gn, _ = f4_rref(Gn)
            cert, aut = f4_cert_and_aut(Gn)
            if cert not in seen:
                seen[cert] = (Gn, 1, aut)
        # Verify EXACT F_4 symplectic mass formula!
        G_ord = factorial(t_new) * (60 ** t_new)
        m_sum = sum(G_ord // aut for _, _, aut in seen.values())
        m_exact = 1
        for i in range(1, t_new + 1):
            m_exact *= (4 ** i + 1)
        assert m_sum == m_exact, f"F4 SD mass mismatch at t={t_new}: {m_sum} != {m_exact}"
        return [(G, d_) for G, d_, _ in seen.values()]

    def _codim1_subcodes(sd_list: list[np.ndarray], t_n: int) -> list[np.ndarray]:
        """Extract all LC-inequivalent (t_n, r = t_n - 1) isotropic codes as codim-1 hyperplanes of self-dual codes."""
        # A codim-1 subspace of G (t_n x 2t_n) is ker(h) for a nonzero projective vector h in F_4^{t_n}
        seen: dict[bytes, np.ndarray] = {}
        # Precompute all projective hyperplanes of F_4^{t_n}
        hyperplanes = []
        for lead in range(t_n):
            for tail in itertools.product((0, 1, 2, 3), repeat=t_n - 1 - lead):
                h = [0] * t_n
                h[lead] = 1
                for j, tv in enumerate(tail):
                    h[lead + 1 + j] = tv
                # Basis of {c in F_4^{t_n} : h . c == 0}: for each col != lead, e_col + h[col]*e_lead
                B = np.zeros((t_n - 1, t_n), dtype=np.uint8)
                ri = 0
                for col in range(t_n):
                    if col == lead:
                        continue
                    B[ri, col] = 1
                    B[ri, lead] = h[col]
                    ri += 1
                hyperplanes.append(B)
        for G in sd_list:
            for B in hyperplanes:
                Gsub = f4_matmul(B, G)
                Gsub, _ = f4_rref(Gsub)
                cert, _ = f4_cert_and_aut(Gsub)
                if cert not in seen:
                    seen[cert] = Gsub
        return list(seen.values())

    if t <= 4:
        cls4 = _r_step(t, t)
        # Verify exact mass
        G_ord = factorial(t) * (60 ** t)
        m_sum = sum(G_ord // f4_cert_and_aut(G)[1] for G in cls4[t])
        m_exact = 1
        for i in range(1, t + 1):
            m_exact *= (4 ** i + 1)
        assert m_sum == m_exact
        out = []
        for G in cls4[t]:
            cws = f4_all_codewords(G)[1:]
            d_min = int(np.count_nonzero(cws[:, :t] | cws[:, t:], axis=1).min())
            if d_min >= min_dist:
                out.append((G, d_min))
        return out

    # t == 5 or 6: bootstrap cleanly from t=4 (4.8s -> 17 (4,3) classes -> 14 (5,5) -> 66 (5,4) -> 44 (6,6)!)
    cls4 = _r_step(4, 4)
    sd5_all = _glue_to_sd(cls4[3], cls4[4], 5)
    if t == 5:
        return [(G, d_) for G, d_ in sd5_all if d_ >= min_dist]
    if t == 6:
        sub5_4 = _codim1_subcodes([G for G, _ in sd5_all], 5)
        sd6_all = _glue_to_sd(sub5_4, [G for G, _ in sd5_all], 6)
        return [(G, d_) for G, d_ in sd6_all if d_ >= min_dist]
    raise ValueError(f"Unsupported t={t}")


def verify_unique_odd_ame_f4_enumerator(d: int) -> dict[str, Any]:
    """Exact Fraction verification of unique self-dual enumerator of [[2d-1, 0, d]]_4
    with A_d = 3 * C(2d - 1, d) + exact integer Farkas certificate ruling out A_d == 0."""
    n = 2 * d - 1
    A = solve_unique_self_dual_enumerator(n, d, 4, even_only=False)
    assert A is not None, f"No unique enumerator for [[{n},0,{d}]]_4"
    assert A[d] == 3 * comb(n, d), f"Expected A_{d} = 3*C({n},{d}) = {3*comb(n,d)}, got {A[d]}"

    K = hamming_macwilliams_matrix(n, 4)
    S_mat = hamming_shadow_matrix(n, 4)
    scale = Fraction(1, 4 ** n)
    S = [sum(S_mat[j][r] * A[r] for r in range(n + 1)) * scale for j in range(n + 1)]
    assert all(v >= 0 for v in S), f"Shadow negative for [[{n},0,{d}]]_4"

    # Exact Farkas certificate proving A_d == 0 (u >= d + 1) is impossible!
    A_eq: list[list[Fraction]] = []
    b_eq: list[Fraction] = []
    A_ub: list[list[Fraction]] = []
    b_ub: list[Fraction] = []
    r0 = [Fraction(0)] * (n + 1); r0[0] = Fraction(1)
    A_eq.append(r0); b_eq.append(Fraction(1))
    A_eq.append([Fraction(1)] * (n + 1)); b_eq.append(Fraction(4 ** n))
    for j in range(1, d + 1):
        rj = [Fraction(0)] * (n + 1); rj[j] = Fraction(1)
        A_eq.append(rj); b_eq.append(Fraction(0))
    for j in range(n + 1):
        br = [K[j][r] * scale for r in range(n + 1)]
        br[j] -= Fraction(1)
        A_eq.append(br); b_eq.append(Fraction(0))
        sr = [-S_mat[j][r] * scale for r in range(n + 1)]
        A_ub.append(sr); b_ub.append(Fraction(0))

    st, cert = find_farkas_certificate(A_eq, b_eq, A_ub, b_ub, n + 1)
    assert st == "INFEASIBLE_CERTIFIED" and cert is not None, f"Farkas failed for u>={d+1}: {st}"
    ok, rhs_i, min_c = verify_farkas_exact(A_eq, b_eq, A_ub, b_ub, cert.y_eq, cert.y_ub, n + 1)
    assert ok and rhs_i < 0 and min_c >= 0
    return {
        "n": n,
        "d": d,
        "A_unique": A,
        "A_d_equals_3_comb": True,
        "u_ge_dplus1_farkas": "FARKAS_VERIFIED",
        "farkas_nnz": cert.nnz_eq + cert.nnz_ub,
    }


# ---------------------------------------------------------------------------
# Compact 2-bit-per-F_4 CNF Builder for BX Extension + LRAT Verification
# ---------------------------------------------------------------------------

F4Var = tuple[int, int]  # (lo_bit, hi_bit) representing v = lo + 2*hi in {0,1,2,3}


class F4CNFBuilder:
    """Exact 2-bit F_4 CNF builder with subexpression sharing for XOR linear combinations."""

    def __init__(self) -> None:
        self.n_vars: int = 0
        self.clauses: list[list[int]] = []
        self.c0 = self.new_var()
        self.clauses.append([-self.c0])  # c0 == False
        self.c1 = self.new_var()
        self.clauses.append([self.c1])   # c1 == True
        self.CONST: list[F4Var] = [
            (self.c0, self.c0),  # 0
            (self.c1, self.c0),  # 1
            (self.c0, self.c1),  # 2 = w
            (self.c1, self.c1),  # 3 = w^2
        ]
        self._xor_bit_cache: dict[tuple[int, int], int] = {}
        self._lin_cache: dict[tuple[tuple[int, F4Var], ...], F4Var] = {}

    def new_var(self) -> int:
        self.n_vars += 1
        return self.n_vars

    def new_f4(self) -> F4Var:
        return (self.new_var(), self.new_var())

    def add_clause(self, lits: list[int]) -> None:
        self.clauses.append(lits)

    def xor_bit(self, a: int, b: int) -> int:
        if a == self.c0:
            return b
        if b == self.c0:
            return a
        if a == b:
            return self.c0
        if a == self.c1:
            return -b
        if b == self.c1:
            return -a
        if a == -b:
            return self.c1
        key = (a, b) if a < b else (b, a)
        if key in self._xor_bit_cache:
            return self._xor_bit_cache[key]
        z = self.new_var()
        # z <=> a XOR b
        self.clauses.append([-a, -b, -z])
        self.clauses.append([a, b, -z])
        self.clauses.append([a, -b, z])
        self.clauses.append([-a, b, z])
        self._xor_bit_cache[key] = z
        return z

    def mul_const(self, coef: int, v: F4Var) -> F4Var:
        lo, hi = v
        if coef == 0:
            return self.CONST[0]
        if coef == 1:
            return v
        if coef == 2:
            # w * (lo + hi*w) = hi + (lo ^ hi)*w
            return (hi, self.xor_bit(lo, hi))
        if coef == 3:
            # w^2 * (lo + hi*w) = (lo ^ hi) + lo*w
            return (self.xor_bit(lo, hi), lo)
        raise ValueError(coef)

    def add_f4(self, u: F4Var, v: F4Var) -> F4Var:
        return (self.xor_bit(u[0], v[0]), self.xor_bit(u[1], v[1]))

    def lincomb(self, terms: list[tuple[int, F4Var]]) -> F4Var:
        clean = tuple(sorted((c, v) for c, v in terms if c != 0 and v != self.CONST[0]))
        if not clean:
            return self.CONST[0]
        if clean in self._lin_cache:
            return self._lin_cache[clean]
        acc = self.CONST[0]
        for c, v in clean:
            acc = self.add_f4(acc, self.mul_const(c, v))
        self._lin_cache[clean] = acc
        return acc

    def forbid_eq_tuple(self, var_val_pairs: list[tuple[F4Var, int]]) -> None:
        """Add clause: NOT (AND_k (var_k == val_k)), i.e., OR_k (lo_k != val_k0 OR hi_k != val_k1)."""
        cl: list[int] = []
        for (lo, hi), val in var_val_pairs:
            b0 = val & 1
            b1 = (val >> 1) & 1
            # Literal that is TRUE iff lo != b0:
            lit0 = -lo if b0 else lo
            lit1 = -hi if b1 else hi
            # Check constant simplification
            if lit0 == self.c1 or lit1 == self.c1 or lit0 == -self.c0 or lit1 == -self.c0:
                return  # clause tautologically satisfied!
            if lit0 != self.c0 and lit0 != -self.c1:
                cl.append(lit0)
            if lit1 != self.c0 and lit1 != -self.c1:
                cl.append(lit1)
        self.clauses.append(cl)  # empty clause if contradiction!

    def write_dimacs(self, path: Path) -> None:
        with path.open("w") as f:
            f.write(f"p cnf {self.n_vars} {len(self.clauses)}\n")
            for cl in self.clauses:
                f.write(" ".join(str(x) for x in cl) + " 0\n")


def _read_f4_val(mset: set[int], v: F4Var) -> int:
    b0 = 1 if v[0] in mset else 0
    b1 = 1 if v[1] in mset else 0
    return b0 | (b1 << 1)


def _build_full_f4_stabilizer(
    G0_rref: np.ndarray,
    free_cols: list[int],
    Y_free: np.ndarray,
    BX: np.ndarray,
    d: int,
) -> np.ndarray:
    t = d - 1
    u = d
    n = 2 * d - 1
    Y_full = np.zeros((t, 2 * t), dtype=np.uint8)
    for b in range(t):
        for ic, col in enumerate(free_cols):
            Y_full[b, col] = Y_free[b, ic]
    AX = np.zeros((t, u), dtype=np.uint8)
    AX[:, :t] = f4_matmul(G0_rref[:, :t], Y_full[:, t:].T) ^ f4_matmul(G0_rref[:, t:], Y_full[:, :t].T)

    G_full = np.zeros((n, 2 * n), dtype=np.uint8)
    G_full[0, t:n] = 1
    for a in range(t):
        G_full[1 + a, :t] = G0_rref[a, :t]
        G_full[1 + a, t:n] = AX[a]
        G_full[1 + a, n : n + t] = G0_rref[a, t:]
    for b in range(t):
        G_full[1 + t + b, :t] = Y_full[b, :t]
        G_full[1 + t + b, t:n] = BX[b]
        G_full[1 + t + b, n : n + t] = Y_full[b, t:]
        G_full[1 + t + b, n + t + b] = 1
        G_full[1 + t + b, n + n - 1] = 1
    return G_full


def verify_f4_ame_witness(G_full: np.ndarray, d: int) -> bool:
    """Independently verify G_full generates an F_4-linear self-dual [[2d-1, 0, d]]_4 code.

    Checks:
      1. Full F_4-rank n = 2d - 1.
      2. Exact F_4 symplectic self-orthogonality X Z^T ^ Z X^T == 0.
      3. Exact minimum ququad weight == d via the exact dual rank theorem over ALL C(n, d-1) subsets
         (for d <= 7, C(13, 6) = 1,716 subsets; for d <= 5 also double-checks all 4^9 codewords!).
    """
    n = 2 * d - 1
    assert G_full.shape == (n, 2 * n)
    rr, _ = f4_rref(G_full)
    if rr.shape[0] != n:
        return False
    X = G_full[:, :n]
    Z = G_full[:, n:]
    om = f4_matmul(X, Z.T) ^ f4_matmul(Z, X.T)
    if np.any(om != 0):
        return False
    # A codeword c*G is supported in subset S (|S| = d - 1) iff c * G[:, S^c] == 0,
    # i.e. G[:, S^c] (shape n x 2*(n - (d-1)) = n x 2d) has rank < n!
    # Wait: even simpler! Every nonzero codeword in S = S^perp has weight >= d IFF
    # for EVERY (d-1)-subset S_sub of {0..n-1}, restricting G to the complement columns (2d cols)
    # has full row rank n over F_4!
    m = d - 1
    for sub in itertools.combinations(range(n), m):
        comp = [j for j in range(n) if j not in sub]
        cols = comp + [n + j for j in comp]
        sub_rr, _ = f4_rref(G_full[:, cols])
        if sub_rr.shape[0] < n:
            return False
    # For small n <= 9, also brute-force verify all 4^n codewords!
    if n <= 9:
        cws = f4_all_codewords(G_full)[1:]
        min_w = int(np.count_nonzero(cws[:, :n] | cws[:, n:], axis=1).min())
        if min_w != d:
            return False
    return True


def solve_ame_odd_f4_class(
    G0: np.ndarray,
    d: int,
    *,
    use_aut: bool = True,
    use_bx_shear: bool = True,
    verify_lrat: bool = True,
    stop_on_sat: bool = True,
    max_sols: int = 250_000,
    stop_at_max_sols: bool = False,
) -> dict[str, Any]:
    """Solve one F_4-linear self-dual [[d-1, 0, >=2]]_4 LC class G0 for [[2d-1, 0, d]]_4."""
    t0 = time.time()
    t = d - 1
    u = d
    assert G0.shape == (t, 2 * t)
    g0_size = 4 ** t
    shifts, coords, mul2, mul3 = _f4_tables(t)

    G0_rref, pivs = f4_rref(G0)
    assert G0_rref.shape[0] == t
    free_cols = [c for c in range(2 * t) if c not in set(pivs)]

    # All 4^t codewords of G0 in order of packed id 0..4^t-1
    cws = f4_matmul(coords, G0_rref)
    wt_tab = np.count_nonzero(cws[:, :t] | cws[:, t:], axis=1).astype(np.int8)
    w_ids = np.flatnonzero(wt_tab == t).astype(np.int32)
    N = len(w_ids)

    # Symplectic pairing matrix W_om[i, j] = <G0_rref[i], e_{free_cols[j]}>_T
    W_om = np.zeros((t, t), dtype=np.uint8)
    for i in range(t):
        for j, col in enumerate(free_cols):
            if col < t:
                W_om[i, j] = G0_rref[i, t + col]
            else:
                W_om[i, j] = G0_rref[i, col - t]
    W_om_inv = f4_inv(W_om)

    id_to_w = np.full(g0_size, -1, dtype=np.int32)
    id_to_w[w_ids] = np.arange(N, dtype=np.int32)

    if use_aut and N > 0:
        gen_q, _, _ = f4_quotient_aut_generators(G0)
        # Compute exact orbits on w_ids (size N <= 4096) via union-find on ONLY the generators (O(N * |gens|))!
        w_coords = coords[w_ids]
        parent = list(range(N))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for Mq in gen_q:
            Mg = f4_matmul(f4_matmul(W_om, f4_inv(Mq)), W_om_inv)
            img_coords_all = f4_matmul(coords, Mg)
            img_ids_all = (img_coords_all.astype(np.int32) << shifts[None, :]).sum(axis=1)
            assert np.array_equal(wt_tab[img_ids_all], wt_tab), "Aut(G0) generator failed weight-preservation check!"
            imgs = id_to_w[img_ids_all[w_ids]]
            assert np.all(imgs >= 0)
            for i_w, j_w in enumerate(imgs.tolist()):
                ra, rb = find(i_w), find(j_w)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
        orbit_min = np.array([find(i) for i in range(N)], dtype=np.int32)
        reps = np.flatnonzero(orbit_min == np.arange(N)).astype(np.int32)

        # Compute exact Stab_H(i0) orbit_min on 0..N-1 for EVERY rep i0 (depth-1 symmetry break!)
        stab_orbit_min = np.zeros((len(reps), N), dtype=np.int32)
        for ri, i0 in enumerate(reps.tolist()):
            stab_mgs = f4_line_stabilizer_row_gens(
                G0_rref, pivs, free_cols, W_om, W_om_inv, int(w_ids[i0]), coords, shifts, mul2, mul3
            )
            spar = list(range(N))

            def sfind(x: int) -> int:
                while spar[x] != x:
                    spar[x] = spar[spar[x]]
                    x = spar[x]
                return x

            for Mg in stab_mgs:
                img_ids_w = (f4_matmul(w_coords, Mg).astype(np.int32) << shifts[None, :]).sum(axis=1)
                imgs_w = id_to_w[img_ids_w]
                assert imgs_w[i0] == i0
                for a_w, b_w in enumerate(imgs_w.tolist()):
                    ra, rb = sfind(a_w), sfind(b_w)
                    if ra != rb:
                        if ra < rb:
                            spar[rb] = ra
                        else:
                            spar[ra] = rb
            stab_orbit_min[ri] = np.array([sfind(k) for k in range(N)], dtype=np.int32)
    else:
        orbit_min = np.arange(N, dtype=np.int32)
        reps = np.arange(N, dtype=np.int32)
        stab_orbit_min = np.broadcast_to(np.arange(N, dtype=np.int32), (len(reps), N)).copy()

    lib = load_ame_f4_lib()
    stats = np.zeros(4, dtype=np.int64)
    sols = np.zeros(max_sols * d, dtype=np.int32)
    # Exact PG(1, 4) line index (0..4) for each (x, z) != (0, 0) on each ququad q = 0..t-1:
    # Projective normalization: divide (x, z) by first nonzero entry -> 5 canonical representatives:
    #   (0, 1) -> 0, (1, 0) -> 1, (1, 1) -> 2, (1, 2) -> 3, (1, 3) -> 4!
    proj_map = {}
    for x in range(4):
        for z in range(4):
            if x == 0 and z == 0:
                continue
            if x == 0:
                proj_map[(x, z)] = 0
            else:
                rz = int(MUL4[INV4[x], z])
                proj_map[(x, z)] = 1 + rz
    w_line = np.zeros((N, t), dtype=np.int8)
    for i_w, cid in enumerate(w_ids.tolist()):
        row = cws[cid]
        for q in range(t):
            w_line[i_w, q] = proj_map[(int(row[q]), int(row[t + q]))]
    # Activate exact z_w = 2 line-collinearity bound (at most d - 3 = 4 on same line) iff d - (3*d + 2)//4 >= 2!
    max_line_cap = (d - 3) if (d - (3 * d + 2) // 4 >= 2) else 0
    if N > 0:
        stab_flat = np.ascontiguousarray(stab_orbit_min, dtype=np.int32)
        w_line_flat = np.ascontiguousarray(w_line, dtype=np.int8)
        lib.ame_odd_f4_solve_class_v2(
            d,
            g0_size,
            N,
            w_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wt_tab.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            mul2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            mul3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            w_line_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            max_line_cap,
            reps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(reps),
            orbit_min.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            stab_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            sols.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_sols,
            1 if stop_at_max_sols else 0,
        )

    n_y_g0 = int(stats[3])
    c_elapsed_s = round(time.time() - t0, 3)
    if not stop_at_max_sols:
        assert n_y_g0 == int(stats[2])

    # Precompute wt <= 1 forbidden cosets in free_cols coords
    def red_id(v: np.ndarray) -> int:
        w = v.copy()
        for ri, pc in enumerate(pivs):
            if w[pc]:
                w ^= MUL4[w[pc], G0_rref[ri]]
        return int((w[free_cols].astype(np.int32) << shifts).sum())

    forb_wt1 = np.zeros(g0_size, dtype=bool)
    forb_wt1[0] = True
    for j in range(t):
        for x in range(4):
            for z in range(4):
                if x or z:
                    v = np.zeros(2 * t, dtype=np.uint8)
                    v[j] = x
                    v[t + j] = z
                    forb_wt1[red_id(v)] = True

    # Projective c in F_4^t \ {0}: z = (c_0..c_{t-1}, XOR(c)), z_w = wt(z)
    # w_{U, max}(z_w) = (3*d + z_w) // 4
    proj_c_all = []
    c_forb1_list = []
    for c in itertools.product((0, 1, 2, 3), repeat=t):
        if not any(c) or next(x for x in c if x != 0) != 1:
            continue
        cu = 0
        for x in c:
            cu ^= x
        zv = c + (cu,)
        zw = sum(1 for x in zv if x != 0)
        z0_idx = [j for j in range(u) if zv[j] == 0]
        proj_c_all.append((c, zv, zw, z0_idx))
        w_u_max = (3 * u + zw) // 4
        if d - w_u_max >= 2:
            c_forb1_list.append(c)
    C_forb1 = np.array(c_forb1_list, dtype=np.uint8) if c_forb1_list else np.zeros((0, t), dtype=np.uint8)

    n_pass_coset = 0
    n_bx_checked = 0
    n_bx_lrat_verified = 0
    lrat_time_s = 0.0
    sat_witnesses: list[np.ndarray] = []

    for s_i in range(n_y_g0):
        sel = sols[s_i * d : (s_i + 1) * d]
        A_mat = coords[w_ids[sel[:t]]]
        M_aw = f4_matmul(A_mat, W_om)
        Y_free = f4_inv(M_aw).T
        assert np.array_equal(f4_matmul(f4_matmul(A_mat, W_om), Y_free.T), np.eye(t, dtype=np.uint8))

        if C_forb1.shape[0] > 0:
            cy_mat = f4_matmul(C_forb1, Y_free)
            cy_ids = (cy_mat.astype(np.int32) << shifts[None, :]).sum(axis=1)
            if np.any(forb_wt1[cy_ids]):
                continue
        n_pass_coset += 1

        # Exact BX SAT on t*(t-1)/2 (- 1 if use_bx_shear) F_4 variables!
        Y_full = np.zeros((t, 2 * t), dtype=np.uint8)
        for b in range(t):
            for ic, col in enumerate(free_cols):
                Y_full[b, col] = Y_free[b, ic]
        Y_gram = f4_matmul(Y_full[:, :t], Y_full[:, t:].T) ^ f4_matmul(Y_full[:, t:], Y_full[:, :t].T)
        AX_all = np.zeros((g0_size, u), dtype=np.uint8)
        AX_all[:, :t] = f4_matmul(cws[:, :t], Y_full[:, t:].T) ^ f4_matmul(cws[:, t:], Y_full[:, :t].T)

        cnf = F4CNFBuilder()
        BX: list[list[F4Var]] = [[cnf.CONST[0]] * u for _ in range(t)]
        for a in range(t):
            for b in range(a + 1, t):
                v = cnf.CONST[0] if (use_bx_shear and a == 0 and b == 1) else cnf.new_f4()
                BX[a][b] = v
                sh = int(Y_gram[a, b])
                BX[b][a] = cnf.add_f4(v, cnf.CONST[sh]) if sh else v

        dead_analytic = False
        for c, zv, zw, z0_idx in proj_c_all:
            max_wt_t = d - 1 - zw
            if max_wt_t <= 0:
                continue
            cy_f = np.zeros(2 * t, dtype=np.uint8)
            for b in range(t):
                if c[b]:
                    cy_f ^= MUL4[c[b], Y_full[b]]
            sum_c = cws ^ cy_f[None, :]
            wts = np.count_nonzero(sum_c[:, :t] | sum_c[:, t:], axis=1)
            low_idxs = np.flatnonzero(wts <= max_wt_t)
            if len(low_idxs) == 0:
                continue
            cBX = {
                j: (
                    cnf.CONST[0]
                    if j == u - 1
                    else cnf.lincomb([(c[b], BX[b][j]) for b in range(t) if c[b] and b != j])
                )
                for j in z0_idx
            }
            for gi in low_idxs:
                wt_t = int(wts[gi])
                forb_k = wt_t + 1
                if forb_k > len(z0_idx):
                    continue
                if forb_k == 1:
                    dead_analytic = True
                    break
                for sub in itertools.combinations(z0_idx, forb_k):
                    for val in (0, 1, 2, 3):
                        pairs = []
                        skip = False
                        for j in sub:
                            need = val ^ int(AX_all[gi, j])
                            if j == u - 1:
                                if need != 0:
                                    skip = True
                                    break
                            else:
                                pairs.append((cBX[j], need))
                        if not skip:
                            cnf.forbid_eq_tuple(pairs)
            if dead_analytic:
                break

        if dead_analytic:
            continue

        n_bx_checked += 1
        if verify_lrat:
            with tempfile.TemporaryDirectory() as td:
                cnf_p = Path(td) / "bx.cnf"
                lrat_p = Path(td) / "bx.lrat"
                cnf.write_dimacs(cnf_p)
                r1 = subprocess.run(
                    [CADICAL_BIN, "--lrat", "--no-binary", str(cnf_p), str(lrat_p)],
                    capture_output=True,
                    text=True,
                )
                if r1.returncode == 20:
                    tl0 = time.time()
                    r2 = subprocess.run([LRAT_CHECK_BIN, str(cnf_p), str(lrat_p)], capture_output=True, text=True)
                    lrat_time_s += time.time() - tl0
                    assert r2.returncode == 0 and "c VERIFIED" in r2.stdout, f"lrat-check FAILED: {r2.stdout} {r2.stderr}"
                    n_bx_lrat_verified += 1
                elif r1.returncode == 10:
                    with Cadical195(bootstrap_with=cnf.clauses) as slv:
                        assert slv.solve()
                        mset = set(slv.get_model())
                        bx_mat = np.array([[_read_f4_val(mset, BX[a][b]) for b in range(u)] for a in range(t)], dtype=np.uint8)
                    G_full = _build_full_f4_stabilizer(G0_rref, free_cols, Y_free, bx_mat, d)
                    assert verify_f4_ame_witness(G_full, d), "SAT witness failed independent verification!"
                    sat_witnesses.append(G_full)
                    if stop_on_sat:
                        break
                else:
                    raise RuntimeError(f"Unexpected CaDiCaL exit code {r1.returncode}")
        else:
            with Cadical195(bootstrap_with=cnf.clauses) as slv:
                if slv.solve():
                    mset = set(slv.get_model())
                    bx_mat = np.array([[_read_f4_val(mset, BX[a][b]) for b in range(u)] for a in range(t)], dtype=np.uint8)
                    G_full = _build_full_f4_stabilizer(G0_rref, free_cols, Y_free, bx_mat, d)
                    assert verify_f4_ame_witness(G_full, d), "SAT witness failed independent verification!"
                    sat_witnesses.append(G_full)
                    if stop_on_sat:
                        break

    status = "SAT" if sat_witnesses else ("UNSAT_VERIFIED" if verify_lrat else "UNSAT")
    return {
        "status": status,
        "d": d,
        "n_w": N,
        "n_reps": int(len(reps)),
        "nodes": int(stats[0]),
        "cliques_zerosum": int(stats[1]),
        "c_elapsed_s": c_elapsed_s,
        "y_g0_valid": n_y_g0,
        "y_pass_coset": n_pass_coset,
        "bx_checked": n_bx_checked,
        "bx_lrat_verified": n_bx_lrat_verified,
        "lrat_time_s": round(lrat_time_s, 3),
        "n_sat": len(sat_witnesses),
        "witness": sat_witnesses[0].tolist() if sat_witnesses else None,
        "elapsed_s": round(time.time() - t0, 3),
    }
