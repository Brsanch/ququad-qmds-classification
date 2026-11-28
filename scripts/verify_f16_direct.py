"""Standalone zero-dependency pure-Python verifier for the F_16-linear results:
  1. Direct brute-force nonexistence of F_16-linear [[10, 2, 5]]_4 (m = 6, k = 4)
     across all four canonical Row-0 cases, validated on the satisfiable control
     [[9, 1, 5]]_4 (m = 5, k = 4).
  2. Direct 3-dimensional Hermitian nullspace enumeration proving no fifth row
     extends G_11 = [I_4 | A_11] to a Hermitian self-orthogonal [12, 5, 8]_16 MDS
     code (all 4,096 nullspace vectors -> 2,625 full-weight -> 695 norm-1 -> 0
     passing order-2 MDS minors), validated on [[9, 1, 5]]_4 -> AME(10, 4).
  3. Exact orbit-counting arithmetic check for Hermitian-isometric uniqueness of
     G_11 from the six canonical m = 7 counts (16, 84, 240, 960, 28, 480):
     sum(mult * N') = 4,435,200 = 11! * 4 / 36.

Requires only the Python 3 standard library (no NumPy, no C compiler, no SAT solver).
"""

from __future__ import annotations

import itertools
import time
from math import factorial

# GF(16) = F_2[a] / (a^4 + a + 1), integer encoding sum c_i 2^i.
EXP = [0] * 30
LOG = [0] * 16
_x = 1
for _i in range(15):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 16:
        _x ^= 0x13
for _i in range(15, 30):
    EXP[_i] = EXP[_i - 15]

MUL = [[0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]] for b in range(16)] for a in range(16)]
CONJ = [0] + [EXP[(4 * LOG[a]) % 15] for a in range(1, 16)]
NORM = [MUL[a][CONJ[a]] for a in range(16)]
INV = [0] + [EXP[(15 - LOG[a]) % 15] for a in range(1, 16)]
U5_FIX = [0] * 16
for _x in range(1, 16):
    for _a in range(1, 16):
        if NORM[_a] == 1 and MUL[_a][_x] in (1, 2, 4):
            U5_FIX[_x] = _a
            break

A11 = [
    [1, 1, 1, 1, 1, 1, 1],
    [1, 2, 8, 15, 3, 14, 9],
    [1, 8, 15, 2, 14, 9, 3],
    [1, 15, 2, 8, 9, 3, 14],
]


def det3(a: tuple[int, ...], b: tuple[int, ...], c: tuple[int, ...], i: int, j: int, k: int) -> int:
    return (
        MUL[a[i]][MUL[b[j]][c[k]] ^ MUL[b[k]][c[j]]]
        ^ MUL[a[j]][MUL[b[i]][c[k]] ^ MUL[b[k]][c[i]]]
        ^ MUL[a[k]][MUL[b[i]][c[j]] ^ MUL[b[j]][c[i]]]
    )


def det4(w: tuple[int, ...], x: tuple[int, ...], y: tuple[int, ...], z: tuple[int, ...], i: int, j: int, k: int, l: int) -> int:
    return (
        MUL[w[i]][det3(x, y, z, j, k, l)]
        ^ MUL[w[j]][det3(x, y, z, i, k, l)]
        ^ MUL[w[k]][det3(x, y, z, i, j, l)]
        ^ MUL[w[l]][det3(x, y, z, i, j, k)]
    )


def canonical_r0_cases(m: int) -> list[tuple[int, ...]]:
    """All canonical Row-0 tuples in {1, 2, 4}^m with norm sum 1 modulo Sym_m and Frobenius."""
    cases = []
    for n1 in range(m + 1):
        for n2 in range(m - n1 + 1):
            n4 = m - n1 - n2
            if n2 < n4:
                continue  # Frobenius swaps 2 <-> 4
            ns = (1 if (n1 & 1) else 0) ^ (6 if (n2 & 1) else 0) ^ (7 if (n4 & 1) else 0)
            if ns == 1:
                cases.append((1,) * n1 + (2,) * n2 + (4,) * n4)
    return cases


def stab_perms(r0: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Block-preserving permutations in Stab_{Sym_m}(r0)."""
    blocks = []
    i = 0
    while i < len(r0):
        j = i
        while j < len(r0) and r0[j] == r0[i]:
            j += 1
        blocks.append(list(range(i, j)))
        i = j
    out = []
    for prod in itertools.product(*(itertools.permutations(b) for b in blocks)):
        p = []
        for seg in prod:
            p.extend(seg)
        out.append(tuple(p))
    return out


def enum_rows(r0: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Enumerate all Row-1 candidates a in (F_16^*)^m with a[0] in {1,2,4}, norm sum 1, <r0,a>_H=0, distinct a_j/r0_j."""
    m = len(r0)
    r0i = [INV[v] for v in r0]
    nr0 = [NORM[v] for v in r0]
    rows: list[tuple[int, ...]] = []
    cur = [0] * m

    def rec(d: int, used: int, ha: int, na: int) -> None:
        if d == m - 1:
            vl = CONJ[MUL[ha][r0i[m - 1]]]
            if not vl:
                return
            ul = MUL[vl][r0i[m - 1]]
            if used & (1 << ul):
                return
            if (na ^ NORM[vl]) != 1:
                return
            cur[m - 1] = vl
            rows.append(tuple(cur))
            return
        if d == 0:
            for v0 in (1, 2, 4):
                u0 = MUL[v0][r0i[0]]
                cur[0] = v0
                rec(1, 1 << u0, MUL[r0[0]][CONJ[v0]], NORM[v0])
            return
        r0d = r0[d]
        nr0d = nr0[d]
        for u in range(1, 16):
            if used & (1 << u):
                continue
            vj = MUL[u][r0d]
            cur[d] = vj
            rec(d + 1, used | (1 << u), ha ^ MUL[nr0d][CONJ[u]], na ^ NORM[vj])

    rec(0, 0, 0, 0)
    return rows


def is_canonical_row(row: tuple[int, ...], perms: list[tuple[int, ...]]) -> bool:
    for p in perms:
        al = U5_FIX[row[p[0]]]
        for j, pj in enumerate(p):
            im = MUL[al][row[pj]]
            if im < row[j]:
                return False
            if im > row[j]:
                break
    return True


def solve_f16_k4_case(r0: tuple[int, ...], stop_first: bool = False) -> tuple[int, int, int, list[list[int]] | None]:
    """Exhaustive pure-Python solver for systematic Hermitian [4+m, 4, m+1]_16 MDS codes."""
    m = len(r0)
    rows = enum_rows(r0)
    perms = stab_perms(r0)
    can_idx = [i for i, r in enumerate(rows) if is_canonical_row(r, perms)]
    # Precompute conjugate rows and inverse rows for fast pairwise compatibility
    crows = [tuple(CONJ[v] for v in r) for r in rows]
    irows = [tuple(INV[v] for v in r) for r in rows]
    triples = list(itertools.combinations(range(m), 3))
    quads = list(itertools.combinations(range(m), 4))

    def pair_ok(ia: int, ib: int) -> bool:
        va = rows[ia]
        cb = crows[ib]
        ip = 0
        for j in range(m):
            ip ^= MUL[va[j]][cb[j]]
        if ip:
            return False
        vb = rows[ib]
        iva = irows[ia]
        seen = 0
        for j in range(m):
            q = MUL[vb[j]][iva[j]]
            bit = 1 << q
            if seen & bit:
                return False
            seen |= bit
        for i, j, k in triples:
            if not det3(r0, va, vb, i, j, k):
                return False
        return True

    # Group rows by their Hermitian inner product bucket? Direct check is already < 1s for m=6.
    n_sols = 0
    witness = None
    for ia in can_idx:
        va = rows[ia]
        # Fast filter by Hermitian inner product <va, vb> == 0 using precomputed lookup per column
        ht = [[MUL[va[j]][CONJ[v]] for v in range(16)] for j in range(m)]
        nbrs = []
        if m == 6:
            h0, h1, h2, h3, h4, h5 = ht
            for ib, vb in enumerate(rows):
                if ib == ia:
                    continue
                if h0[vb[0]] ^ h1[vb[1]] ^ h2[vb[2]] ^ h3[vb[3]] ^ h4[vb[4]] ^ h5[vb[5]]:
                    continue
                if pair_ok(ia, ib):
                    nbrs.append(ib)
        else:
            for ib, vb in enumerate(rows):
                if ib == ia:
                    continue
                ip = 0
                for j in range(m):
                    ip ^= ht[j][vb[j]]
                if ip:
                    continue
                if pair_ok(ia, ib):
                    nbrs.append(ib)
        deg = len(nbrs)
        for p1 in range(deg):
            ib = nbrs[p1]
            vb = rows[ib]
            for p2 in range(p1 + 1, deg):
                ic = nbrs[p2]
                if not pair_ok(ib, ic):
                    continue
                vc = rows[ic]
                if any(not det3(va, vb, vc, i, j, k) for i, j, k in triples):
                    continue
                if any(not det4(r0, va, vb, vc, i, j, k, l) for i, j, k, l in quads):
                    continue
                n_sols += 1
                if witness is None:
                    witness = [list(r0), list(va), list(vb), list(vc)]
                if stop_first:
                    return len(rows), len(can_idx), n_sols, witness
    return len(rows), len(can_idx), n_sols, witness


def verify_nullspace_5th_row(A: list[list[int]]) -> dict[str, int]:
    """Enumerate the entire Hermitian nullspace {a in F_16^m : A * conj(a) = 0} and test 5th-row MDS extension."""
    k = len(A)
    m = len(A[0])
    # Reduced row echelon form of A over GF(16)
    M = [row[:] for row in A]
    piv = []
    rk = 0
    for c in range(m):
        p = next((i for i in range(rk, k) if M[i][c]), None)
        if p is None:
            continue
        M[rk], M[p] = M[p], M[rk]
        iv = INV[M[rk][c]]
        M[rk] = [MUL[iv][v] for v in M[rk]]
        for i in range(k):
            if i != rk and M[i][c]:
                f = M[i][c]
                M[i] = [M[i][j] ^ MUL[f][M[rk][j]] for j in range(m)]
        piv.append(c)
        rk += 1
    free = [c for c in range(m) if c not in piv]
    n_orth = n_full = n_norm1 = n_ord2 = n_full_mds = 0
    for vals in itertools.product(range(16), repeat=len(free)):
        b = [0] * m
        for c, v in zip(free, vals):
            b[c] = v
        for i, pc in enumerate(piv):
            s = 0
            for c, v in zip(free, vals):
                s ^= MUL[M[i][c]][v]
            b[pc] = s
        n_orth += 1
        if not all(b):
            continue
        a = [CONJ[v] for v in b]
        n_full += 1
        ns = 0
        for v in a:
            ns ^= NORM[v]
        if ns == 1:
            n_norm1 += 1
        # Check order-2 MDS minors against all k rows of A
        ok2 = True
        for r in range(k):
            seen = 0
            for j in range(m):
                q = MUL[a[j]][INV[A[r][j]]]
                bit = 1 << q
                if seen & bit:
                    ok2 = False
                    break
                seen |= bit
            if not ok2:
                break
        if ok2:
            n_ord2 += 1
            if ns == 1:
                # Verify all (k+1)x(k+1) submatrices of [I_{k+1} | A; a] have full rank
                G = [[1 if c == r else 0 for c in range(k + 1)] + (A[r] if r < k else a) for r in range(k + 1)]
                ok_full = True
                for cols in itertools.combinations(range(k + 1 + m), k + 1):
                    sub = [[G[r][c] for c in cols] for r in range(k + 1)]
                    rsub = 0
                    for c in range(k + 1):
                        p = next((i for i in range(rsub, k + 1) if sub[i][c]), None)
                        if p is None:
                            ok_full = False
                            break
                        sub[rsub], sub[p] = sub[p], sub[rsub]
                        iv = INV[sub[rsub][c]]
                        for i in range(rsub + 1, k + 1):
                            if sub[i][c]:
                                f = MUL[sub[i][c]][iv]
                                for j in range(c, k + 1):
                                    sub[i][j] ^= MUL[f][sub[rsub][j]]
                        rsub += 1
                    if not ok_full:
                        break
                if ok_full:
                    n_full_mds += 1
    return {
        "nullspace_dim": len(free),
        "n_orth": n_orth,
        "n_full_weight": n_full,
        "n_norm1": n_norm1,
        "n_pass_order2": n_ord2,
        "n_full_mds_norm1": n_full_mds,
    }


def verify_orbit_counting_uniqueness() -> int:
    """Verify sum(mult * N') == 11! * 4 / 36 = 4,435,200 from the six canonical m = 7 counts."""
    counts = [
        ((7, 0, 0), 16),
        ((5, 2, 0), 84),
        ((3, 4, 0), 240),
        ((3, 2, 2), 960),
        ((1, 6, 0), 28),
        ((1, 4, 2), 480),
    ]
    assert sum(c for _, c in counts) == 1808
    total = 0
    for (n1, n2, n4), n_can in counts:
        stab = factorial(n1) * factorial(n2) * factorial(n4)
        frob_mult = 1 if n2 == n4 else 2
        mult = (factorial(7) // stab) * frob_mult
        assert (n_can * stab) % 3 == 0
        n_prime = (n_can * stab) // 3
        total += mult * n_prime
    expected = factorial(11) * 4 // 36
    assert total == expected == 4435200
    return total


def main() -> None:
    t0 = time.time()
    print("1. Positive control: F_16-linear [[9, 1, 5]]_4 (m = 5, k = 4)")
    wit_m5 = None
    for r0 in canonical_r0_cases(5):
        nr, nc, ns, w = solve_f16_k4_case(r0, stop_first=True)
        assert ns >= 1 and w is not None, f"Control failed on {r0}"
        if wit_m5 is None:
            wit_m5 = w
        print(f"   r0={r0}: rows={nr}, canon={nc}, first_sol_found=True")

    print("\n2. Positive control: 5th-row Hermitian nullspace of [[9, 1, 5]]_4 -> AME(10, 4)")
    assert wit_m5 is not None
    c5 = verify_nullspace_5th_row(wit_m5)
    assert c5["n_full_mds_norm1"] == 5, f"Unexpected AME(10,4) lift count: {c5}"
    print(f"   {c5}")

    print("\n3. Target: F_16-linear [[10, 2, 5]]_4 (m = 6, k = 4) exhaustive brute-force")
    for r0 in canonical_r0_cases(6):
        t1 = time.time()
        nr, nc, ns, _ = solve_f16_k4_case(r0, stop_first=False)
        assert ns == 0, f"Unexpected solution on {r0}"
        print(f"   r0={r0}: rows={nr}, canon={nc}, sols={ns} ({time.time() - t1:.2f}s)")

    print("\n4. Target: G_11 3-dimensional Hermitian nullspace (no 5th-row extension to [[12, 2, 6]]_4)")
    g5 = verify_nullspace_5th_row(A11)
    assert g5 == {
        "nullspace_dim": 3,
        "n_orth": 4096,
        "n_full_weight": 2625,
        "n_norm1": 695,
        "n_pass_order2": 0,
        "n_full_mds_norm1": 0,
    }, f"Unexpected G_11 nullspace stats: {g5}"
    print(f"   {g5}")

    print("\n5. Target: Orbit-counting identity for Hermitian-isometric uniqueness of G_11")
    tot = verify_orbit_counting_uniqueness()
    print(f"   sum(mult * N') = {tot:,} == 11! * 4 / 36")

    print(f"\nALL DIRECT F_16 CHECKS PASSED in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
