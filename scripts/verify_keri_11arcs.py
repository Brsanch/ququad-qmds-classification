"""Locate the arc of C_11 among the complete 11-arcs of PG(3, 16) in Keri's classification.

G. Keri, "Types of superregular matrices and the number of n-arcs and complete n-arcs in
PG(r, q)", J. Combin. Des. 14 (2006) 363-390, lists three complete 11-arcs in PG(3, 16) up to
PGammaL(4, 16).  The representatives below are transcribed from the companion matrix list
"16q4x7.txt" (A-list) linked from Keri's online table "Number of n-arcs and complete n-arcs in
PG(3,16)" (http://www.sztaki.hu/~keri/n-arcs/, archived copy consulted 2026-11-27).  Each is a
3 x 6 block; the full 4 x 7 superregular matrix has an all-ones first row and first column.
Entries are integers sum_b c_b 2^b for sum_b c_b a^b in F_16 = F_2[a]/(a^4 + a + 1), the same
encoding as the paper.

For each of the three arcs this script computes, with its own field arithmetic:
  - that [I_4 | A] is MDS (all 330 four-column minors nonzero),
  - the Schur-square dimension,
  - the dimension of the space of Hermitian weight vectors w in F_4^11 with G diag(w) G^dagger = 0,
  - the order of the stabilizer of the arc in PGammaL(4, 16),
  - all collineations onto the arc of C_11 (Theorem 1 of the paper).
Result: the second arc is the arc of C_11; the other two have Schur-square dimension 8 and admit
only the zero weight vector.

Run:  python3 scripts/verify_keri_11arcs.py      (pure Python, no dependencies, about 15 s)
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

KERI_COMPLETE_11_ARCS = [
    [[2, 3, 4, 5, 6, 7], [3, 2, 10, 11, 9, 15], [14, 12, 11, 4, 13, 2]],
    [[2, 3, 4, 5, 6, 7], [3, 5, 8, 13, 4, 6], [6, 7, 10, 14, 13, 5]],
    [[2, 3, 4, 5, 6, 7], [4, 10, 12, 6, 14, 3], [11, 8, 15, 3, 10, 14]],
]

A11 = [
    [1, 1, 1, 1, 1, 1, 1],
    [1, 2, 8, 15, 3, 14, 9],
    [1, 8, 15, 2, 14, 9, 3],
    [1, 15, 2, 8, 9, 3, 14],
]

# F_16 = F_2[a]/(a^4 + a + 1)
EXP = [0] * 30
LOG = [0] * 16
_x = 1
for _i in range(15):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 16:
        _x ^= 0b10011
for _i in range(15, 30):
    EXP[_i] = EXP[_i - 15]
OMEGA = EXP[5]


def mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else EXP[LOG[a] + LOG[b]]


def inv(a: int) -> int:
    return EXP[(15 - LOG[a]) % 15]


def frob(a: int, t: int) -> int:
    """a -> a^(2^t)."""
    return 0 if a == 0 else EXP[((1 << t) * LOG[a]) % 15]


def conj(a: int) -> int:
    return frob(a, 2)


def rank(rows: list[list[int]], ncols: int) -> int:
    m = [r[:] for r in rows]
    rk = 0
    for c in range(ncols):
        p = next((i for i in range(rk, len(m)) if m[i][c]), None)
        if p is None:
            continue
        m[rk], m[p] = m[p], m[rk]
        iv = inv(m[rk][c])
        m[rk] = [mul(iv, v) for v in m[rk]]
        for i in range(len(m)):
            if i != rk and m[i][c]:
                f = m[i][c]
                m[i] = [x ^ mul(f, y) for x, y in zip(m[i], m[rk])]
        rk += 1
    return rk


def systematic(a_rows: list[list[int]]) -> list[list[int]]:
    return [[1 if i == j else 0 for j in range(4)] + a_rows[i] for i in range(4)]


def keri_generator(block: list[list[int]]) -> list[list[int]]:
    return systematic([[1] * 7] + [[1] + row for row in block])


def is_mds(g: list[list[int]]) -> bool:
    return all(rank([[g[r][c] for c in cs] for r in range(4)], 4) == 4 for cs in itertools.combinations(range(11), 4))


def schur_dim(g: list[list[int]]) -> int:
    prods = [[mul(g[a][j], g[b][j]) for j in range(11)] for a in range(4) for b in range(a, 4)]
    return rank(prods, 11)


def hermitian_weight_dim_f4(g: list[list[int]]) -> int:
    """F_4-dimension of {w in F_4^11 : G diag(w) G^dagger = 0}, by F_2-linear algebra on w = x + omega*y."""
    eqs = []
    for a in range(4):
        for b in range(a, 4):
            for bit in range(4):
                row = 0
                for j in range(11):
                    t = mul(g[a][j], conj(g[b][j]))
                    if (t >> bit) & 1:
                        row |= 1 << (2 * j)
                    if (mul(t, OMEGA) >> bit) & 1:
                        row |= 1 << (2 * j + 1)
                eqs.append(row)
    r = 0
    for bit in range(22):
        p = next((i for i in range(r, len(eqs)) if (eqs[i] >> bit) & 1), None)
        if p is None:
            continue
        eqs[r], eqs[p] = eqs[p], eqs[r]
        for i in range(len(eqs)):
            if i != r and (eqs[i] >> bit) & 1:
                eqs[i] ^= eqs[r]
        r += 1
    nullity_f2 = 22 - r
    assert nullity_f2 % 2 == 0
    return nullity_f2 // 2


def normalize(v: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    lead = next(t for t in v if t)
    iv = inv(lead)
    return tuple(mul(iv, t) for t in v)


def columns(g: list[list[int]]) -> list[tuple[int, ...]]:
    return [tuple(g[r][j] for r in range(4)) for j in range(11)]


def _solve4(m: list[list[int]], b: list[int]) -> list[int] | None:
    a = [m[i][:] + [b[i]] for i in range(4)]
    for c in range(4):
        p = next((i for i in range(c, 4) if a[i][c]), None)
        if p is None:
            return None
        a[c], a[p] = a[p], a[c]
        iv = inv(a[c][c])
        a[c] = [mul(iv, v) for v in a[c]]
        for i in range(4):
            if i != c and a[i][c]:
                f = a[i][c]
                a[i] = [x ^ mul(f, y) for x, y in zip(a[i], a[c])]
    return [a[i][4] for i in range(4)]


def frame_map(dst_cols: list[tuple[int, ...]], img: tuple[int, ...]) -> list[list[int]] | None:
    """The projectivity sending the standard frame e_1..e_4, (1,1,1,1) to dst_cols[img[0..4]], if it exists."""
    c = [dst_cols[i] for i in img]
    lam = _solve4([[c[i][r] for i in range(4)] for r in range(4)], list(c[4]))
    if lam is None or not all(lam):
        return None
    return [[mul(lam[i], c[i][r]) for i in range(4)] for r in range(4)]


def apply_collineation(mat: list[list[int]], t: int, v: tuple[int, ...]) -> tuple[int, ...]:
    w = [frob(x, t) for x in v]
    out = []
    for r in range(4):
        s = 0
        for i in range(4):
            s ^= mul(mat[r][i], w[i])
        out.append(s)
    return normalize(out)


def collineations(g_src: list[list[int]], g_dst: list[list[int]]) -> list[tuple[int, tuple[int, ...]]]:
    """All (Frobenius power t, image indices of the frame) giving a collineation of the source arc onto the target arc.

    The first five columns of a systematic generator with an all-ones parity column are the standard
    frame, which every power of Frobenius fixes pointwise.
    """
    src, dst = columns(g_src), columns(g_dst)
    assert [normalize(c) for c in src[:5]] == [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 1, 1, 1)]
    dset = {normalize(c) for c in dst}
    found = []
    for t in range(4):
        for img in itertools.permutations(range(11), 5):
            mat = frame_map(dst, img)
            if mat is None:
                continue
            if all(apply_collineation(mat, t, src[j]) in dset for j in range(5, 11)):
                found.append((t, img))
    return found


def main() -> None:
    g11 = systematic(A11)
    out = {"source": "Keri, J. Combin. Des. 14 (2006) 363-390; online matrix list 16q4x7.txt (A-list)", "arcs": []}
    for k, block in enumerate(KERI_COMPLETE_11_ARCS, start=1):
        g = keri_generator(block)
        to_c11 = collineations(g, g11)
        rec = {
            "index": k,
            "block": block,
            "mds": is_mds(g),
            "schur_square_dim": schur_dim(g),
            "hermitian_weight_dim_f4": hermitian_weight_dim_f4(g),
            "stabilizer_order_pgammal": len(collineations(g, g)),
            "collineations_onto_c11": len(to_c11),
            "first_collineation_onto_c11": {"frobenius_power": to_c11[0][0], "frame_image": list(to_c11[0][1])} if to_c11 else None,
        }
        out["arcs"].append(rec)
        print(
            f"Keri complete 11-arc #{k}: MDS={rec['mds']}  Schur-square dim={rec['schur_square_dim']}  "
            f"Hermitian weight dim over F_4={rec['hermitian_weight_dim_f4']}  |Stab|={rec['stabilizer_order_pgammal']}  "
            f"collineations onto C_11={rec['collineations_onto_c11']}",
            flush=True,
        )
    matches = [r["index"] for r in out["arcs"] if r["collineations_onto_c11"] > 0]
    out["c11_is_keri_arc"] = matches
    assert matches == [2], matches
    assert [r["schur_square_dim"] for r in out["arcs"]] == [8, 10, 8]
    assert [r["hermitian_weight_dim_f4"] for r in out["arcs"]] == [0, 1, 0]
    Path("results/verify_keri_11arcs.json").write_text(json.dumps(out, indent=2))
    print("The arc of C_11 is Keri's complete 11-arc #2; wrote results/verify_keri_11arcs.json")


if __name__ == "__main__":
    main()
