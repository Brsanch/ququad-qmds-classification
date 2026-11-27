"""100% Direct End-to-End Algebraic SAT + CaDiCaL 3.1.0 --lrat + lrat-check Certifier
for F_16-linear Hermitian Self-Orthogonal [k+m, k, m+1]_16 MDS Codes!

ZERO pre-filtering, ZERO C candidate enumeration, ZERO compatibility-graph abstraction:
Every entry u[r][j] = A[r][j] / r0[j] in F_16* (1 <= r < k, 0 <= j < m) is encoded directly
as algebraic variables inside a single DIMACS CNF using:
  1. Cyclic-group CRT decomposition F_16* ~= Z_3 x Z_5:
       x <-> (e3(x) in {0,1,2}, e5(x) in {0,1,2,3,4}) <-> oh[1..15] <-> bits[0..3].
     Multiplication, division, conjugation, and Hermitian norms compile to tiny 3-clauses
     with 1-step unit propagation in all 3 directions!
  2. Exact Hermitian self-orthogonality directly on u[r][j]:
       - Norm(A[r]) == 1  <=>  2 parity XOR chains directly on e3(u[r][j])!
       - <r0, A[r]> == 0  <=>  4 parity XOR trees on Norm(r0[j]) * u[r][j]^4!
       - <A[a], A[b]> == 0 <=> 4 parity XOR trees on Norm(r0[j]) * u[a][j] * u[b][j]^4!
  3. Exact MDS minor non-vanishing (orders 1..k) via recursive Schur-complement AllDifferent:
       - Order 1: u[r][j] in F_16* (nonzero).
       - Order 2: AllDifferent(u[r][0..m-1]) and AllDifferent(u[b][j] / u[a][j]).
       - Order 3..k: recursive Schur-complement slopes s_{j1, j} = (v[j]^v[j1]) / (u[j]^u[j1]),
         which are nonzero in F_16* and pairwise distinct over j > j1 iff all 3x3..kxk minors != 0!
  4. Exact, sound, pure-CNF symmetry breaking (zero loss of generality):
       - Row 0 fixed to canonical_r0_cases(m) (via U_5^m col scaling, S_m col perm, Frobenius x->x^2).
       - Row scaling by U_5^{k-1}: fixes e5(u[r][0]) = (-e5(r0[0])) mod 5 (i.e. e5(A[r][0]) == 0).
       - Stab_{S_m}(r0) acting on Row 1:
           * On the equal-r0 block B_0 containing col 0: e3(u[1][0]) <= e3(u[1][j]) for j in B_0\\{0},
             and strictly sorted u[1][1] < u[1][2] < ... < u[1][|B_0|-1].
           * On every other equal-r0 block B: strictly sorted u[1][j] across B.
       - Row permutations of rows 2..k-1: strictly lex-sorted (u[r][0], u[r][1]) < (u[r+1][0], u[r+1][1]).

Validated FIRST on Known-SAT controls (m=5,k=4 [[9,1,5]]_4; m=5,k=5 AME(10,4); m=7,k=4 [[11,3,5]]_4)
with independent full-matrix GF(16) verification of decoded SAT witnesses!
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.solve_f16_qmds_tower import CONJ16, MUL16, NORM16, canonical_r0_cases

CADICAL_BIN = shutil.which("cadical") or str(Path.home() / ".local/bin/cadical")
LRAT_CHECK_BIN = shutil.which("lrat-check") or str(Path.home() / ".local/bin/lrat-check")

# Build discrete log tables for F_16* = <alpha>, alpha = 2, alpha^4 + alpha + 1 = 0
EXP16 = [0] * 15
LOG16 = [0] * 16
_cur = 1
for _e in range(15):
    EXP16[_e] = _cur
    LOG16[_cur] = _e
    _cur = int(MUL16[_cur, 2])
assert sorted(EXP16) == list(range(1, 16))

E3_OF = [0] + [LOG16[v] % 3 for v in range(1, 16)]
E5_OF = [0] + [LOG16[v] % 5 for v in range(1, 16)]
CRT_TO_VAL = [[0] * 5 for _ in range(3)]
for _v in range(1, 16):
    CRT_TO_VAL[E3_OF[_v]][E5_OF[_v]] = _v
assert all(CRT_TO_VAL[a][b] != 0 for a in range(3) for b in range(5))

# Check norm mapping: e3=0 -> norm=1 (bits 1,0), e3=1 -> norm=6 (bits 0,1), e3=2 -> norm=7 (bits 1,1)
for _v in range(1, 16):
    _n = int(NORM16[_v])
    _e3 = E3_OF[_v]
    assert (_e3 == 0 and _n == 1) or (_e3 == 1 and _n == 6) or (_e3 == 2 and _n == 7)


class F16Var:
    """Direct algebraic F_16* variable: e3[0..2], e5[0..4], oh[1..15], optional bits[0..3]."""
    __slots__ = ("e3", "e5", "oh", "bits")

    def __init__(self, e3: list[int], e5: list[int], oh: list[int], bits: list[int] | None = None):
        self.e3 = e3        # length 3
        self.e5 = e5        # length 5
        self.oh = oh        # length 16 (index 0 unused, 1..15 live)
        self.bits = bits    # length 4 or None


class DirectF16CNF:
    def __init__(self) -> None:
        self.n_vars = 0
        self.clauses: list[list[int]] = []

    def new_var(self) -> int:
        self.n_vars += 1
        return self.n_vars

    def add(self, cl: list[int]) -> None:
        self.clauses.append(cl)

    def add_f16_var(self, with_bits: bool = False) -> F16Var:
        e3 = [self.new_var() for _ in range(3)]
        e5 = [self.new_var() for _ in range(5)]
        oh = [0] + [self.new_var() for _ in range(15)]
        # Exact 1-hot on e3 and e5
        self.add(e3)
        for i in range(3):
            for j in range(i + 1, 3):
                self.add([-e3[i], -e3[j]])
        self.add(e5)
        for i in range(5):
            for j in range(i + 1, 5):
                self.add([-e5[i], -e5[j]])
        # Bijection oh[v] <-> (e3[a] AND e5[b])
        for v in range(1, 16):
            a, b = E3_OF[v], E5_OF[v]
            self.add([-oh[v], e3[a]])
            self.add([-oh[v], e5[b]])
            self.add([-e3[a], -e5[b], oh[v]])
        v_obj = F16Var(e3, e5, oh, None)
        if with_bits:
            self.ensure_bits(v_obj)
        return v_obj

    def ensure_bits(self, x: F16Var) -> list[int]:
        if x.bits is not None:
            return x.bits
        bits = [self.new_var() for _ in range(4)]
        # Nonzero: at least one bit is 1
        self.add(bits)
        for v in range(1, 16):
            ohv = x.oh[v]
            rev = [ohv]
            for t in range(4):
                if (v >> t) & 1:
                    self.add([-ohv, bits[t]])
                    rev.append(-bits[t])
                else:
                    self.add([-ohv, -bits[t]])
                    rev.append(bits[t])
            self.add(rev)
        x.bits = bits
        return bits

    def add_mod_rel(self, a_oh: list[int], b_oh: list[int], c_oh: list[int], mod: int, sign_b: int, shift: int = 0) -> None:
        """Enforce c == (a + sign_b * b + shift) mod `mod` with 3-way unit propagation."""
        for i in range(mod):
            for j in range(mod):
                k = (i + sign_b * j + shift) % mod
                self.add([-a_oh[i], -b_oh[j], c_oh[k]])
                self.add([-a_oh[i], -c_oh[k], b_oh[j]])
                self.add([-b_oh[j], -c_oh[k], a_oh[i]])

    def div_var(self, num: F16Var, den: F16Var, with_bits: bool = False) -> F16Var:
        """Return fresh F16Var c == num / den in F_16*."""
        c = self.add_f16_var(with_bits=with_bits)
        self.add_mod_rel(num.e3, den.e3, c.e3, 3, -1, 0)
        self.add_mod_rel(num.e5, den.e5, c.e5, 5, -1, 0)
        return c

    def herm_prod_var(self, a: F16Var, b: F16Var, norm_r0_e3: int) -> F16Var:
        """Return fresh F16Var t == Norm(r0) * a * b^4 with bits!
        Recall: e3(Norm(r0)*a*b^4) = (norm_r0_e3 + e3(a) + e3(b)) mod 3,
                e5(Norm(r0)*a*b^4) = (e5(a) - e5(b)) mod 5!
        Note: Norm(r0) = r0^5 has e3(r0^5) = (5*log(r0))%3 = (2*e3(r0))%3 and e5 = 0!
        """
        t = self.add_f16_var(with_bits=True)
        self.add_mod_rel(a.e3, b.e3, t.e3, 3, +1, norm_r0_e3)
        self.add_mod_rel(a.e5, b.e5, t.e5, 5, -1, 0)
        return t

    def xor_pair_nonzero(self, x: F16Var, y: F16Var) -> F16Var:
        """Return fresh F16Var d == x XOR y (assuming x != y so d in F_16*)."""
        bx = self.ensure_bits(x)
        by = self.ensure_bits(y)
        d = self.add_f16_var(with_bits=True)
        bd = d.bits
        assert bd is not None
        for t in range(4):
            self.add_xor2(bx[t], by[t], bd[t])
        return d

    def add_xor2(self, a: int, b: int, c: int) -> None:
        """c <-> (a XOR b)."""
        self.add([-a, -b, -c])
        self.add([-a, b, c])
        self.add([a, -b, c])
        self.add([a, b, -c])

    def add_xor_parity(self, lits: list[int], target: int) -> None:
        """Enforce XOR(lits) == target (0 or 1) using a balanced binary XOR tree."""
        assert len(lits) >= 1
        cur = list(lits)
        while len(cur) > 2:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    z = self.new_var()
                    self.add_xor2(cur[i], cur[i + 1], z)
                    nxt.append(z)
                else:
                    nxt.append(cur[i])
            cur = nxt
        if len(cur) == 1:
            self.add([cur[0] if target else -cur[0]])
        else:
            a, b = cur
            if target == 0:
                # a == b
                self.add([-a, b])
                self.add([a, -b])
            else:
                # a != b
                self.add([a, b])
                self.add([-a, -b])

    def add_all_diff(self, xs: list[F16Var]) -> None:
        L = len(xs)
        for i in range(L):
            for j in range(i + 1, L):
                for v in range(1, 16):
                    self.add([-xs[i].oh[v], -xs[j].oh[v]])

    def add_strict_lt(self, x: F16Var, y: F16Var) -> None:
        """Enforce val(x) < val(y) in {1..15}."""
        for a in range(1, 16):
            for b in range(1, a + 1):
                self.add([-x.oh[a], -y.oh[b]])

    def add_lex_lt_pair(self, x0: F16Var, x1: F16Var, y0: F16Var, y1: F16Var) -> None:
        """Enforce (val(x0), val(x1)) < (val(y0), val(y1)) lexicographically."""
        # First: val(x0) <= val(y0)
        for a in range(1, 16):
            for b in range(1, a):
                self.add([-x0.oh[a], -y0.oh[b]])
        # Second: if x0 == y0 == v, then x1 < y1!
        # Plaisted-Greenbaum one-sided aux: (x0 == y0) -> eq0 (exact on (x0, x1, y0, y1) projection)
        eq0 = self.new_var()
        for v in range(1, 16):
            self.add([-x0.oh[v], -y0.oh[v], eq0])
        for a in range(1, 16):
            for b in range(1, a + 1):
                self.add([-eq0, -x1.oh[a], -y1.oh[b]])

    def add_schur_mds_block(self, rows: list[list[F16Var]], m: int) -> None:
        """Enforce that the matrix [1_m; rows[0]; rows[1]; ...; rows[s-1]] (s+1 rows x m cols)
        has ALL (s+1)x(s+1) minors nonzero, given that all smaller minors (orders 1..s) are ALREADY nonzero!
        Recursive Schur-complement reduction:
          - Base case s == 1: AllDifferent(rows[0])!
          - Step s >= 2: for each j1 in 0..m-(s+1), define new (s-1) rows of length (m-1-j1):
              new_row[r][j] = (rows[r+1][j] XOR rows[r+1][j1]) / (rows[0][j] XOR rows[0][j1])
            for j in j1+1..m-1, and enforce AllDifferent on new_row[0] + recurse for s-1!
        """
        s = len(rows)
        assert s >= 1
        if s == 1:
            self.add_all_diff(rows[0])
            return
        need_bits = s >= 3
        for j1 in range(m - s):
            tail_len = m - 1 - j1
            # Denominators: du[j] = rows[0][j] XOR rows[0][j1] for j = j1+1..m-1
            du = [self.xor_pair_nonzero(rows[0][j], rows[0][j1]) for j in range(j1 + 1, m)]
            next_rows: list[list[F16Var]] = []
            for r in range(1, s):
                sr: list[F16Var] = []
                for idx, j in enumerate(range(j1 + 1, m)):
                    dv = self.xor_pair_nonzero(rows[r][j], rows[r][j1])
                    sr.append(self.div_var(dv, du[idx], with_bits=need_bits))
                next_rows.append(sr)
            # Notice: when s == 2, next_rows has 1 row -> AllDifferent enforces ALL 3x3 minors!
            # When s >= 3, we recurse: next_rows[0] is ALREADY AllDifferent (from the 3x3 check on (0,1,2))
            # if we share slopes, OR recursing enforces AllDifferent at every level cleanly!
            self.add_schur_mds_block(next_rows, tail_len)

    def write_dimacs(self, path: Path) -> None:
        with path.open("w") as fp:
            fp.write(f"p cnf {self.n_vars} {len(self.clauses)}\n")
            for cl in self.clauses:
                fp.write(" ".join(str(x) for x in cl) + " 0\n")


def build_direct_f16_cnf(
    m: int,
    k: int,
    r0: tuple[int, ...],
    use_sym_break: bool = True,
    cube_assign: dict[tuple[int, int], int] | None = None,
    relax_r0_triples_only: bool = False,
) -> tuple[DirectF16CNF, list[list[F16Var]]]:
    """Build 100% direct algebraic CNF for [k+m, k, m+1]_16 Hermitian self-orthogonal MDS code.
    Rows: r0 (fixed) + k-1 variable rows r = 1..k-1, represented via primary vars u[r][j] = A[r][j]/r0[j].
    Returns (cnf, u_vars) where u_vars[r-1][j] is F16Var for u[r][j].
    """
    cnf = DirectF16CNF()
    n_vrows = k - 1
    assert n_vrows >= 2
    r0_e3 = [E3_OF[v] for v in r0]
    r0_e5 = [E5_OF[v] for v in r0]
    # Norm(r0[j]) = r0[j]^5 has e3 = (5 * log) % 3 = (2 * e3(r0[j])) % 3!
    norm_r0_e3 = [(2 * e) % 3 for e in r0_e3]
    # Check: norm(1)=1(e3=0->0), norm(2)=6(e3=1->2? Wait! Check norm(2)=6 -> LOG16[6]!)
    norm_r0_e3_exact = [E3_OF[int(NORM16[v])] for v in r0]
    assert norm_r0_e3 == norm_r0_e3_exact, f"norm e3 mismatch: {norm_r0_e3} vs {norm_r0_e3_exact}"

    # 1. Primary variables u[r][j] (r = 0..n_vrows-1 corresponding to matrix rows 1..k-1)
    u: list[list[F16Var]] = [[cnf.add_f16_var(with_bits=True) for _ in range(m)] for _ in range(n_vrows)]

    # 2. Hermitian Norm(A[r]) == 1 for each r:
    # Norm(A[r][j]) has e3_norm = (e3(r0[j]) + e3(u[r][j])) % 3  (wait: Norm(a*b) = Norm(a)*Norm(b),
    # and Norm(x) = alpha^(5*log(x))! Let's check exact bit mapping directly via e3(A[r][j])!)
    # Recall: A[r][j] has e3_A = (r0_e3[j] + e3(u[r][j])) % 3!
    #   e3_A == 0 -> Norm(A) = 1 (bits 1, 0)
    #   e3_A == 1 -> Norm(A) = 6 (bits 0, 1)
    #   e3_A == 2 -> Norm(A) = 7 (bits 1, 1)
    # So bit0(Norm(A)) = NOT (e3_A == 1), bit1(Norm(A)) = NOT (e3_A == 0)!
    # Since e3_A == target  <=>  e3(u) == (target - r0_e3[j]) % 3:
    for r in range(n_vrows):
        norm_b0_lits = []
        norm_b1_lits = []
        for j in range(m):
            idx_for_1 = (1 - r0_e3[j]) % 3
            idx_for_0 = (0 - r0_e3[j]) % 3
            norm_b0_lits.append(-u[r][j].e3[idx_for_1])
            norm_b1_lits.append(-u[r][j].e3[idx_for_0])
        # Target Norm sum == 1 == (bit0=1, bit1=0)
        cnf.add_xor_parity(norm_b0_lits, 1)
        cnf.add_xor_parity(norm_b1_lits, 0)

    # 3. Hermitian <r0, A[r]> == 0 for each r:
    # Term j is r0[j] * A[r][j]^4 = Norm(r0[j]) * u[r][j]^4!
    # Wait: let's express bits of Norm(r0[j]) * u[r][j]^4 directly as linear/lookup from u[r][j].oh!
    # EVEN SIMPLER: create a 4-bit variable or just read off the exact value map v -> Norm(r0[j])*v^4!
    # Because u[r][j].oh is ALREADY 1-hot, the 4 bits of T_j = Norm(r0[j]) * u[r][j]^4 are just a
    # 4-bit vector linked directly to u[r][j].oh[1..15] (ONLY 4 vars + 60 binary clauses per j, ZERO e3/e5 needed!!)!
    for r in range(n_vrows):
        t_bits_per_bit: list[list[int]] = [[], [], [], []]
        for j in range(m):
            nr0 = int(NORM16[r0[j]])
            #Wait: check if T_j is a LINEAR F_2 map of u[r][j]!
            # YES!! x -> x^4 is F_2-LINEAR and multiplication by constant nr0 is F_2-LINEAR!!
            # That means EVERY bit of T_j = nr0 * u^4 is literally a pure XOR of at most 4 bits of u[r][j].bits!!
            # Wait: let's verify that in Python and just use a 4-var lookup OR direct F_2-linear map!
            # Lookup on oh[v] uses 4 vars + 60 binary clauses (and propagates in 1 step from oh[v]!).
            tb = [cnf.new_var() for _ in range(4)]
            for v in range(1, 16):
                val = int(MUL16[nr0, CONJ16[v]])
                ohv = u[r][j].oh[v]
                for bt in range(4):
                    cnf.add([-ohv, tb[bt] if ((val >> bt) & 1) else -tb[bt]])
            for bt in range(4):
                t_bits_per_bit[bt].append(tb[bt])
        for bt in range(4):
            cnf.add_xor_parity(t_bits_per_bit[bt], 0)

    # 4. Hermitian <A[a], A[b]> == 0 for all 0 <= a < b < n_vrows:
    # Term j is A[a][j] * A[b][j]^4 = Norm(r0[j]) * u[a][j] * u[b][j]^4!
    for a in range(n_vrows):
        for b in range(a + 1, n_vrows):
            t_bits_per_bit = [[], [], [], []]
            for j in range(m):
                tj = cnf.herm_prod_var(u[a][j], u[b][j], norm_r0_e3[j])
                assert tj.bits is not None
                for bt in range(4):
                    t_bits_per_bit[bt].append(tj.bits[bt])
            for bt in range(4):
                cnf.add_xor_parity(t_bits_per_bit[bt], 0)

    # 5. MDS Order-2 minors:
    #   - (r0, r): AllDifferent(u[r][0..m-1])
    #   - (a, b): q[a, b][j] = u[b][j] / u[a][j], AllDifferent(q[a, b][0..m-1])
    for r in range(n_vrows):
        cnf.add_all_diff(u[r])
    q_pair: dict[tuple[int, int], list[F16Var]] = {}
    need_q_bits = (n_vrows >= 3 and not relax_r0_triples_only)  # needed for 3x3 minors of non-r0 row triples (a, b, c)
    for a in range(n_vrows):
        for b in range(a + 1, n_vrows):
            qab = [cnf.div_var(u[b][j], u[a][j], with_bits=need_q_bits) for j in range(m)]
            cnf.add_all_diff(qab)
            q_pair[(a, b)] = qab

    # 6. MDS Order-3 minors (via Schur-complement slopes, shared with Order-4 & Order-5!):
    #   (a) Containing r0: triples (r0, a, b) for 0 <= a < b < n_vrows
    #       slope0[(a, b)][j1][idx] = (u[b][j] XOR u[b][j1]) / (u[a][j] XOR u[a][j1])
    #       We cache du[r][j1][idx] = u[r][j] XOR u[r][j1] so it's shared across ALL triples!
    du_cache: list[list[list[F16Var]]] = []
    for r in range(n_vrows):
        du_r: list[list[F16Var]] = []
        for j1 in range(m - 2):
            du_r.append([cnf.xor_pair_nonzero(u[r][j], u[r][j1]) for j in range(j1 + 1, m)])
        du_cache.append(du_r)

    slope0: dict[tuple[int, int], list[list[F16Var]]] = {}
    need_s0_bits = (k >= 4 and not relax_r0_triples_only)
    for a in range(n_vrows):
        for b in range(a + 1, n_vrows):
            s_ab: list[list[F16Var]] = []
            for j1 in range(m - 2):
                row_s = [
                    cnf.div_var(du_cache[b][j1][idx], du_cache[a][j1][idx], with_bits=(need_s0_bits and a == 0))
                    for idx in range(m - 1 - j1)
                ]
                cnf.add_all_diff(row_s)
                s_ab.append(row_s)
            slope0[(a, b)] = s_ab

    #   (b) Not containing r0: triples (a, b, c) for 0 <= a < b < c < n_vrows
    #       Divide columns by A[a][j], getting [1; q[a,b]; q[a,c]] -> Schur complement!
    #       Cache dq[(a, b)][j1][idx] = q[a,b][j] XOR q[a,b][j1] when k >= 4!
    if k >= 4 and not relax_r0_triples_only:
        slope_no0: dict[tuple[int, int, int], list[list[F16Var]]] = {}
        dq_cache: dict[tuple[int, int], list[list[F16Var]]] = {}
        for a in range(n_vrows - 2):
            for b in range(a + 1, n_vrows):
                dq_ab = []
                qab = q_pair[(a, b)]
                for j1 in range(m - 2):
                    dq_ab.append([cnf.xor_pair_nonzero(qab[j], qab[j1]) for j in range(j1 + 1, m)])
                dq_cache[(a, b)] = dq_ab
        need_sno0_bits = (k >= 5)
        for a in range(n_vrows):
            for b in range(a + 1, n_vrows):
                for c in range(b + 1, n_vrows):
                    s_abc: list[list[F16Var]] = []
                    for j1 in range(m - 2):
                        row_s = [
                            cnf.div_var(dq_cache[(a, c)][j1][idx], dq_cache[(a, b)][j1][idx], with_bits=(need_sno0_bits and a == 0 and b == 1))
                            for idx in range(m - 1 - j1)
                        ]
                        cnf.add_all_diff(row_s)
                        s_abc.append(row_s)
                    slope_no0[(a, b, c)] = s_abc

    # 7. MDS Order-4 minors:
    #   (a) Containing r0: quads (r0, a, b, c) for 0 <= a < b < c < n_vrows!
    #       Wait: we ALREADY have slope0[(a, b)][j1] and slope0[(a, c)][j1]!
    #       Ensure bits on slope0[(a, b)] and slope0[(a, c)] for j1 <= m - 4!
    if k >= 4 and not relax_r0_triples_only:
        t0_cache: dict[tuple[int, int, int], list[list[list[F16Var]]]] = {}
        for a in range(n_vrows):
            for b in range(a + 1, n_vrows):
                for c in range(b + 1, n_vrows):
                    t_abc: list[list[list[F16Var]]] = []
                    need_t_bits = (k >= 5 and a == 0 and b == 1)
                    for j1 in range(m - 3):
                        s1 = slope0[(a, b)][j1]
                        s2 = slope0[(a, c)][j1]
                        t_j1: list[list[F16Var]] = []
                        L = len(s1)  # m - 1 - j1
                        for i2 in range(L - 2):
                            row_t = []
                            for idx in range(i2 + 1, L):
                                ds1 = cnf.xor_pair_nonzero(s1[idx], s1[i2])
                                ds2 = cnf.xor_pair_nonzero(s2[idx], s2[i2])
                                row_t.append(cnf.div_var(ds2, ds1, with_bits=need_t_bits))
                            cnf.add_all_diff(row_t)
                            t_j1.append(row_t)
                        t_abc.append(t_j1)
                    t0_cache[(a, b, c)] = t_abc

    #   (b) Order-4 NOT containing r0 & Order-5 containing r0 (when k == 5):
    if k >= 5 and not relax_r0_triples_only:
        assert k == 5 and n_vrows == 4
        # 4x4 minors of (0, 1, 2, 3) (i.e. matrix rows 1, 2, 3, 4):
        for j1 in range(m - 3):
            s1 = slope_no0[(0, 1, 2)][j1]
            s2 = slope_no0[(0, 1, 3)][j1]
            L = len(s1)
            for i2 in range(L - 2):
                row_t = []
                for idx in range(i2 + 1, L):
                    ds1 = cnf.xor_pair_nonzero(s1[idx], s1[i2])
                    ds2 = cnf.xor_pair_nonzero(s2[idx], s2[i2])
                    row_t.append(cnf.div_var(ds2, ds1, with_bits=False))
                cnf.add_all_diff(row_t)
        # 5x5 minors of (r0, 0, 1, 2, 3): Schur complement of t0[(0, 1, 2)] and t0[(0, 1, 3)]!
        for j1 in range(m - 4):
            for i2 in range(len(t0_cache[(0, 1, 2)][j1]) - 1):
                t1 = t0_cache[(0, 1, 2)][j1][i2]
                t2 = t0_cache[(0, 1, 3)][j1][i2]
                Lt = len(t1)
                for i3 in range(Lt - 2):
                    row_w = []
                    for idx in range(i3 + 1, Lt):
                        dt1 = cnf.xor_pair_nonzero(t1[idx], t1[i3])
                        dt2 = cnf.xor_pair_nonzero(t2[idx], t2[i3])
                        row_w.append(cnf.div_var(dt2, dt1, with_bits=False))
                    cnf.add_all_diff(row_w)

    # 8. Exact, sound, pure-CNF symmetry breaking (zero loss of generality!):
    if use_sym_break:
        # (a) U_5 row scaling on every variable row r = 0..n_vrows-1:
        #     Set e5(A[r][0]) == 0  <=>  e5(u[r][0]) == (-r0_e5[0]) % 5
        target_e5_0 = (-r0_e5[0]) % 5
        for r in range(n_vrows):
            cnf.add([u[r][0].e5[target_e5_0]])

        # (b) Stab_{S_m}(r0) column symmetry acting on Row 1 (u[0]):
        #     Partition 0..m-1 into maximal equal-r0 contiguous blocks (r0 is sorted!).
        blocks: list[list[int]] = []
        for j, val in enumerate(r0):
            if not blocks or r0[blocks[-1][0]] != val:
                blocks.append([j])
            else:
                blocks[-1].append(j)
        # First block B0 contains col 0:
        B0 = blocks[0]
        # e3(u[0][0]) <= e3(u[0][j]) for all j in B0 \ {0}
        for j in B0[1:]:
            for a in range(3):
                for b in range(a):
                    cnf.add([-u[0][0].e3[a], -u[0][j].e3[b]])
        # Strictly sort u[0][1] < u[0][2] < ... < u[0][|B0|-1]
        for idx in range(1, len(B0) - 1):
            cnf.add_strict_lt(u[0][B0[idx]], u[0][B0[idx + 1]])
        # Every other block B: strictly sort u[0] across ALL of B!
        for B in blocks[1:]:
            for idx in range(len(B) - 1):
                cnf.add_strict_lt(u[0][B[idx]], u[0][B[idx + 1]])

        # (c) Row permutation symmetry among rows 2..k-1 (i.e. u[1] < u[2] < ... < u[n_vrows-1]):
        for r in range(1, n_vrows - 1):
            cnf.add_lex_lt_pair(u[r][0], u[r][1], u[r + 1][0], u[r + 1][1])

    # 9. Optional cube assumptions (for cube-and-conquer splitting)
    if cube_assign:
        for (r, j), val in cube_assign.items():
            cnf.add([u[r][j].oh[val]])

    return cnf, u


def _full_rank_f16(M: np.ndarray) -> bool:
    """Independent pure-NumPy GF(16) Gaussian elimination rank check on square matrix M."""
    k = M.shape[0]
    A = M.copy().astype(np.uint8)
    for c in range(k):
        piv = -1
        for r in range(c, k):
            if A[r, c] != 0:
                piv = r
                break
        if piv < 0:
            return False
        if piv != c:
            A[[c, piv]] = A[[piv, c]]
        # Invert A[c, c]
        inv_p = 0
        for y in range(1, 16):
            if MUL16[A[c, c], y] == 1:
                inv_p = y
                break
        assert inv_p != 0
        for r in range(c + 1, k):
            if A[r, c] != 0:
                fac = int(MUL16[A[r, c], inv_p])
                for j in range(c, k):
                    A[r, j] ^= MUL16[fac, A[c, j]]
    return True


def verify_f16_witness(r0: tuple[int, ...], A_rows: np.ndarray) -> None:
    """Independently verify that G = [I_k | A] is a Hermitian self-orthogonal [k+m, k, m+1]_16 MDS code!"""
    k, m = A_rows.shape
    assert list(A_rows[0]) == list(r0)
    # 1. All entries nonzero
    assert np.all(A_rows >= 1) and np.all(A_rows <= 15)
    # 2. Hermitian self-orthogonality: I_k + A * A^dagger == 0
    for a in range(k):
        for b in range(a, k):
            acc = 1 if a == b else 0
            for j in range(m):
                acc ^= int(MUL16[A_rows[a, j], CONJ16[A_rows[b, j]]])
            assert acc == 0, f"Hermitian inner product ({a},{b}) = {acc} != 0"
    # 3. MDS: EVERY s x s submatrix of A (1 <= s <= min(k, m)) has full rank!
    for s in range(1, min(k, m) + 1):
        for rs in itertools.combinations(range(k), s):
            for cs in itertools.combinations(range(m), s):
                sub = A_rows[np.ix_(rs, cs)]
                assert _full_rank_f16(sub), f"Singular {s}x{s} minor at rows={rs}, cols={cs}"


def parse_cadical_model(stdout: str, n_vars: int) -> dict[int, bool]:
    vals: dict[int, bool] = {}
    for line in stdout.splitlines():
        if line.startswith("v "):
            for tok in line.split()[1:]:
                lit = int(tok)
                if lit == 0:
                    continue
                if abs(lit) <= n_vars:
                    vals[abs(lit)] = lit > 0
    return vals


def decode_f16_var(model: dict[int, bool], x: F16Var) -> int:
    """Decode F16Var from CaDiCaL model using (e3, e5), bits, or oh (handles ELS/BVE-omitted vars)."""
    # 1. Decode e3 (exact 1-hot): either unique True literal or unique non-False literal
    t3 = [i for i in range(3) if model.get(x.e3[i]) is True]
    nf3 = [i for i in range(3) if model.get(x.e3[i]) is not False]
    a = t3[0] if len(t3) == 1 else (nf3[0] if len(nf3) == 1 else -1)
    # 2. Decode e5 (exact 1-hot): either unique True literal or unique non-False literal
    t5 = [i for i in range(5) if model.get(x.e5[i]) is True]
    nf5 = [i for i in range(5) if model.get(x.e5[i]) is not False]
    b = t5[0] if len(t5) == 1 else (nf5[0] if len(nf5) == 1 else -1)
    if a >= 0 and b >= 0:
        return CRT_TO_VAL[a][b]
    # 3. Fallback: 4-bit binary vector
    if x.bits is not None and all(bt in model for bt in x.bits):
        v = sum((1 << t) for t in range(4) if model[x.bits[t]])
        if 1 <= v <= 15:
            return v
    # 4. Fallback: 1-hot oh[1..15]
    ch = [v for v in range(1, 16) if model.get(x.oh[v]) is True]
    if len(ch) == 1:
        return ch[0]
    raise AssertionError(f"Could not uniquely decode F16Var: e3={t3}/{nf3}, e5={t5}/{nf5}, oh={ch}")


def solve_one_case(
    m: int,
    k: int,
    r0: tuple[int, ...],
    use_sym_break: bool = True,
    timeout_s: int = 300,
    keep_lrat: bool = True,
    cube_assign: dict[tuple[int, int], int] | None = None,
    relax_r0_triples_only: bool = False,
) -> dict:
    t0 = time.time()
    cnf, u_vars = build_direct_f16_cnf(
        m, k, r0, use_sym_break=use_sym_break, cube_assign=cube_assign,
        relax_r0_triples_only=relax_r0_triples_only,
    )
    build_s = time.time() - t0

    with tempfile.TemporaryDirectory() as td:
        cnf_p = Path(td) / "direct.cnf"
        lrat_p = Path(td) / "direct.lrat"
        cnf.write_dimacs(cnf_p)

        cmd = [CADICAL_BIN]
        if keep_lrat:
            cmd += ["--lrat", "--no-binary", str(cnf_p), str(lrat_p)]
        else:
            cmd += [str(cnf_p)]
        ts = time.time()
        try:
            r1 = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "m": m, "k": k, "r0": list(r0), "status": "TIMEOUT",
                "n_vars": cnf.n_vars, "n_clauses": len(cnf.clauses),
                "build_s": round(build_s, 3), "solve_s": timeout_s,
            }
        solve_s = time.time() - ts

        if r1.returncode == 10:
            # Decode and independently verify witness!
            model = parse_cadical_model(r1.stdout, cnf.n_vars)
            # If CaDiCaL --lrat omitted any primary variable from v-lines, re-solve without --lrat to print full witness
            A = np.zeros((k, m), dtype=np.uint8)
            A[0] = np.array(r0, dtype=np.uint8)
            try:
                for r in range(k - 1):
                    for j in range(m):
                        A[r + 1, j] = MUL16[r0[j], decode_f16_var(model, u_vars[r][j])]
            except AssertionError:
                r_full = subprocess.run([CADICAL_BIN, str(cnf_p)], capture_output=True, text=True, timeout=timeout_s)
                assert r_full.returncode == 10
                model = parse_cadical_model(r_full.stdout, cnf.n_vars)
                for r in range(k - 1):
                    for j in range(m):
                        A[r + 1, j] = MUL16[r0[j], decode_f16_var(model, u_vars[r][j])]
            verify_f16_witness(r0, A)
            return {
                "m": m, "k": k, "r0": list(r0), "status": "SAT_VERIFIED",
                "n_vars": cnf.n_vars, "n_clauses": len(cnf.clauses),
                "build_s": round(build_s, 3), "solve_s": round(solve_s, 3),
                "witness_A": A.tolist(),
            }
        elif r1.returncode == 20:
            lrat_s = 0.0
            lrat_bytes = 0
            status = "UNSAT"
            if keep_lrat:
                tl = time.time()
                r2 = subprocess.run([LRAT_CHECK_BIN, str(cnf_p), str(lrat_p)], capture_output=True, text=True)
                lrat_s = time.time() - tl
                assert r2.returncode == 0 and "c VERIFIED" in r2.stdout, f"lrat-check failed: {r2.stdout} {r2.stderr}"
                lrat_bytes = lrat_p.stat().st_size
                status = "UNSAT_DIRECT_LRAT_VERIFIED"
            return {
                "m": m, "k": k, "r0": list(r0), "status": status,
                "n_vars": cnf.n_vars, "n_clauses": len(cnf.clauses),
                "build_s": round(build_s, 3), "solve_s": round(solve_s, 3),
                "lrat_s": round(lrat_s, 3), "lrat_bytes": lrat_bytes,
                "total_s": round(time.time() - t0, 3),
            }
        raise RuntimeError(f"CaDiCaL error {r1.returncode}: {r1.stderr[:500]}")


def _worker(args):
    return solve_one_case(*args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "m8", "m8_relax", "m6", "m7k5", "pilot", "all"], default="sanity")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_path = Path(f"results/certify_f16_direct_{args.mode}.json")
    t0 = time.time()
    out: dict = {}

    def run_suite(
        label: str, m: int, k: int, cases: list[tuple[int, ...]], timeout_s: int,
        lrat: bool = True, relax: bool = False,
    ) -> list[dict]:
        print(f"\n=== Direct Algebraic SAT+LRAT: {label} (m={m}, k={k}, relax={relax}, {len(cases)} cases, timeout={timeout_s}s) ===", flush=True)
        res = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(cases))) as ex:
            futs = [ex.submit(_worker, (m, k, r0, True, timeout_s, lrat, None, relax)) for r0 in cases]
            for fut in as_completed(futs):
                r = fut.result()
                print(
                    f"  r0={tuple(r['r0'])}: {r['status']:26s} vars={r['n_vars']:6d} cls={r['n_clauses']:7d} "
                    f"build={r['build_s']:.2f}s solve={r['solve_s']:.2f}s lrat={r.get('lrat_s', 0):.2f}s "
                    f"bytes={r.get('lrat_bytes', 0)}",
                    flush=True,
                )
                res.append(r)
        res.sort(key=lambda x: x["r0"])
        out[label] = res
        return res

    if args.mode == "pilot":
        # Fast pilot on the easiest canonical r0 cases of m=6, m=8 (relaxed!), and m=7 (k=4 UNSAT case!)
        run_suite("pilot_m6_k4_all4", 6, 4, canonical_r0_cases(6), args.timeout, lrat=True, relax=False)
        run_suite("pilot_m8_k4_relax_sym", 8, 4, [(2, 2, 2, 2, 2, 2, 2, 4), (1, 1, 1, 1, 1, 1, 2, 4)], args.timeout, lrat=True, relax=True)
        run_suite("pilot_m7_k4_unsat_sym", 7, 4, [(1, 1, 1, 1, 1, 1, 1), (1, 2, 2, 2, 2, 2, 2)], args.timeout, lrat=True, relax=False)

    if args.mode == "m8_relax":
        run_suite("target_m8_k4_relax_direct", 8, 4, canonical_r0_cases(8), args.timeout, lrat=True, relax=True)

    if args.mode in ("sanity", "all"):
        run_suite("known_sat_9_1_5_m5_k4", 5, 4, canonical_r0_cases(5), 60, lrat=True)
        run_suite("known_sat_ame10_4_m5_k5", 5, 5, canonical_r0_cases(5), 60, lrat=True)
        # Check m=7, k=4 on the sporadic witness r0=(1,2,2,2,2,4,4) + (1,1,1,1,1,1,1) (UNSAT at m=7,k=4!)
        run_suite("known_sat_11_3_5_m7_k4_spot", 7, 4, [(1, 2, 2, 2, 2, 4, 4)], 120, lrat=True)
        # Also test m=8, k=3 ([[11, 5, 4]]_4) on 1 case to confirm whether k=3 is SAT or UNSAT!
        run_suite("probe_m8_k3_single", 8, 3, [(2, 2, 2, 2, 2, 2, 2, 4)], 60, lrat=True)

    if args.mode in ("m8", "all"):
        # First check m=8, k=3 across ALL 6 cases — wait: if k=3 is already UNSAT, it proves k=4 too!
        # Let's run k=4 directly if k=3 is SAT; run k=3 first if mode=='m8' and check!
        r_k3 = run_suite("target_m8_k3_check", 8, 3, canonical_r0_cases(8), args.timeout, lrat=True)
        if not all(r["status"] == "UNSAT_DIRECT_LRAT_VERIFIED" for r in r_k3):
            run_suite("target_m8_k4_direct", 8, 4, canonical_r0_cases(8), args.timeout, lrat=True)

    if args.mode in ("m6", "all"):
        run_suite("target_m6_k4_10_2_5_direct", 6, 4, canonical_r0_cases(6), args.timeout, lrat=True)

    if args.mode in ("m7k5", "all"):
        run_suite("target_m7_k5_12_2_6_to_ame14_direct", 7, 5, canonical_r0_cases(7), args.timeout, lrat=True)

    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
