"""Core algebraic, local-Clifford gadget, and exact Farkas sanity checks for ququad codes."""

from __future__ import annotations

from math import factorial

from ququad_qmds.enumerators import mds_weight_enumerators, solve_unique_self_dual_enumerator
from ququad_qmds.farkas import find_farkas_certificate, verify_farkas_exact
from ququad_qmds.ququad_core import (
    build_q4_hrx_lp,
    enumerate_ququad_self_orthogonal,
    ququad_aut_order,
    symplectic_mass_f2_additive,
    verify_ququad_gadgets,
)


def test_ququad_local_clifford_gadgets() -> None:
    res = verify_ququad_gadgets()
    assert res["Sp(4,F_2)"]["aut_order"] == 720
    assert res["Sp(4,F_2)"]["all_f2_linear"] and res["Sp(4,F_2)"]["all_symplectic"]
    assert res["GammaSp(2,F_4)"]["aut_order"] == 120
    assert res["Sp(2,F_4)"]["aut_order"] == 60
    assert res["Sp(2,F_4)"]["all_f4_linear"]


def test_ququad_symplectic_mass_t1_t2() -> None:
    for t in (1, 2):
        cls = enumerate_ququad_self_orthogonal(t, 2 * t)
        g_ord = factorial(t) * (720 ** t)
        for r2 in range(2 * t + 1):
            mass_sum = sum(g_ord // ququad_aut_order(G) for G in cls[r2])
            assert mass_sum == symplectic_mass_f2_additive(t, r2)


def test_planted_q4_mds_hrx() -> None:
    A5, _ = mds_weight_enumerators(5, 1, 3, 4)
    A_eq, b_eq, A_ub, b_ub, nv = build_q4_hrx_lp(5, 1, 3, 4, A5, self_dual=False)
    st, _ = find_farkas_certificate(A_eq, b_eq, A_ub, b_ub, nv)
    assert st == "FEASIBLE"

    A13 = solve_unique_self_dual_enumerator(13, 7, 4, even_only=False)
    assert A13 is not None and A13[7] == 5148  # 3 * C(13, 7)


def test_farkas_exact_verifier_rejects_bad_cert() -> None:
    A_eq = [[1]]
    b_eq = [-1]
    st, cert = find_farkas_certificate(A_eq, b_eq, [], [], 1)
    assert st == "INFEASIBLE_CERTIFIED" and cert is not None
    ok, rhs_i, min_c = verify_farkas_exact(A_eq, b_eq, [], [], cert.y_eq, cert.y_ub, 1)
    assert ok and rhs_i < 0 and min_c >= 0
    ok_bad, _, _ = verify_farkas_exact(A_eq, b_eq, [], [], [-cert.y_eq[0]], [], 1)
    assert not ok_bad
