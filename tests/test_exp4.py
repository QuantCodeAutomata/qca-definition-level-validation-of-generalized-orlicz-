"""Tests for Experiment 4: Concave-Convex Generalized Orlicz Premia."""

import sys
sys.path.insert(0, '/workspace/project')

import pytest
import numpy as np

from src.laws import (
    DiscreteLaw, make_two_point, make_three_point, make_constant
)
from src.phi_families import phi_concave_convex, phi_expectile, phi_lp_quantile
from src.premium import compute_premium
from exp.exp4_concave_convex import (
    solve_first_order_equation, check_custom_order, check_lpq_order,
    first_order_residual
)

TOL = 1e-6


# ---------------------------------------------------------------------------
# First-order equation tests
# ---------------------------------------------------------------------------

def test_first_order_equation_expectile():
    """For expectile (Phi1=Phi2=id), first-order root should match premium."""
    phi1 = lambda u: u
    phi2 = lambda u: u
    alpha = 0.5
    law = make_two_point(1.0, 0.4, 3.0, 0.6)

    phi_cc = phi_concave_convex(alpha, phi1, phi2)
    H = compute_premium(phi_cc, law)
    k_root = solve_first_order_equation(phi1, phi2, alpha, law)

    assert abs(H - k_root) < TOL, (
        f"First-order root={k_root} != premium={H}, diff={abs(H-k_root)}"
    )


def test_first_order_equation_power():
    """First-order equation holds for Phi1=u^2, Phi2=u^2."""
    phi1 = lambda u: u ** 2
    phi2 = lambda u: u ** 2
    alpha = 0.5
    law = make_two_point(0.5, 0.5, 2.0, 0.5)

    phi_cc = phi_concave_convex(alpha, phi1, phi2)
    H = compute_premium(phi_cc, law)
    k_root = solve_first_order_equation(phi1, phi2, alpha, law)

    assert abs(H - k_root) < TOL, (
        f"k_root={k_root} != H={H}"
    )


def test_first_order_residual_at_premium():
    """At k=H, first-order residual should be approximately 0."""
    phi1 = lambda u: u
    phi2 = lambda u: u
    alpha = 0.6
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    phi_cc = phi_concave_convex(alpha, phi1, phi2)
    H = compute_premium(phi_cc, law)
    res = first_order_residual(phi1, phi2, alpha, law, H)
    assert abs(res) < TOL, f"First-order residual at H: {res}"


# ---------------------------------------------------------------------------
# Monotonicity in alpha
# ---------------------------------------------------------------------------

def test_monotonicity_in_alpha():
    """For Phi1=Phi2=id, premium should be monotone in alpha."""
    phi1 = lambda u: u
    phi2 = lambda u: u
    law = make_two_point(1.0, 0.4, 3.0, 0.6)

    alphas = [0.2, 0.4, 0.6, 0.8]
    premiums = []
    for alpha in alphas:
        phi_cc = phi_concave_convex(alpha, phi1, phi2)
        premiums.append(compute_premium(phi_cc, law))

    # Check monotone (non-decreasing or non-increasing, depending on direction)
    diffs = np.diff(premiums)
    is_monotone = np.all(diffs >= -1e-7) or np.all(diffs <= 1e-7)
    assert is_monotone, f"Premium not monotone in alpha: premiums={premiums}"


# ---------------------------------------------------------------------------
# Monotonicity in Phi1
# ---------------------------------------------------------------------------

def test_monotonicity_in_phi1():
    """Larger Phi1 => larger premium (heavier right-tail weight)."""
    alpha = 0.5
    phi2 = lambda u: u
    law = make_two_point(1.0, 0.4, 3.0, 0.6)

    phi1_small = lambda u: u
    phi1_large = lambda u: u + u ** 2

    H_small = compute_premium(phi_concave_convex(alpha, phi1_small, phi2), law)
    H_large = compute_premium(phi_concave_convex(alpha, phi1_large, phi2), law)

    assert H_small <= H_large + 1e-7, (
        f"H_small={H_small} > H_large={H_large}: phi1 order not respected"
    )


# ---------------------------------------------------------------------------
# Custom order implication
# ---------------------------------------------------------------------------

def test_custom_order_implies_premium_order():
    """If X preceq_{Phi1,Phi2} Y, then H(X) <= H(Y)."""
    phi1 = lambda u: u
    phi2 = lambda u: u
    alpha = 0.5

    # X stochastically dominated by Y
    law_X = make_two_point(0.5, 0.6, 1.5, 0.4)
    law_Y = make_two_point(1.0, 0.4, 2.0, 0.6)

    k_grid = np.linspace(0.01, 5.0, 200)
    order_holds = check_custom_order(phi1, phi2, law_X, law_Y, k_grid)

    phi_cc = phi_concave_convex(alpha, phi1, phi2)
    H_X = compute_premium(phi_cc, law_X)
    H_Y = compute_premium(phi_cc, law_Y)

    if order_holds:
        assert H_X <= H_Y + 1e-7, (
            f"Custom order holds but H(X)={H_X} > H(Y)={H_Y}"
        )


# ---------------------------------------------------------------------------
# L^{p,q} order (Corollary 17)
# ---------------------------------------------------------------------------

def test_lpq_order_p1_q1_implies_premium_order():
    """L^{1,1} order (standard stochastic dominance) implies premium ordering."""
    p, q = 1.0, 1.0
    law_X = make_two_point(0.5, 0.6, 1.5, 0.4)
    law_Y = make_two_point(1.0, 0.4, 2.0, 0.6)

    k_grid = np.linspace(0.01, 5.0, 200)
    order = check_lpq_order(p, q, law_X, law_Y, k_grid)

    from src.phi_families import phi_lpq_quantile
    phi = phi_lpq_quantile(0.5, p, q)
    H_X = compute_premium(phi, law_X)
    H_Y = compute_premium(phi, law_Y)

    if order:
        assert H_X <= H_Y + 1e-7, f"H(X)={H_X} > H(Y)={H_Y} despite order"


def test_lpq_order_p2_q2():
    """L^{2,2} order implies premium ordering."""
    p, q = 2.0, 2.0
    law_X = make_two_point(0.5, 0.6, 1.5, 0.4)
    law_Y = make_two_point(1.0, 0.4, 2.0, 0.6)

    k_grid = np.linspace(0.01, 5.0, 200)
    order = check_lpq_order(p, q, law_X, law_Y, k_grid)

    from src.phi_families import phi_lpq_quantile
    phi = phi_lpq_quantile(0.5, p, q)
    H_X = compute_premium(phi, law_X)
    H_Y = compute_premium(phi, law_Y)

    if order:
        assert H_X <= H_Y + 1e-7, f"H(X)={H_X} > H(Y)={H_Y}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_constant_law_concave_convex():
    """Constant law: H_Phi(c) = c for concave-convex family."""
    phi1 = lambda u: u
    phi2 = lambda u: u
    alpha = 0.5
    phi_cc = phi_concave_convex(alpha, phi1, phi2)

    for c in [0.5, 1.0, 2.5]:
        law = make_constant(c)
        H = compute_premium(phi_cc, law)
        assert abs(H - c) < 1e-8, f"c={c}: H={H}"
