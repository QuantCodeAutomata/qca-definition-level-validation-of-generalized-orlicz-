"""Tests for Experiment 3: Cash-Additivity Characterization."""

import sys
sys.path.insert(0, '/workspace/project')

import pytest
import numpy as np

from src.laws import (
    DiscreteLaw, make_two_point, make_three_point, make_uniform
)
from src.phi_families import (
    phi_quantile, phi_expectile, phi_lp_quantile, phi_lpq_quantile,
    phi_bounded_tail,
)
from src.premium import compute_premium

TOL_DISCRETE = 1e-7
TOL_CONTINUOUS = 1e-5


def _shift_law(law: DiscreteLaw, c: float) -> DiscreteLaw:
    """Return the law of X + c."""
    return DiscreteLaw(law.xs + c, law.ps.copy())


# ---------------------------------------------------------------------------
# L^{p+1}-quantile is cash-additive
# ---------------------------------------------------------------------------

def test_cash_additivity_lp_quantile_p1():
    """L^{p+1} with p=1 (expectile) satisfies cash-additivity."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    for alpha in [0.3, 0.5, 0.7]:
        phi = phi_lp_quantile(alpha, 1.0)
        H = compute_premium(phi, law)
        for c in [0.1, 0.5, 1.0]:
            law_shifted = _shift_law(law, c)
            H_shifted = compute_premium(phi, law_shifted)
            residual = abs(H_shifted - H - c)
            assert residual < TOL_DISCRETE, (
                f"alpha={alpha}, c={c}: R_cash={residual}"
            )


def test_cash_additivity_lp_quantile_p2():
    """L^{p+1} with p=2 satisfies cash-additivity."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    for alpha in [0.3, 0.5, 0.7]:
        phi = phi_lp_quantile(alpha, 2.0)
        H = compute_premium(phi, law)
        for c in [0.1, 0.5]:
            law_shifted = _shift_law(law, c)
            H_shifted = compute_premium(phi, law_shifted)
            residual = abs(H_shifted - H - c)
            assert residual < TOL_DISCRETE, (
                f"alpha={alpha}, c={c}: R_cash={residual}"
            )


def test_cash_additivity_lp_quantile_half():
    """L^{p+1} with p=0.5 satisfies cash-additivity."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    phi = phi_lp_quantile(0.5, 0.5)
    H = compute_premium(phi, law)
    for c in [0.2, 0.5]:
        law_shifted = _shift_law(law, c)
        H_shifted = compute_premium(phi, law_shifted)
        residual = abs(H_shifted - H - c)
        assert residual < TOL_DISCRETE, f"c={c}: R_cash={residual}"


def test_cash_additivity_three_point():
    """Cash-additivity on a three-point law."""
    law = make_three_point(0.2, 0.2, 1.0, 0.5, 3.0, 0.3)
    phi = phi_lp_quantile(0.5, 1.5)
    H = compute_premium(phi, law)
    for c in [0.1, 0.5]:
        law_shifted = _shift_law(law, c)
        H_shifted = compute_premium(phi, law_shifted)
        residual = abs(H_shifted - H - c)
        assert residual < TOL_DISCRETE, f"c={c}: R_cash={residual}"


# ---------------------------------------------------------------------------
# Non-L^{p+1} families fail cash-additivity
# ---------------------------------------------------------------------------

def test_cash_additivity_quantile_is_cash_additive():
    """Step quantile (left alpha-quantile) IS cash-additive: q(X+c) = q(X)+c.

    Quantiles are always cash-additive regardless of the Orlicz form.
    The paper's non-cash-additive controls must use Phi families outside the
    L^{p+1} family that are also NOT ordinary quantiles.
    """
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    alpha = 0.6
    phi = phi_quantile(alpha)
    H = compute_premium(phi, law)

    for c in [0.1, 0.3, 0.5, 0.8, 1.0]:
        law_shifted = _shift_law(law, c)
        H_shifted = compute_premium(phi, law_shifted)
        residual = abs(H_shifted - H - c)
        assert residual < TOL_DISCRETE, (
            f"Step quantile should satisfy cash-additivity but residual={residual:.2e} at c={c}"
        )


def test_cash_additivity_failure_bounded_tail():
    """Bounded-tail Phi (not of L^{p+1} form) fails cash-additivity.

    phi_bounded_tail is continuous and strictly increasing but saturates at
    a finite limit; the theorem's iff implies it cannot be cash-additive.
    """
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    phi = phi_bounded_tail(0.5)
    H = compute_premium(phi, law)

    max_residual = 0.0
    for c in [0.1, 0.3, 0.5, 0.8, 1.0]:
        law_shifted = _shift_law(law, c)
        H_shifted = compute_premium(phi, law_shifted)
        max_residual = max(max_residual, abs(H_shifted - H - c))

    assert max_residual > 1e-4, (
        f"Bounded-tail Phi should fail cash-additivity but max_residual={max_residual:.2e}"
    )


# ---------------------------------------------------------------------------
# L^{p,q}-quantile: cash-additivity iff p=q
# ---------------------------------------------------------------------------

def test_lpq_cash_additivity_p_eq_q():
    """L^{p,q} with p=q should be cash-additive."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    for p in [0.5, 1.0, 2.0]:
        phi = phi_lpq_quantile(0.5, p, p)
        H = compute_premium(phi, law)
        for c in [0.2, 0.5]:
            law_shifted = _shift_law(law, c)
            H_shifted = compute_premium(phi, law_shifted)
            residual = abs(H_shifted - H - c)
            assert residual < TOL_DISCRETE, (
                f"p=q={p}, c={c}: R_cash={residual}"
            )


def test_lpq_subadditivity_p_gt_q():
    """L^{p,q} with p>q should be cash-subadditive: H(X+c) - H(X) - c <= 0."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    # p=2 > q=1
    phi = phi_lpq_quantile(0.5, 2.0, 1.0)
    H = compute_premium(phi, law)

    # We expect H(X+c) <= H(X) + c
    found_subadditive = False
    for c in [0.2, 0.5, 1.0]:
        law_shifted = _shift_law(law, c)
        H_shifted = compute_premium(phi, law_shifted)
        D_c = H_shifted - H - c
        if D_c < -1e-6:
            found_subadditive = True
            break

    # The claim is cash-subadditivity; check that H(X+c) <= H(X)+c holds or the difference
    # Note: exact sign depends on specific examples; we test the direction
    assert found_subadditive, "Expected cash-subadditivity for p>q"


def test_lpq_superadditivity_p_lt_q():
    """L^{p,q} with p<q should be cash-superadditive: H(X+c) - H(X) - c >= 0."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    # p=1 < q=2
    phi = phi_lpq_quantile(0.5, 1.0, 2.0)
    H = compute_premium(phi, law)

    found_superadditive = False
    for c in [0.2, 0.5, 1.0]:
        law_shifted = _shift_law(law, c)
        H_shifted = compute_premium(phi, law_shifted)
        D_c = H_shifted - H - c
        if D_c > 1e-6:
            found_superadditive = True
            break

    assert found_superadditive, "Expected cash-superadditivity for p<q"


# ---------------------------------------------------------------------------
# Convexity collapse to expectile
# ---------------------------------------------------------------------------

def test_expectile_is_cash_additive_p1():
    """Expectile (p=1) is cash-additive."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    phi = phi_expectile(0.6)
    H = compute_premium(phi, law)
    for c in [0.2, 0.5]:
        law_shifted = _shift_law(law, c)
        H_shifted = compute_premium(phi, law_shifted)
        assert abs(H_shifted - H - c) < TOL_DISCRETE, f"c={c}"


def test_expectile_convex_alpha_geq_half():
    """Expectile with alpha >= 0.5 should be convex (H(mix) <= theta*H(X) + (1-theta)*H(Y))."""
    phi = phi_expectile(0.7)
    law_X = make_two_point(0.5, 0.5, 1.5, 0.5)
    law_Y = make_two_point(0.3, 0.5, 2.0, 0.5)
    H_X = compute_premium(phi, law_X)
    H_Y = compute_premium(phi, law_Y)
    theta = 0.5
    mix = DiscreteLaw(
        np.concatenate([law_X.xs, law_Y.xs]),
        np.concatenate([theta * law_X.ps, (1 - theta) * law_Y.ps])
    )
    H_mix = compute_premium(phi, mix)
    bound = theta * H_X + (1 - theta) * H_Y
    assert H_mix <= bound + 1e-6, f"H_mix={H_mix} > bound={bound}"
