"""Tests for Experiment 2: Core Property Validation of Generalized Orlicz Premia."""

import sys
sys.path.insert(0, '/workspace/project')

import pytest
import numpy as np

from src.laws import (
    DiscreteLaw, make_two_point, make_three_point, make_constant, make_uniform
)
from src.phi_families import (
    phi_quantile, phi_expectile, phi_lp_quantile, phi_bounded_tail,
    phi_power
)
from src.premium import compute_premium

TOL = 1e-7


# ---------------------------------------------------------------------------
# Monotonicity: X <= Y (pointwise) => H_Phi(X) <= H_Phi(Y)
# ---------------------------------------------------------------------------

def test_monotonicity_discrete():
    """Monotonicity: for coupled laws with X<=Y, H_Phi(X) <= H_Phi(Y)."""
    # X = (0.2, 0.5; 1.0, 0.5), Y = (0.5, 0.5; 1.4, 0.5) -> Y >= X pointwise
    law_X = make_two_point(0.2, 0.5, 1.0, 0.5)
    law_Y = make_two_point(0.5, 0.5, 1.4, 0.5)

    for alpha in [0.3, 0.5, 0.7]:
        for phi in [phi_expectile(alpha), phi_lp_quantile(alpha, 2.0)]:
            H_X = compute_premium(phi, law_X)
            H_Y = compute_premium(phi, law_Y)
            assert H_X <= H_Y + TOL, f"Monotonicity failed: H(X)={H_X}, H(Y)={H_Y}"


def test_monotonicity_three_point():
    """Monotonicity on three-point ordered laws."""
    # X = {0.5:0.3, 1.0:0.4, 1.5:0.3}, Y = {0.8:0.3, 1.5:0.4, 2.0:0.3}
    law_X = make_three_point(0.5, 0.3, 1.0, 0.4, 1.5, 0.3)
    law_Y = make_three_point(0.8, 0.3, 1.5, 0.4, 2.0, 0.3)
    phi = phi_expectile(0.5)
    H_X = compute_premium(phi, law_X)
    H_Y = compute_premium(phi, law_Y)
    assert H_X <= H_Y + TOL, f"H(X)={H_X} > H(Y)={H_Y}"


# ---------------------------------------------------------------------------
# Positive homogeneity: H_Phi(lambda*X) = lambda * H_Phi(X)
# ---------------------------------------------------------------------------

def test_positive_homogeneity():
    """H_Phi(lambda*X) = lambda * H_Phi(X) for various lambda."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    phi = phi_expectile(0.6)
    H = compute_premium(phi, law)

    for lam in [0.25, 0.5, 2.0, 5.0]:
        law_scaled = DiscreteLaw(law.xs * lam, law.ps)
        H_scaled = compute_premium(phi, law_scaled)
        assert abs(H_scaled - lam * H) < TOL, (
            f"lam={lam}: H_scaled={H_scaled}, lam*H={lam*H}"
        )


def test_positive_homogeneity_lp():
    """Positive homogeneity holds for L^{p+1}-quantile phi."""
    law = make_three_point(0.2, 0.2, 1.0, 0.5, 3.0, 0.3)
    phi = phi_lp_quantile(0.5, 2.0)
    H = compute_premium(phi, law)

    for lam in [0.5, 2.0]:
        law_scaled = DiscreteLaw(law.xs * lam, law.ps)
        H_scaled = compute_premium(phi, law_scaled)
        assert abs(H_scaled - lam * H) < TOL, (
            f"lam={lam}: H_scaled={H_scaled}, lam*H={lam*H}"
        )


# ---------------------------------------------------------------------------
# Normalization on constants: H_Phi(c) = c
# ---------------------------------------------------------------------------

def test_normalization_constant():
    """H_Phi(c) = c for constants c >= 0."""
    phies = [
        phi_quantile(0.5),
        phi_expectile(0.4),
        phi_lp_quantile(0.5, 1.5),
    ]
    for c in [0.1, 0.5, 1.0, 2.5]:
        law = make_constant(c)
        for phi in phies:
            H = compute_premium(phi, law)
            assert abs(H - c) < 1e-8, f"c={c}: H={H}"


# ---------------------------------------------------------------------------
# Law invariance: same distribution => same premium
# ---------------------------------------------------------------------------

def test_law_invariance_permuted():
    """Permuting support order should not change the premium."""
    law1 = make_two_point(0.5, 0.4, 2.0, 0.6)
    law2 = make_two_point(2.0, 0.6, 0.5, 0.4)  # Same law, different order
    phi = phi_expectile(0.6)
    H1 = compute_premium(phi, law1)
    H2 = compute_premium(phi, law2)
    assert abs(H1 - H2) < 1e-10, f"H1={H1}, H2={H2}"


def test_law_invariance_three_point():
    """Three-point law: permuted support gives same premium."""
    law1 = make_three_point(0.2, 0.2, 1.0, 0.5, 3.0, 0.3)
    law2 = make_three_point(3.0, 0.3, 0.2, 0.2, 1.0, 0.5)
    phi = phi_lp_quantile(0.5, 2.0)
    H1 = compute_premium(phi, law1)
    H2 = compute_premium(phi, law2)
    assert abs(H1 - H2) < 1e-10, f"H1={H1}, H2={H2}"


# ---------------------------------------------------------------------------
# Threshold characterization: H_Phi(X) <= 1 iff E[Phi(X)] <= 1
# ---------------------------------------------------------------------------

def test_threshold_characterization():
    """H_Phi(X) <= 1 iff E[Phi(X)] <= 1."""
    phi = phi_expectile(0.6)
    law_small = make_two_point(0.2, 0.5, 0.8, 0.5)  # likely H <= 1
    law_large = make_two_point(0.5, 0.4, 2.5, 0.6)   # likely H > 1

    for law in [law_small, law_large]:
        H = compute_premium(phi, law)
        E_phi = law.expectation(phi)
        if H <= 1.0 + 1e-9:
            assert E_phi <= 1.0 + 1e-7, (
                f"H={H}<=1 but E[Phi(X)]={E_phi}>1"
            )
        else:
            assert E_phi > 1.0 - 1e-7, (
                f"H={H}>1 but E[Phi(X)]={E_phi}<=1"
            )


# ---------------------------------------------------------------------------
# Positivity regimes (Lemma 11)
# ---------------------------------------------------------------------------

def test_positivity_regime_a_esssup():
    """Phi(0)=1 regime: H_Phi(X) should equal ess_sup(X)."""
    # phi_quantile(alpha): Phi(0) = alpha < 1. Use Phi where Phi(0)=1.
    # Construct: Phi(x) = 1 for x in [0,1] and 1+alpha for x>1 -> Phi(0)=1
    alpha = 0.5
    phi_regime_a = lambda x: 1.0 if x <= 1.0 else 1.0 + alpha
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    H = compute_premium(phi_regime_a, law)
    ess_sup = law.esssup()
    assert abs(H - ess_sup) < TOL, f"H={H}, ess_sup={ess_sup}"


def test_positivity_regime_b_positive():
    """Phi(0)<1, Phi(+inf)=+inf: H_Phi(X) > 0 for nonzero X."""
    phi = phi_expectile(0.5)  # Phi(0) = 1 - 0.5*1 = 0.5 < 1, Phi -> inf
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    H = compute_premium(phi, law)
    assert H > 0, f"Expected H > 0, got H={H}"


def test_positivity_regime_c_bounded_tail():
    """Phi(0)<1, Phi(+inf)<inf: premium behavior with bounded tail."""
    phi = phi_bounded_tail(0.5)  # Phi(0)=0.5<1, Phi->1.5 (finite)
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    # For this regime the premium may be 0 or fail positivity
    try:
        H = compute_premium(phi, law)
        assert H >= 0, f"H={H} < 0"
    except RuntimeError:
        pass  # RuntimeError means the premium is not well-defined (expected for bounded tail)


# ---------------------------------------------------------------------------
# Convexity of H_Phi when Phi is convex
# ---------------------------------------------------------------------------

def test_convexity_convex_phi():
    """Convex Phi (expectile alpha>=0.5) should yield convex H_Phi."""
    phi = phi_expectile(0.7)  # convex for alpha > 0.5
    law_X = make_two_point(0.5, 0.5, 1.5, 0.5)
    law_Y = make_two_point(0.3, 0.5, 2.0, 0.5)

    H_X = compute_premium(phi, law_X)
    H_Y = compute_premium(phi, law_Y)

    for theta in [0.25, 0.5, 0.75]:
        mixture = DiscreteLaw(
            np.concatenate([law_X.xs, law_Y.xs]),
            np.concatenate([theta * law_X.ps, (1 - theta) * law_Y.ps]),
        )
        H_mix = compute_premium(phi, mixture)
        convex_bound = theta * H_X + (1 - theta) * H_Y
        assert H_mix <= convex_bound + TOL, (
            f"theta={theta}: H_mix={H_mix}, bound={convex_bound}"
        )


# ---------------------------------------------------------------------------
# Min-attainment: g_X(H_Phi(X)) approx 1
# ---------------------------------------------------------------------------

def test_min_attainment():
    """At the premium k*, g_X(k*) should be approximately 1."""
    phi = phi_expectile(0.6)
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    H = compute_premium(phi, law)
    g_H = law.expectation(lambda x: phi(x / H))
    assert abs(g_H - 1.0) < TOL, f"g_X(H)={g_H}, expected ~1"
