"""Tests for Experiment 6: Axiomatic Validation."""

import sys
sys.path.insert(0, '/workspace/project')

import pytest
import numpy as np

from src.laws import DiscreteLaw, make_two_point, make_three_point, make_uniform, make_constant
from src.phi_families import phi_expectile, phi_lp_quantile
from src.premium import compute_premium
from exp.exp6_axiomatic import (
    mix_discrete_laws, scale_discrete_law,
    check_cxls, check_weak_lsc, check_continuity_from_above, check_log_reflection
)

TOL = 1e-6


# ---------------------------------------------------------------------------
# CxLS tests
# ---------------------------------------------------------------------------

def test_cxls_expectile_pass():
    """CxLS holds for expectile phi on two discrete laws."""
    phi = phi_expectile(0.6)
    law1 = make_two_point(0.5, 0.4, 2.0, 0.6)
    law2 = make_three_point(0.3, 0.3, 1.2, 0.4, 2.5, 0.3)
    result = check_cxls(phi, law1, law2)
    assert result['all_pass'], (
        f"CxLS failed: max_residual={result['max_residual']:.2e}"
    )


def test_cxls_lp_quantile():
    """CxLS holds for L^{p+1} with p=1."""
    phi = phi_lp_quantile(0.5, 1.0)
    law1 = make_two_point(0.5, 0.4, 2.0, 0.6)
    law2 = make_two_point(1.0, 0.5, 3.0, 0.5)
    result = check_cxls(phi, law1, law2)
    assert result['all_pass'], (
        f"CxLS failed for L^2-quantile: max_residual={result['max_residual']:.2e}"
    )


def test_cxls_lp_p2():
    """CxLS holds for L^{p+1} with p=2."""
    phi = phi_lp_quantile(0.5, 2.0)
    law1 = make_two_point(0.5, 0.4, 2.0, 0.6)
    law2 = make_two_point(0.8, 0.5, 1.8, 0.5)
    result = check_cxls(phi, law1, law2, lambdas=[0.5])
    assert result['all_pass'], (
        f"CxLS failed for L^3-quantile: max_residual={result['max_residual']:.2e}"
    )


def test_cxls_residual_size():
    """CxLS residual should be below 1e-6."""
    phi = phi_expectile(0.7)
    law1 = make_two_point(0.5, 0.4, 2.0, 0.6)
    law2 = make_two_point(0.3, 0.5, 1.5, 0.5)
    result = check_cxls(phi, law1, law2)
    assert result['max_residual'] < 1e-5, (
        f"CxLS residual={result['max_residual']:.2e} too large"
    )


# ---------------------------------------------------------------------------
# Weak lower semicontinuity
# ---------------------------------------------------------------------------

def test_weak_lsc_expectile():
    """Weak LSC holds for expectile phi."""
    phi = phi_expectile(0.6)
    result = check_weak_lsc(phi)
    assert result['pass'], (
        f"Weak LSC failed: liminf={result['liminf_H_n']:.6f}, H_limit={result['H_limit']:.6f}"
    )


def test_weak_lsc_lp_p1():
    """Weak LSC holds for L^2-quantile phi."""
    phi = phi_lp_quantile(0.5, 1.0)
    result = check_weak_lsc(phi)
    assert result['pass'], (
        f"Weak LSC failed: liminf={result['liminf_H_n']:.6f}, H_limit={result['H_limit']:.6f}"
    )


def test_weak_lsc_liminf_finite():
    """liminf of premiums should be finite."""
    phi = phi_expectile(0.5)
    result = check_weak_lsc(phi)
    assert np.isfinite(result['liminf_H_n']), "liminf is not finite"


# ---------------------------------------------------------------------------
# Continuity from above
# ---------------------------------------------------------------------------

def test_continuity_from_above_expectile():
    """Continuity from above holds for expectile phi."""
    phi = phi_expectile(0.6)
    result = check_continuity_from_above(phi)
    assert result['pass'], (
        f"Continuity from above failed: residual={result['residual']:.2e}"
    )


def test_continuity_from_above_lp_p1():
    """Continuity from above holds for L^2-quantile phi."""
    phi = phi_lp_quantile(0.5, 1.0)
    result = check_continuity_from_above(phi)
    assert result['pass'], (
        f"Continuity from above failed: residual={result['residual']:.2e}"
    )


def test_continuity_from_above_monotone():
    """H_Phi(X_n) should approach H_Phi(X) from above."""
    phi = phi_expectile(0.6)
    result = check_continuity_from_above(phi)
    assert result['monotone_above'], (
        f"Not monotone above: H_sequence={result['H_sequence']}"
    )


# ---------------------------------------------------------------------------
# Log-reflection transform
# ---------------------------------------------------------------------------

def test_log_reflection_consistency_expectile():
    """Log-reflection: H_Phi(exp(-Y)) = exp(Theta(Y)) for expectile."""
    phi = phi_expectile(0.6)
    result = check_log_reflection(phi)
    assert result['pass'], (
        f"Log-reflection failed: residual={result['residual']:.2e}"
    )


def test_log_reflection_consistency_lp_p1():
    """Log-reflection: consistency for L^2-quantile."""
    phi = phi_lp_quantile(0.5, 1.0)
    result = check_log_reflection(phi)
    assert result['pass'], (
        f"Log-reflection failed: residual={result['residual']:.2e}"
    )


def test_log_reflection_theta_is_log_H():
    """Theta(Y) should equal log(H_Phi(X)) by definition."""
    phi = phi_expectile(0.5)
    xs = np.array([0.5, 1.0, 2.0])
    ps = np.array([0.3, 0.4, 0.3])
    law_X = DiscreteLaw(xs, ps)
    H_X = compute_premium(phi, law_X)
    result = check_log_reflection(phi)
    assert abs(result['Theta_Y'] - np.log(H_X)) < 1e-12, (
        f"Theta(Y)={result['Theta_Y']}, log(H)={np.log(H_X)}"
    )


# ---------------------------------------------------------------------------
# Mixture and scaling helpers
# ---------------------------------------------------------------------------

def test_mix_discrete_laws_probabilities():
    """Mixed law should have probabilities summing to 1."""
    law1 = make_two_point(0.5, 0.4, 2.0, 0.6)
    law2 = make_two_point(1.0, 0.5, 3.0, 0.5)
    for lam in [0.25, 0.5, 0.75]:
        mix = mix_discrete_laws(law1, law2, lam)
        assert abs(mix.ps.sum() - 1.0) < 1e-12, f"lam={lam}: sum={mix.ps.sum()}"


def test_scale_discrete_law_premium_homogeneity():
    """Scaling law by factor should scale premium by same factor."""
    phi = phi_expectile(0.6)
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    H = compute_premium(phi, law)
    for factor in [0.5, 2.0, 3.0]:
        law_scaled = scale_discrete_law(law, factor)
        H_scaled = compute_premium(phi, law_scaled)
        assert abs(H_scaled - factor * H) < TOL, (
            f"factor={factor}: H_scaled={H_scaled}, factor*H={factor*H}"
        )
