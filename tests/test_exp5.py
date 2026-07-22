"""Tests for Experiment 5: GA-Convexity and GG-Convexity."""

import sys
sys.path.insert(0, '/workspace/project')

import pytest
import numpy as np

from src.laws import DiscreteLaw, make_two_point, make_three_point
from src.phi_families import phi_expectile, phi_lp_quantile
from src.premium import compute_premium
from exp.exp5_ga_gg_convexity import (
    ga_convexity_residual, check_ga_convexity, derivative_ga_criterion,
    gg_convexity_residual, make_geometric_mixture_law
)

TOL_GA = 1e-7
TOL_GG = 1e-6


# ---------------------------------------------------------------------------
# GA-convexity tests
# ---------------------------------------------------------------------------

def test_ga_convexity_expectile_alpha_half():
    """Expectile with alpha=0.5 should be GA-convex."""
    phi = phi_expectile(0.5)
    result = check_ga_convexity(
        phi,
        x_grid=np.linspace(0.3, 3.0, 20),
        y_grid=np.linspace(0.3, 3.0, 20),
        lambdas=[0.25, 0.5, 0.75],
    )
    assert result['is_ga_convex'], (
        f"expectile(0.5) should be GA-convex; max_residual={result['max_residual']}"
    )


def test_ga_convexity_expectile_alpha_07():
    """Expectile with alpha=0.7 should be GA-convex."""
    phi = phi_expectile(0.7)
    result = check_ga_convexity(
        phi,
        x_grid=np.linspace(0.3, 3.0, 20),
        y_grid=np.linspace(0.3, 3.0, 20),
        lambdas=[0.5],
    )
    assert result['is_ga_convex'], (
        f"expectile(0.7) should be GA-convex; max_residual={result['max_residual']}"
    )


def test_ga_convexity_lp_p2_is_not_ga_convex():
    """L^{p+1} with p=2 is NOT GA-convex (derivative criterion fails on x in (0.5, 1)).

    Derivative criterion: x*Phi''(x)+Phi'(x) = (1-alpha)*p*(1-x)^{p-2}*(1-xp)
    which is negative for x in (1/p, 1) = (0.5, 1) when p=2.
    """
    phi = phi_lp_quantile(0.5, 2.0)
    # The GA convexity test on a grid including x in (0.5, 1) must find violations
    result = check_ga_convexity(
        phi,
        x_grid=np.linspace(0.3, 3.0, 20),
        y_grid=np.linspace(0.3, 3.0, 20),
        lambdas=[0.5],
    )
    # The function is NOT GA-convex: we expect violations
    assert not result['is_ga_convex'], (
        f"L^3-quantile (p=2) should NOT be GA-convex; max_residual={result['max_residual']}"
    )


def test_ga_residual_sign():
    """GA-convexity residual should be <= 0 for GA-convex Phi at all tested points."""
    phi = phi_lp_quantile(0.5, 1.0)
    x_grid = np.linspace(0.5, 2.0, 10)
    y_grid = np.linspace(0.5, 2.0, 10)
    for lam in [0.3, 0.7]:
        for x in x_grid:
            for y in y_grid:
                r = ga_convexity_residual(phi, x, y, lam)
                assert r <= TOL_GA, (
                    f"GA residual={r} > {TOL_GA} at x={x}, y={y}, lam={lam}"
                )


# ---------------------------------------------------------------------------
# Derivative criterion tests
# ---------------------------------------------------------------------------

def test_derivative_ga_criterion_lp_p1():
    """L^{p+1} with p=1 (expectile) satisfies derivative GA criterion."""
    phi = phi_lp_quantile(0.5, 1.0)
    result = derivative_ga_criterion(phi, x_grid=np.linspace(0.2, 4.0, 100))
    assert result['all_nonneg'], (
        f"Derivative criterion failed for L^2-quantile; min_D={result['min_D']}"
    )


def test_derivative_ga_criterion_lp_p2_fails():
    """L^{p+1} with p=2 fails the derivative GA criterion on x in (0.5, 1).

    D(x) = x*Phi''(x)+Phi'(x) < 0 for x in (0.5, 1) when p=2.
    """
    phi = phi_lp_quantile(0.5, 2.0)
    # Test on (0.5, 1) where the criterion must fail
    result = derivative_ga_criterion(phi, x_grid=np.linspace(0.52, 0.98, 50))
    assert not result['all_nonneg'], (
        f"Expected derivative criterion failure for p=2 on (0.5,1); min_D={result['min_D']}"
    )
    assert result['min_D'] < 0, f"min_D={result['min_D']} expected < 0"


# ---------------------------------------------------------------------------
# GG-convexity tests
# ---------------------------------------------------------------------------

def test_gg_convexity_expectile():
    """GA-convex expectile should yield GG-convex premium."""
    phi = phi_expectile(0.6)
    law_X = make_two_point(0.5, 0.4, 2.0, 0.6)
    law_Y = make_two_point(1.0, 0.5, 3.0, 0.5)

    for lam in [0.25, 0.5, 0.75]:
        res = gg_convexity_residual(phi, law_X, law_Y, lam)
        assert res <= TOL_GG, (
            f"GG residual={res} > {TOL_GG} at lam={lam}"
        )


def test_gg_convexity_lp_p1():
    """L^{p+1} with p=1 (GA-convex) should satisfy GG-convexity."""
    phi = phi_lp_quantile(0.5, 1.0)
    law_X = make_two_point(0.5, 0.4, 2.0, 0.6)
    law_Y = make_two_point(0.8, 0.5, 1.5, 0.5)

    for lam in [0.5]:
        res = gg_convexity_residual(phi, law_X, law_Y, lam)
        assert res <= TOL_GG, f"GG residual={res} at lam={lam}"


def test_gg_convexity_lp_p2():
    """L^{p+1} with p=2 (GA-convex) should satisfy GG-convexity."""
    phi = phi_lp_quantile(0.5, 2.0)
    law_X = make_two_point(0.5, 0.4, 2.0, 0.6)
    law_Y = make_two_point(0.8, 0.5, 1.5, 0.5)

    for lam in [0.5]:
        res = gg_convexity_residual(phi, law_X, law_Y, lam)
        assert res <= TOL_GG, f"GG residual={res} at lam={lam}"


# ---------------------------------------------------------------------------
# Geometric mixture law construction
# ---------------------------------------------------------------------------

def test_geometric_mixture_normalization():
    """Geometric mixture law probabilities should sum to 1."""
    law_X = make_two_point(0.5, 0.4, 2.0, 0.6)
    law_Y = make_two_point(1.0, 0.5, 3.0, 0.5)
    for lam in [0.25, 0.5, 0.75]:
        law_Z = make_geometric_mixture_law(law_X, law_Y, lam)
        assert abs(law_Z.ps.sum() - 1.0) < 1e-12, (
            f"lam={lam}: probabilities sum={law_Z.ps.sum()}"
        )


def test_geometric_mixture_support_positive():
    """Geometric mixture of strictly positive laws should remain positive."""
    law_X = make_two_point(0.5, 0.4, 2.0, 0.6)
    law_Y = make_two_point(1.0, 0.5, 3.0, 0.5)
    law_Z = make_geometric_mixture_law(law_X, law_Y, 0.5)
    assert np.all(law_Z.xs > 0), f"Non-positive support: {law_Z.xs}"


# ---------------------------------------------------------------------------
# GG-convexity property value bounds
# ---------------------------------------------------------------------------

def test_gg_residual_is_finite():
    """GG-convexity residual should be finite."""
    phi = phi_expectile(0.5)
    law_X = make_two_point(0.3, 0.5, 1.5, 0.5)
    law_Y = make_two_point(0.5, 0.4, 2.0, 0.6)
    res = gg_convexity_residual(phi, law_X, law_Y, 0.5)
    assert np.isfinite(res), f"GG residual not finite: {res}"
