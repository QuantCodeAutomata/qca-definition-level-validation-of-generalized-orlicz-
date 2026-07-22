"""Tests for Experiment 1: Definition-Level Validation of Generalized Orlicz Premia."""

import sys
sys.path.insert(0, '/workspace/project')

import pytest
import numpy as np

from src.laws import (
    DiscreteLaw, make_two_point, make_three_point, make_constant,
    make_uniform, make_beta_scaled
)
from src.phi_families import (
    phi_quantile, phi_expectile, phi_lp_quantile, phi_equivalent,
    validate_orlicz_conditions
)
from src.premium import (
    compute_premium, compute_expectile, compute_lp_quantile, compute_left_quantile
)

TOL_DISCRETE = 1e-8
TOL_CONTINUOUS = 1e-6


# ---------------------------------------------------------------------------
# Validate Orlicz conditions
# ---------------------------------------------------------------------------

def test_validate_orlicz_quantile():
    """Quantile Phi_alpha must satisfy all generalized Orlicz conditions."""
    for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
        result = validate_orlicz_conditions(phi_quantile(alpha))
        assert result['nondecreasing'], f"phi_quantile({alpha}) not nondecreasing"
        assert result['below_one_at_one'], f"phi_quantile({alpha}) > 1 at x<=1"
        assert result['above_one_after_one'], f"phi_quantile({alpha}) <= 1 at x>1"


def test_validate_orlicz_expectile():
    """Expectile Phi_alpha must satisfy all generalized Orlicz conditions."""
    for alpha in [0.2, 0.4, 0.5, 0.6, 0.8]:
        result = validate_orlicz_conditions(phi_expectile(alpha))
        assert result['passed'], f"phi_expectile({alpha}) failed: {result['violations']}"


def test_validate_orlicz_lp_quantile():
    """L^{p+1}-quantile Phi must satisfy generalized Orlicz conditions."""
    for alpha in [0.3, 0.5, 0.7]:
        for p in [0.5, 1.0, 2.0]:
            result = validate_orlicz_conditions(phi_lp_quantile(alpha, p))
            assert result['passed'], f"phi_lp_quantile(a={alpha},p={p}) failed: {result['violations']}"


# ---------------------------------------------------------------------------
# Example 2: Quantile recovery
# ---------------------------------------------------------------------------

def test_discrete_quantile_recovery_two_point():
    """H_Phi_quantile should recover the left quantile on a two-point law."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    for alpha in [0.3, 0.4, 0.6, 0.7]:
        phi = phi_quantile(alpha)
        H = compute_premium(phi, law)
        q = compute_left_quantile(law, alpha)
        assert abs(H - q) < TOL_DISCRETE, (
            f"alpha={alpha}: H={H}, q={q}, |diff|={abs(H-q)}"
        )


def test_discrete_quantile_recovery_three_point():
    """Quantile recovery on a three-point law."""
    law = make_three_point(0.2, 0.2, 1.0, 0.5, 3.0, 0.3)
    for alpha in [0.1, 0.2, 0.5, 0.7, 0.9]:
        phi = phi_quantile(alpha)
        H = compute_premium(phi, law)
        q = compute_left_quantile(law, alpha)
        assert abs(H - q) < TOL_DISCRETE, (
            f"alpha={alpha}: H={H}, q={q}, |diff|={abs(H-q)}"
        )


def test_continuous_quantile_recovery_uniform():
    """Quantile recovery on Uniform[0, 3]."""
    law = make_uniform(0.0, 3.0)
    for alpha in [0.3, 0.5, 0.7]:
        phi = phi_quantile(alpha)
        H = compute_premium(phi, law)
        q = compute_left_quantile(law, alpha)
        assert abs(H - q) < TOL_CONTINUOUS, (
            f"alpha={alpha}: H={H}, q={q}, |diff|={abs(H-q)}"
        )


# ---------------------------------------------------------------------------
# Example 3: Expectile recovery
# ---------------------------------------------------------------------------

def test_expectile_recovery_discrete_two_point():
    """H_phi_expectile should match compute_expectile on a two-point law."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    for alpha in [0.2, 0.4, 0.6, 0.8]:
        phi = phi_expectile(alpha)
        H = compute_premium(phi, law)
        e = compute_expectile(law, alpha)
        assert abs(H - e) < TOL_DISCRETE, (
            f"alpha={alpha}: H={H}, e={e}, |diff|={abs(H-e)}"
        )


def test_expectile_recovery_three_point():
    """Expectile recovery on a three-point law."""
    law = make_three_point(0.2, 0.2, 1.0, 0.5, 3.0, 0.3)
    for alpha in [0.3, 0.5, 0.7]:
        phi = phi_expectile(alpha)
        H = compute_premium(phi, law)
        e = compute_expectile(law, alpha)
        assert abs(H - e) < TOL_DISCRETE, (
            f"alpha={alpha}: H={H}, e={e}, |diff|={abs(H-e)}"
        )


def test_expectile_recovery_continuous():
    """Expectile recovery on Uniform[0, 3]."""
    law = make_uniform(0.0, 3.0)
    for alpha in [0.4, 0.6]:
        phi = phi_expectile(alpha)
        H = compute_premium(phi, law)
        e = compute_expectile(law, alpha)
        assert abs(H - e) < TOL_CONTINUOUS, (
            f"alpha={alpha}: H={H}, e={e}, |diff|={abs(H-e)}"
        )


# ---------------------------------------------------------------------------
# Example 4: L^{p+1}-quantile recovery
# ---------------------------------------------------------------------------

def test_lp_quantile_recovery_p1_is_expectile():
    """L^{p+1}-quantile with p=1 should match expectile."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    for alpha in [0.3, 0.6]:
        H_lp = compute_premium(phi_lp_quantile(alpha, 1.0), law)
        e = compute_expectile(law, alpha)
        assert abs(H_lp - e) < TOL_DISCRETE, (
            f"alpha={alpha}: H_lp={H_lp}, e={e}"
        )


def test_lp_quantile_recovery_various_p():
    """H_phi_lp should match compute_lp_quantile for various p."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    for alpha in [0.3, 0.5, 0.7]:
        for p in [0.5, 1.0, 2.0]:
            phi = phi_lp_quantile(alpha, p)
            H = compute_premium(phi, law)
            z = compute_lp_quantile(law, alpha, p)
            assert abs(H - z) < TOL_DISCRETE, (
                f"alpha={alpha}, p={p}: H={H}, z={z}, |diff|={abs(H-z)}"
            )


def test_lp_quantile_recovery_three_point():
    """L^{p+1}-quantile recovery on three-point law."""
    law = make_three_point(0.2, 0.2, 1.0, 0.5, 3.0, 0.3)
    for p in [0.5, 2.0]:
        phi = phi_lp_quantile(0.5, p)
        H = compute_premium(phi, law)
        z = compute_lp_quantile(law, 0.5, p)
        assert abs(H - z) < TOL_DISCRETE, (
            f"p={p}: H={H}, z={z}, |diff|={abs(H-z)}"
        )


# ---------------------------------------------------------------------------
# Equivalence invariance
# ---------------------------------------------------------------------------

def test_equivalence_invariance():
    """Equivalent Phi with c>0 should give the same premium."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    base_phies = [
        ('expectile_0.6', phi_expectile(0.6)),
        ('lp_quantile_0.5_1', phi_lp_quantile(0.5, 1.0)),
        ('lp_quantile_0.5_2', phi_lp_quantile(0.5, 2.0)),
    ]
    c_values = [0.3, 2.0, 5.0]

    for name, base_phi in base_phies:
        H_base = compute_premium(base_phi, law)
        for c in c_values:
            phi_eq = phi_equivalent(base_phi, c)
            H_eq = compute_premium(phi_eq, law)
            assert abs(H_eq - H_base) < TOL_DISCRETE, (
                f"{name}, c={c}: H_base={H_base}, H_eq={H_eq}, |diff|={abs(H_eq-H_base)}"
            )


# ---------------------------------------------------------------------------
# Constant law normalization
# ---------------------------------------------------------------------------

def test_constant_law_normalization():
    """H_Phi(c) = c for constants under all three phi families."""
    for c in [0.3, 0.5, 1.0, 2.0, 3.0]:
        law = make_constant(c)
        for alpha in [0.3, 0.5, 0.7]:
            # Quantile
            H_q = compute_premium(phi_quantile(alpha), law)
            assert abs(H_q - c) < 1e-9, f"Constant({c}), quantile phi: H={H_q}"
            # Expectile
            H_e = compute_premium(phi_expectile(alpha), law)
            assert abs(H_e - c) < 1e-9, f"Constant({c}), expectile phi: H={H_e}"
            # L^{p+1}-quantile
            H_lp = compute_premium(phi_lp_quantile(alpha, 2.0), law)
            assert abs(H_lp - c) < 1e-9, f"Constant({c}), lp phi: H={H_lp}"


# ---------------------------------------------------------------------------
# Edge case: mass at zero
# ---------------------------------------------------------------------------

def test_edge_mass_at_zero():
    """Distributions with mass at 0 should still produce valid premiums."""
    law = make_two_point(0.0, 0.5, 2.0, 0.5)
    for alpha in [0.3, 0.7]:
        phi = phi_expectile(alpha)
        H = compute_premium(phi, law)
        assert H >= 0, f"alpha={alpha}: H={H} < 0"
        assert np.isfinite(H), f"alpha={alpha}: H={H} is not finite"


def test_edge_all_mass_at_zero():
    """Degenerate law at 0 should give premium 0."""
    law = make_constant(0.0)
    for alpha in [0.3, 0.7]:
        H = compute_premium(phi_expectile(alpha), law)
        assert H == 0.0, f"Constant(0): H={H}"


# ---------------------------------------------------------------------------
# Value bounds
# ---------------------------------------------------------------------------

def test_premium_within_support():
    """Premium should be within [ess_inf, ess_sup] of the support."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    for alpha in [0.3, 0.5, 0.7]:
        phi = phi_lp_quantile(alpha, 1.5)
        H = compute_premium(phi, law)
        lo, hi = law.support_bounds()
        assert lo <= H <= hi + 1e-8, (
            f"alpha={alpha}: H={H} outside [{lo}, {hi}]"
        )
