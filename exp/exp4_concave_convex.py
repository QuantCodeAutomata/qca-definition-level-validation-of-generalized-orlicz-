"""Experiment 4: Concave-Convex Generalized Orlicz Premia.

Validates the concave-convex subclass of generalized Orlicz premia:
    Phi(x) = 1 + alpha * Phi_1((x-1)_+) - (1-alpha) * Phi_2((x-1)_-)

Tests:
  1. First-order characterization equation
  2. Monotonicity in alpha, Phi_1, Phi_2
  3. Custom stochastic order (Proposition 16(c))
  4. L^{p,q}-quantile specialization (Corollary 17)
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, '/workspace/project')

from typing import Callable
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.laws import (
    DiscreteLaw, ContinuousLaw,
    make_two_point, make_three_point, make_constant, make_uniform
)
from src.phi_families import phi_concave_convex, validate_orlicz_conditions
from src.premium import compute_premium


# ---------------------------------------------------------------------------
# First-order equation helpers
# ---------------------------------------------------------------------------

def _pos(u: float) -> float:
    return max(u, 0.0)


def first_order_residual(
    phi1: Callable[[float], float],
    phi2: Callable[[float], float],
    alpha: float,
    law: DiscreteLaw | ContinuousLaw,
    k: float,
) -> float:
    """Evaluate the first-order balance equation at k.

    Computes:
        LHS - RHS = alpha * E[Phi_1((X-k)_+/k)] - (1-alpha) * E[Phi_2((k-X)_+/k)]

    At the premium k* this should equal zero.

    Parameters
    ----------
    phi1:
        Right-tail component callable on [0, infinity).
    phi2:
        Left-tail component callable on [0, infinity).
    alpha:
        Level in (0, 1).
    law:
        Probability law for X.
    k:
        Point at which to evaluate the equation.

    Returns
    -------
    float
        Residual LHS - RHS.
    """
    if k <= 0:
        return float('inf')
    lhs = alpha * law.expectation(lambda x: phi1(_pos(x - k) / k))
    rhs = (1.0 - alpha) * law.expectation(lambda x: phi2(_pos(k - x) / k))
    return lhs - rhs


def solve_first_order_equation(
    phi1: Callable[[float], float],
    phi2: Callable[[float], float],
    alpha: float,
    law: DiscreteLaw | ContinuousLaw,
    tol: float = 1e-12,
) -> float:
    """Find k solving alpha*E[Phi_1((X-k)_+/k)] = (1-alpha)*E[Phi_2((k-X)_+/k)].

    Parameters
    ----------
    phi1, phi2:
        Component callables.
    alpha:
        Level in (0, 1).
    law:
        Probability law.
    tol:
        Root-finding tolerance.

    Returns
    -------
    float
        The root k* of the first-order equation.
    """
    lo = max(law.support_bounds()[0], 1e-12)
    hi = law.esssup() * 2.0 + 1.0

    h = lambda k: first_order_residual(phi1, phi2, alpha, law, k)

    try:
        root = brentq(h, lo, hi, xtol=tol, rtol=tol, maxiter=1000)
        return float(root)
    except ValueError:
        # Scan for sign change
        ks = np.linspace(lo, hi, 500)
        vals = np.array([h(k) for k in ks])
        sign_changes = np.where(np.diff(np.sign(vals)))[0]
        if len(sign_changes) == 0:
            return float('nan')
        i = sign_changes[0]
        return float(brentq(h, ks[i], ks[i + 1], xtol=tol, rtol=tol, maxiter=1000))


# ---------------------------------------------------------------------------
# Custom order (Proposition 16(c))
# ---------------------------------------------------------------------------

def check_custom_order(
    phi1: Callable[[float], float],
    phi2: Callable[[float], float],
    law_X: DiscreteLaw | ContinuousLaw,
    law_Y: DiscreteLaw | ContinuousLaw,
    k_grid: np.ndarray | None = None,
) -> bool:
    """Check whether X preceq_{Phi1,Phi2} Y.

    The custom order (Proposition 16(c)) requires for all k > 0:
      (i)  E[Phi_1((X-k)_+/k)] <= E[Phi_1((Y-k)_+/k)]
      (ii) E[Phi_2((k-X)_+/k)] >= E[Phi_2((k-Y)_+/k)]

    Parameters
    ----------
    phi1, phi2:
        Component callables on [0, infinity).
    law_X, law_Y:
        Laws for X and Y.
    k_grid:
        Grid of k values to test. Defaults to 200 points in [0.01, 10].

    Returns
    -------
    bool
        True if both conditions hold for all k in k_grid.
    """
    if k_grid is None:
        k_grid = np.linspace(0.01, 10.0, 200)

    for k in k_grid:
        ex_x = law_X.expectation(lambda x: phi1(_pos(x - k) / k))
        ex_y = law_Y.expectation(lambda x: phi1(_pos(x - k) / k))
        if ex_x > ex_y + 1e-10:
            return False
        ey_x = law_X.expectation(lambda x: phi2(_pos(k - x) / k))
        ey_y = law_Y.expectation(lambda x: phi2(_pos(k - x) / k))
        if ey_x < ey_y - 1e-10:
            return False
    return True


def check_lpq_order(
    p: float,
    q: float,
    law_X: DiscreteLaw | ContinuousLaw,
    law_Y: DiscreteLaw | ContinuousLaw,
    k_grid: np.ndarray | None = None,
) -> bool:
    """Check whether X <=_{p,q} Y (L^{p,q} stochastic order from Corollary 17).

    The L^{p,q} order requires for all k > 0:
      (i)  E[(X-k)_+^p] <= E[(Y-k)_+^p]
      (ii) E[(k-X)_+^q] >= E[(k-Y)_+^q]

    Parameters
    ----------
    p, q:
        Exponents (p, q >= 1 for the corollary).
    law_X, law_Y:
        Laws for X and Y.
    k_grid:
        Grid of k values.

    Returns
    -------
    bool
        True if both conditions hold for all k in k_grid.
    """
    phi1 = lambda u: u ** p
    phi2 = lambda u: u ** q
    # The L^{p,q} order uses absolute deviations (not normalized by k)
    if k_grid is None:
        k_grid = np.linspace(0.01, 10.0, 200)

    for k in k_grid:
        ex_x = law_X.expectation(lambda x: _pos(x - k) ** p)
        ex_y = law_Y.expectation(lambda x: _pos(x - k) ** p)
        if ex_x > ex_y + 1e-10:
            return False
        ey_x = law_X.expectation(lambda x: _pos(k - x) ** q)
        ey_y = law_Y.expectation(lambda x: _pos(k - x) ** q)
        if ey_x < ey_y - 1e-10:
            return False
    return True


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment4() -> pd.DataFrame:
    """Run all Experiment 4 validation tests.

    Returns
    -------
    pd.DataFrame
        Results table with columns:
        [component_pair, alpha, law_name, premium, first_order_root,
         residual, order_test, order_holds, pass_fail]
    """
    records = []

    # Component function pairs
    component_pairs = [
        ('u^1, u^1',   lambda u: u,        lambda u: u,        'L1_1'),
        ('u^2, u^1',   lambda u: u**2,     lambda u: u,        'L2_1'),
        ('u^1, u^2',   lambda u: u,        lambda u: u**2,     'L1_2'),
        ('u^0.5,u^0.5',lambda u: u**0.5,   lambda u: u**0.5,  'L0.5_0.5'),
        ('u^2, u^2',   lambda u: u**2,     lambda u: u**2,     'L2_2'),
    ]

    alphas = [0.3, 0.5, 0.7]

    laws = [
        make_two_point(1.0, 0.4, 3.0, 0.6),
        make_three_point(0.5, 0.3, 1.5, 0.4, 2.5, 0.3),
        make_two_point(0.2, 0.5, 2.0, 0.5),
    ]
    law_names = ['TwoPoint(1.0,3.0)', 'ThreePoint(0.5,1.5,2.5)', 'TwoPoint(0.2,2.0)']

    TOL = 1e-7

    for (pair_name, phi1, phi2, pair_id), alpha, (law, law_name) in [
        (cp, a, (l, ln))
        for cp in component_pairs
        for a in alphas
        for l, ln in zip(laws, law_names)
    ]:
        phi_cc = phi_concave_convex(alpha, phi1, phi2)

        # Premium via infimum
        try:
            H = compute_premium(phi_cc, law, tol=1e-12)
        except RuntimeError:
            H = float('nan')

        # First-order root
        try:
            k_root = solve_first_order_equation(phi1, phi2, alpha, law, tol=1e-12)
        except Exception:
            k_root = float('nan')

        residual = abs(H - k_root) if (not np.isnan(H) and not np.isnan(k_root)) else float('nan')
        pass_fail = 'PASS' if (not np.isnan(residual) and residual < TOL) else 'FAIL'

        records.append({
            'component_pair': pair_name,
            'alpha': alpha,
            'law_name': law_name,
            'premium': H,
            'first_order_root': k_root,
            'residual': residual,
            'order_test': 'N/A',
            'order_holds': 'N/A',
            'pass_fail': pass_fail,
        })

    # -----------------------------------------------------------------------
    # Monotonicity in alpha test
    # -----------------------------------------------------------------------
    law_mono = make_two_point(1.0, 0.4, 3.0, 0.6)
    phi1_mono = lambda u: u
    phi2_mono = lambda u: u

    premiums_alpha = {}
    for alpha in [0.2, 0.3, 0.5, 0.7, 0.8]:
        phi_cc = phi_concave_convex(alpha, phi1_mono, phi2_mono)
        premiums_alpha[alpha] = compute_premium(phi_cc, law_mono)

    # Premium should be non-decreasing in alpha for phi1=phi2 (larger alpha weights right tail more)
    alpha_vals = sorted(premiums_alpha.keys())
    mono_ok = all(
        premiums_alpha[alpha_vals[i]] <= premiums_alpha[alpha_vals[i + 1]] + 1e-8
        for i in range(len(alpha_vals) - 1)
    )
    records.append({
        'component_pair': 'u^1, u^1',
        'alpha': 'grid(0.2..0.8)',
        'law_name': 'TwoPoint(1.0,3.0)',
        'premium': str({a: round(v, 6) for a, v in premiums_alpha.items()}),
        'first_order_root': 'N/A',
        'residual': 'N/A',
        'order_test': 'monotone_in_alpha',
        'order_holds': mono_ok,
        'pass_fail': 'PASS' if mono_ok else 'FAIL',
    })

    # -----------------------------------------------------------------------
    # Monotonicity in Phi_1 test: larger phi1 -> larger premium
    # -----------------------------------------------------------------------
    alpha_mono = 0.5
    law_m = make_two_point(1.0, 0.4, 3.0, 0.6)
    phi1_small = lambda u: u        # smaller
    phi1_large = lambda u: u + u**2 # larger (pointwise on u >= 0)
    phi2_fixed = lambda u: u

    H_small = compute_premium(phi_concave_convex(alpha_mono, phi1_small, phi2_fixed), law_m)
    H_large = compute_premium(phi_concave_convex(alpha_mono, phi1_large, phi2_fixed), law_m)
    mono_phi1_ok = H_small <= H_large + 1e-8

    records.append({
        'component_pair': 'phi1 order test',
        'alpha': alpha_mono,
        'law_name': 'TwoPoint(1.0,3.0)',
        'premium': f'H_small={H_small:.6f}, H_large={H_large:.6f}',
        'first_order_root': 'N/A',
        'residual': H_large - H_small,
        'order_test': 'phi1_small<=phi1_large => H_small<=H_large',
        'order_holds': mono_phi1_ok,
        'pass_fail': 'PASS' if mono_phi1_ok else 'FAIL',
    })

    # -----------------------------------------------------------------------
    # Custom order (Proposition 16(c)) implication test
    # -----------------------------------------------------------------------
    # X = TwoPoint(0.5, 0.6, 1.5, 0.4), Y = TwoPoint(1.0, 0.4, 2.0, 0.6)
    # Heuristically Y stochastically dominates X, so X preceq Y under phi1=phi2=id
    law_X = make_two_point(0.5, 0.6, 1.5, 0.4)
    law_Y = make_two_point(1.0, 0.4, 2.0, 0.6)
    phi1_ord = lambda u: u
    phi2_ord = lambda u: u

    k_grid = np.linspace(0.01, 5.0, 300)
    order_holds = check_custom_order(phi1_ord, phi2_ord, law_X, law_Y, k_grid)
    alpha_ord = 0.5
    phi_X = phi_concave_convex(alpha_ord, phi1_ord, phi2_ord)
    H_X = compute_premium(phi_X, law_X)
    H_Y = compute_premium(phi_X, law_Y)
    premium_order_ok = H_X <= H_Y + 1e-8

    records.append({
        'component_pair': 'u^1, u^1',
        'alpha': alpha_ord,
        'law_name': 'X=TP(0.5,1.5) vs Y=TP(1.0,2.0)',
        'premium': f'H(X)={H_X:.6f}, H(Y)={H_Y:.6f}',
        'first_order_root': 'N/A',
        'residual': H_Y - H_X,
        'order_test': 'X preceq Y => H(X)<=H(Y)',
        'order_holds': order_holds,
        'pass_fail': 'PASS' if (order_holds and premium_order_ok) else 'FAIL',
    })

    # -----------------------------------------------------------------------
    # L^{p,q} order (Corollary 17): p,q >= 1, X <=_{p,q} Y => H(X) <= H(Y)
    # -----------------------------------------------------------------------
    for p_test, q_test in [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0), (2.0, 2.0)]:
        from src.phi_families import phi_lpq_quantile
        # Use same X, Y pair
        lpq_order = check_lpq_order(p_test, q_test, law_X, law_Y, k_grid)
        phi_lpq = phi_lpq_quantile(0.5, p_test, q_test)
        H_lpq_X = compute_premium(phi_lpq, law_X)
        H_lpq_Y = compute_premium(phi_lpq, law_Y)
        lpq_premium_ok = (not lpq_order) or (H_lpq_X <= H_lpq_Y + 1e-8)

        records.append({
            'component_pair': f'L^{{{p_test},{q_test}}}-quantile',
            'alpha': 0.5,
            'law_name': 'X=TP(0.5,1.5) vs Y=TP(1.0,2.0)',
            'premium': f'H(X)={H_lpq_X:.6f}, H(Y)={H_lpq_Y:.6f}',
            'first_order_root': 'N/A',
            'residual': H_lpq_Y - H_lpq_X,
            'order_test': f'X <=_{{{p_test},{q_test}}} Y => H(X)<=H(Y)',
            'order_holds': lpq_order,
            'pass_fail': 'PASS' if lpq_premium_ok else 'FAIL',
        })

    df = pd.DataFrame(records)
    n_pass = (df['pass_fail'] == 'PASS').sum()
    n_total = len(df)
    print(f"\n=== Experiment 4 Summary ===")
    print(f"Passed: {n_pass}/{n_total}")
    print(df[['component_pair', 'alpha', 'law_name', 'residual', 'pass_fail']].to_string())
    return df


if __name__ == '__main__':
    os.makedirs('/workspace/project/results', exist_ok=True)
    df = run_experiment4()
    df.to_csv('/workspace/project/results/exp4_results.csv', index=False)
    print("\nResults saved to results/exp4_results.csv")
