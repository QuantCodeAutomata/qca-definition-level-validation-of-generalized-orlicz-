"""Experiment 2 — Core properties of the generalized Orlicz premium H_Phi.

Tests:
  1. Monotonicity (stochastic order preservation)
  2. Positive homogeneity H_Phi(cX) = c * H_Phi(X)
  3. Normalization H_Phi(c) = c for constants
  4. Law invariance (equal distributions -> equal premia)
  5. Threshold characterization H_Phi(X) <= 1 iff E[Phi(X)] <= 1
  6. Min-attainment: E[Phi(X / H_Phi(X))] ≈ 1
  7. Convexity equivalence (subadditivity for convex Phi)
  8. Positivity classification (three regimes)

Results are saved to /workspace/project/results/exp2_results.csv.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.laws import (
    DiscreteLaw,
    ContinuousLaw,
    make_constant,
    make_three_point,
    make_two_point,
    make_uniform,
    make_beta_scaled,
)
from src.phi_families import (
    phi_bounded_tail,
    phi_equivalent,
    phi_expectile,
    phi_lp_quantile,
    phi_quantile,
)
from src.premium import compute_premium

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 1e-8


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _row(property_name: str, description: str, value: float, expected: float,
         pass_fail: str | None = None) -> dict:
    residual = abs(value - expected) if expected is not None else float("nan")
    if pass_fail is None:
        pass_fail = "PASS" if residual <= TOL else "FAIL"
    return {
        "property": property_name,
        "description": description,
        "value": value,
        "expected": expected,
        "residual": residual,
        "pass_fail": pass_fail,
    }


# ---------------------------------------------------------------------------
# Test 1: Monotonicity
# ---------------------------------------------------------------------------

def _test_monotonicity(rows: list[dict]) -> None:
    """H_Phi(X) <= H_Phi(Y) whenever X <=_st Y (first-order stochastic dominance)."""
    # Build pairs where each point of X is dominated by corresponding point of Y
    pairs = [
        ("Const(0.5) <= Const(2.0)", make_constant(0.5), make_constant(2.0)),
        (
            "Two-pt{0.3:0.4,1.0:0.6} <= Two-pt{0.5:0.4,2.0:0.6}",
            make_two_point(0.3, 0.4, 1.0, 0.6),
            make_two_point(0.5, 0.4, 2.0, 0.6),
        ),
        (
            "Uniform[0,1] <= Uniform[0,3]",
            make_uniform(0.0, 1.0),
            make_uniform(0.0, 3.0),
        ),
        (
            "Three-pt small <= Three-pt large",
            make_three_point(0.1, 0.2, 0.5, 0.5, 1.0, 0.3),
            make_three_point(0.5, 0.2, 1.5, 0.5, 3.0, 0.3),
        ),
    ]
    phis = {
        "phi_quantile(0.5)": phi_quantile(0.5),
        "phi_expectile(0.7)": phi_expectile(0.7),
        "phi_lp(0.5,2.0)": phi_lp_quantile(0.5, 2.0),
    }

    for phi_name, phi in phis.items():
        for desc, law_x, law_y in pairs:
            H_x = compute_premium(phi, law_x)
            H_y = compute_premium(phi, law_y)
            ok = H_x <= H_y + TOL
            rows.append({
                "property": "Monotonicity",
                "description": f"{phi_name}: {desc}",
                "value": H_x,
                "expected": H_y,
                "residual": max(H_x - H_y, 0.0),
                "pass_fail": "PASS" if ok else "FAIL",
            })


# ---------------------------------------------------------------------------
# Test 2: Positive homogeneity
# ---------------------------------------------------------------------------

def _test_positive_homogeneity(rows: list[dict]) -> None:
    """H_Phi(c*X) = c * H_Phi(X) for any c >= 0."""
    base_laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
    }
    phis = {
        "phi_expectile(0.6)": phi_expectile(0.6),
        "phi_lp(0.7,2.0)": phi_lp_quantile(0.7, 2.0),
        "phi_quantile(0.4)": phi_quantile(0.4),
    }
    cs = [0.5, 2.0, 3.0]

    for law_name, law in base_laws.items():
        # Build scaled laws by rescaling support points
        xs_base = law.xs if isinstance(law, DiscreteLaw) else None
        ps_base = law.ps if isinstance(law, DiscreteLaw) else None

        for phi_name, phi in phis.items():
            H_base = compute_premium(phi, law)
            for c in cs:
                if isinstance(law, DiscreteLaw):
                    scaled_law = DiscreteLaw(xs_base * c, ps_base)
                else:
                    # ContinuousLaw: scale endpoints and density
                    a_new = law.a * c
                    b_new = law.b * c
                    # Density of cX is (1/c)*f_X(x/c)
                    orig_density = law._density
                    scaled_density = lambda x, _c=c: orig_density(x / _c) / _c
                    scaled_law = ContinuousLaw(a_new, b_new, scaled_density)
                H_scaled = compute_premium(phi, scaled_law)
                expected = c * H_base
                rows.append(
                    _row(
                        "Positive Homogeneity",
                        f"{phi_name}, {law_name}, c={c}: H(cX)=c*H(X)",
                        H_scaled,
                        expected,
                    )
                )


# ---------------------------------------------------------------------------
# Test 3: Normalization
# ---------------------------------------------------------------------------

def _test_normalization(rows: list[dict]) -> None:
    """H_Phi(c) = c for any standard Phi and constant c > 0."""
    phis = {
        "phi_quantile(0.3)": phi_quantile(0.3),
        "phi_quantile(0.7)": phi_quantile(0.7),
        "phi_expectile(0.4)": phi_expectile(0.4),
        "phi_expectile(0.8)": phi_expectile(0.8),
        "phi_lp(0.5,0.5)": phi_lp_quantile(0.5, 0.5),
        "phi_lp(0.5,2.0)": phi_lp_quantile(0.5, 2.0),
    }
    for c in [0.5, 1.0, 2.0, 5.0]:
        law = make_constant(c)
        for phi_name, phi in phis.items():
            H = compute_premium(phi, law)
            rows.append(_row("Normalization", f"{phi_name}, c={c}", H, c))


# ---------------------------------------------------------------------------
# Test 4: Law invariance
# ---------------------------------------------------------------------------

def _test_law_invariance(rows: list[dict]) -> None:
    """Two laws with the same distribution must give the same premium."""
    # Two-point law in two equivalent representations (same sorted support)
    law_a = make_two_point(0.5, 0.4, 2.0, 0.6)
    law_b = make_two_point(2.0, 0.6, 0.5, 0.4)  # reversed order, same distribution

    # Three-point: permuted
    law_c = make_three_point(0.2, 0.2, 1.0, 0.5, 3.0, 0.3)
    law_d = make_three_point(3.0, 0.3, 0.2, 0.2, 1.0, 0.5)

    phis = {
        "phi_expectile(0.6)": phi_expectile(0.6),
        "phi_lp(0.7,1.5)": phi_lp_quantile(0.7, 1.5),
    }
    for phi_name, phi in phis.items():
        Ha = compute_premium(phi, law_a)
        Hb = compute_premium(phi, law_b)
        rows.append(
            _row("Law Invariance", f"{phi_name}: two-pt permuted", Ha, Hb)
        )
        Hc = compute_premium(phi, law_c)
        Hd = compute_premium(phi, law_d)
        rows.append(
            _row("Law Invariance", f"{phi_name}: three-pt permuted", Hc, Hd)
        )


# ---------------------------------------------------------------------------
# Test 5: Threshold characterization
# ---------------------------------------------------------------------------

def _test_threshold_characterization(rows: list[dict]) -> None:
    """H_Phi(X) <= 1 iff E[Phi(X)] <= 1."""
    # We check: sign(H_Phi(X) - 1) == sign(E[Phi(X)] - 1)
    laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
        "Constant(0.7)": make_constant(0.7),
        "Constant(1.5)": make_constant(1.5),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
    }
    phis = {
        "phi_expectile(0.5)": phi_expectile(0.5),
        "phi_lp(0.5,2.0)": phi_lp_quantile(0.5, 2.0),
        "phi_quantile(0.6)": phi_quantile(0.6),
    }
    for law_name, law in laws.items():
        for phi_name, phi in phis.items():
            H = compute_premium(phi, law)
            E_phi = law.expectation(phi)
            # Check consistency: H <= 1 iff E[Phi(X)] <= 1
            H_le_1 = H <= 1.0 + TOL
            E_le_1 = E_phi <= 1.0 + TOL
            consistent = H_le_1 == E_le_1
            rows.append({
                "property": "Threshold Characterization",
                "description": f"{phi_name}, {law_name}: H={H:.6f}, E[Phi(X)]={E_phi:.6f}",
                "value": H,
                "expected": float(E_le_1),
                "residual": float(not consistent),
                "pass_fail": "PASS" if consistent else "FAIL",
            })


# ---------------------------------------------------------------------------
# Test 6: Min-attainment
# ---------------------------------------------------------------------------

def _test_min_attainment(rows: list[dict]) -> None:
    """E[Phi(X / H_Phi(X))] ≈ 1 (the infimum is attained)."""
    laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
        "Beta(2,3)x3": make_beta_scaled(2.0, 3.0, 3.0),
    }
    phis = {
        "phi_expectile(0.4)": phi_expectile(0.4),
        "phi_expectile(0.7)": phi_expectile(0.7),
        "phi_lp(0.5,2.0)": phi_lp_quantile(0.5, 2.0),
        "phi_lp(0.7,1.0)": phi_lp_quantile(0.7, 1.0),
    }
    for law_name, law in laws.items():
        for phi_name, phi in phis.items():
            H = compute_premium(phi, law)
            g_H = law.expectation(lambda x, k=H: phi(x / k))
            # g(H) should be = 1 (attainment) or just <= 1 (infimum)
            # The bisection gives k_high where g(k_high) <= 1 and g(k_high - eps) > 1
            # So g_H should be very close to 1 (within bisection tol = 1e-12)
            rows.append(
                _row(
                    "Min-Attainment",
                    f"{phi_name}, {law_name}: E[Phi(X/H)]≈1",
                    g_H,
                    1.0,
                )
            )


# ---------------------------------------------------------------------------
# Test 7: Convexity equivalence (subadditivity)
# ---------------------------------------------------------------------------

def _test_convexity_subadditivity(rows: list[dict]) -> None:
    """For convex Phi, H_Phi is subadditive: H_Phi(X+Y) <= H_Phi(X) + H_Phi(Y)."""
    # X and Y are independent two-point laws
    # X+Y is the sum law (4 atoms)
    x_pts = np.array([0.5, 2.0])
    x_ps = np.array([0.4, 0.6])
    y_pts = np.array([0.2, 1.5])
    y_ps = np.array([0.3, 0.7])

    # Build X+Y law
    xy_pts = (x_pts[:, None] + y_pts[None, :]).ravel()
    xy_ps = (x_ps[:, None] * y_ps[None, :]).ravel()
    law_x = DiscreteLaw(x_pts, x_ps)
    law_y = DiscreteLaw(y_pts, y_ps)
    law_xy = DiscreteLaw(xy_pts, xy_ps)

    # Globally convex Phi families: phi_lp(alpha, p=1) is globally convex when
    # alpha >= 0.5 (piecewise-linear with nondecreasing slopes alpha > 1-alpha).
    # phi_lp(alpha, p) with p != 1 is NOT globally convex:
    #   - p > 1: convex for x > 1, CONCAVE for x < 1  --> superadditivity possible
    #   - p < 1: concave for x > 1, convex for x < 1  --> subadditivity not guaranteed
    convex_phis = {
        "phi_lp(0.7,1.0)_convex": phi_lp_quantile(0.7, 1.0),
        "phi_expectile(0.7)_convex": phi_expectile(0.7),
        "phi_expectile(0.6)_convex": phi_expectile(0.6),
    }
    # Non-convex Phi families; subadditivity may be violated
    nonconvex_phis = {
        "phi_lp(0.7,0.5)_nonconvex": phi_lp_quantile(0.7, 0.5),
        "phi_lp(0.9,0.3)_nonconvex": phi_lp_quantile(0.9, 0.3),
        "phi_lp(0.5,2.0)_nonconvex": phi_lp_quantile(0.5, 2.0),
    }

    for phi_name, phi in convex_phis.items():
        H_x = compute_premium(phi, law_x)
        H_y = compute_premium(phi, law_y)
        H_xy = compute_premium(phi, law_xy)
        bound = H_x + H_y
        ok = H_xy <= bound + TOL
        rows.append({
            "property": "Convexity / Subadditivity",
            "description": f"{phi_name}: H(X+Y)={H_xy:.6f} <= H(X)+H(Y)={bound:.6f}",
            "value": H_xy,
            "expected": bound,
            "residual": max(H_xy - bound, 0.0),
            "pass_fail": "PASS" if ok else "FAIL",
        })

    for phi_name, phi in nonconvex_phis.items():
        H_x = compute_premium(phi, law_x)
        H_y = compute_premium(phi, law_y)
        H_xy = compute_premium(phi, law_xy)
        bound = H_x + H_y
        violated = H_xy > bound + TOL
        rows.append({
            "property": "Non-Convexity / Superadditivity",
            "description": (
                f"{phi_name}: H(X+Y)={H_xy:.6f}, H(X)+H(Y)={bound:.6f}, "
                f"violation={'YES' if violated else 'NO'}"
            ),
            "value": H_xy,
            "expected": bound,
            "residual": H_xy - bound,
            "pass_fail": "OBSERVED" if violated else "NOT-OBSERVED",
        })


# ---------------------------------------------------------------------------
# Test 8: Positivity classification
# ---------------------------------------------------------------------------

def _test_positivity(rows: list[dict]) -> None:
    """Classify H_Phi(X) into three positivity regimes.

    Regime A (unbounded Phi, P(X>0)>0): H_Phi(X) > 0.
    Regime B (bounded Phi, sup*P(X>0) + Phi(0)*P(X=0) <= 1): H_Phi(X) = 0.
    Regime C (bounded Phi, E[Phi(X)] may exceed 1): H_Phi(X) > 0.
    """
    phi_unb = phi_expectile(0.7)  # unbounded Phi
    phi_bnd = phi_bounded_tail(0.5)  # sup = 1.5, Phi(0) = 0.5

    # Regime A: unbounded Phi, P(X > 0) > 0  -> H_Phi > 0
    law_a = make_two_point(0.0, 0.4, 2.0, 0.6)
    H_a = compute_premium(phi_unb, law_a)
    rows.append({
        "property": "Positivity Regime A",
        "description": "Unbounded Phi, P(X>0)=0.6: H_Phi > 0",
        "value": H_a,
        "expected": float("nan"),
        "residual": float("nan"),
        "pass_fail": "PASS" if H_a > TOL else "FAIL",
    })

    # Regime B: bounded Phi, large mass at 0, sup(Phi)*P(X>0)+Phi(0)*P(X=0) <= 1
    # phi_bounded_tail(0.5): Phi(0)=0.5, sup=1.5
    # For X = {0:0.6, 1.5:0.4}: max E[Phi(X/k)] <= 0.6*0.5 + 0.4*1.5 = 0.3+0.6=0.9 <= 1
    law_b = make_two_point(0.0, 0.6, 1.5, 0.4)
    H_b = compute_premium(phi_bnd, law_b)
    rows.append({
        "property": "Positivity Regime B",
        "description": "Bounded Phi (sup=1.5), P(X=0)=0.6: H_Phi ≈ 0",
        "value": H_b,
        "expected": 0.0,
        "residual": H_b,
        "pass_fail": "PASS" if H_b < 1e-8 else "FAIL",
    })

    # Regime C: bounded Phi, law with large values -> H_Phi > 0
    # For X = Uniform[0,3] with phi_bounded_tail(0.5), at k=1:
    # E[Phi(X)] = integral_0^1 (0.5+0.5x)/3 dx + integral_1^3 (1+0.5*(x-1)/x)/3 dx
    law_c = make_uniform(0.0, 3.0)
    H_c = compute_premium(phi_bnd, law_c)
    rows.append({
        "property": "Positivity Regime C",
        "description": "Bounded Phi (sup=1.5), Uniform[0,3]: H_Phi > 0",
        "value": H_c,
        "expected": float("nan"),
        "residual": float("nan"),
        "pass_fail": "PASS" if H_c > TOL else "FAIL",
    })

    # Regime A extra: X = 0 a.s. -> H_Phi = 0 regardless of Phi
    law_zero = make_constant(0.0)
    H_zero_unb = compute_premium(phi_unb, law_zero)
    H_zero_bnd = compute_premium(phi_bnd, law_zero)
    rows.append({
        "property": "Positivity Regime A (X=0)",
        "description": "X=0 a.s.: H_Phi=0 for any Phi",
        "value": H_zero_unb,
        "expected": 0.0,
        "residual": H_zero_unb,
        "pass_fail": "PASS" if H_zero_unb < 1e-8 else "FAIL",
    })
    rows.append({
        "property": "Positivity Regime A (X=0, bounded)",
        "description": "X=0 a.s.: H_bounded_Phi=0",
        "value": H_zero_bnd,
        "expected": 0.0,
        "residual": H_zero_bnd,
        "pass_fail": "PASS" if H_zero_bnd < 1e-8 else "FAIL",
    })


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment2() -> pd.DataFrame:
    """Run Experiment 2 and return results as a DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns: property, description, value, expected, residual, pass_fail.
    """
    rows: list[dict] = []

    print("Testing monotonicity...")
    _test_monotonicity(rows)

    print("Testing positive homogeneity...")
    _test_positive_homogeneity(rows)

    print("Testing normalization...")
    _test_normalization(rows)

    print("Testing law invariance...")
    _test_law_invariance(rows)

    print("Testing threshold characterization...")
    _test_threshold_characterization(rows)

    print("Testing min-attainment...")
    _test_min_attainment(rows)

    print("Testing convexity / subadditivity...")
    _test_convexity_subadditivity(rows)

    print("Testing positivity regimes...")
    _test_positivity(rows)

    df = pd.DataFrame(
        rows,
        columns=["property", "description", "value", "expected", "residual", "pass_fail"],
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "exp2_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = run_experiment2()

    n_pass = (df["pass_fail"] == "PASS").sum()
    n_fail = (df["pass_fail"] == "FAIL").sum()
    n_total = len(df)

    print(f"\n{'='*70}")
    print(f"Experiment 2 Summary: {n_pass}/{n_total} strict PASS, {n_fail} FAIL")
    print(f"{'='*70}")

    if n_fail > 0:
        print("\nFailed cases:")
        fail_df = df[df["pass_fail"] == "FAIL"][
            ["property", "description", "value", "expected", "residual"]
        ]
        print(fail_df.to_string(index=False))
    else:
        print("All deterministic tests passed.")

    # Print full results grouped by property
    print("\nResults by property:")
    for prop in df["property"].unique():
        sub = df[df["property"] == prop]
        n_p = (sub["pass_fail"] == "PASS").sum()
        n_f = (sub["pass_fail"] == "FAIL").sum()
        print(f"  {prop}: {n_p} PASS, {n_f} FAIL, "
              f"{len(sub) - n_p - n_f} other")
