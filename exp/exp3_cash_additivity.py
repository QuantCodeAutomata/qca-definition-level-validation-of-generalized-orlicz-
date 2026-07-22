"""Experiment 3 — Cash-additivity, L^{p,q}-families, and subadditivity.

Tests:
  1. Cash-additivity of L^{p+1}-quantile premia (R_cash ≈ 0)
  2. Cash-additivity violation for L^{p,q} premia with p ≠ q
  3. Collapse of L^{p+1}-quantile to expectile at p = 1
  4. L^{p,q} premium subadditivity / superadditivity regimes

Results saved to /workspace/project/results/exp3_results.csv.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.laws import (
    DiscreteLaw,
    make_three_point,
    make_two_point,
    make_uniform,
    make_beta_scaled,
)
from src.phi_families import (
    phi_expectile,
    phi_lp_quantile,
    phi_lpq_quantile,
)
from src.premium import (
    compute_expectile,
    compute_lp_quantile,
    compute_premium,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TOL_DISCRETE = 1e-10
TOL_CONTINUOUS = 1e-8


# ---------------------------------------------------------------------------
# Helper: shift a discrete or continuous law by +c
# ---------------------------------------------------------------------------

def _shift_law(law, c: float):
    """Return the law of X + c given a DiscreteLaw."""
    if not isinstance(law, DiscreteLaw):
        raise TypeError("_shift_law only supports DiscreteLaw.")
    return DiscreteLaw(law.xs + c, law.ps)


# ---------------------------------------------------------------------------
# Test 1: Cash-additivity of L^{p+1} family
# ---------------------------------------------------------------------------

def _test_lp_cash_additivity(rows: list[dict]) -> None:
    """R_cash = |H_Phi(X+c) - H_Phi(X) - c| should be ≈ 0 for phi_lp_quantile."""
    base_laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
    }
    alphas = [0.3, 0.5, 0.7]
    ps = [0.5, 1.0, 2.0]
    cs = [0.5, 1.0, 2.0]

    for law_name, law in base_laws.items():
        for alpha in alphas:
            for p in ps:
                phi = phi_lp_quantile(alpha, p)
                H_base = compute_premium(phi, law)
                for c in cs:
                    shifted_law = _shift_law(law, c)
                    H_shifted = compute_premium(phi, shifted_law)
                    R_cash = abs(H_shifted - H_base - c)
                    tol = TOL_DISCRETE
                    rows.append({
                        "test": "L^{p+1} Cash-Additivity",
                        "phi_desc": f"phi_lp(alpha={alpha}, p={p})",
                        "law_name": law_name,
                        "shift_c": c,
                        "H_Phi_X": H_base,
                        "H_Phi_Xc": H_shifted,
                        "R_cash": R_cash,
                        "pass_fail": "PASS" if R_cash <= tol else "FAIL",
                    })


def _test_quantile_cash_additivity(rows: list[dict]) -> None:
    """Quantile Phi is also cash-additive: H_Phi_alpha(X+c) = H_Phi_alpha(X) + c."""
    law = make_two_point(0.5, 0.4, 2.0, 0.6)
    law3 = make_three_point(0.2, 0.2, 1.0, 0.5, 3.0, 0.3)
    cs = [0.5, 1.0, 2.0]
    alphas = [0.3, 0.5, 0.7]

    for law_name, base_law in [("Two-pt", law), ("Three-pt", law3)]:
        from src.phi_families import phi_quantile
        for alpha in alphas:
            phi = phi_quantile(alpha)
            H_base = compute_premium(phi, base_law)
            for c in cs:
                shifted_law = _shift_law(base_law, c)
                H_shifted = compute_premium(phi, shifted_law)
                R_cash = abs(H_shifted - H_base - c)
                rows.append({
                    "test": "Quantile Cash-Additivity",
                    "phi_desc": f"phi_quantile(alpha={alpha})",
                    "law_name": law_name,
                    "shift_c": c,
                    "H_Phi_X": H_base,
                    "H_Phi_Xc": H_shifted,
                    "R_cash": R_cash,
                    "pass_fail": "PASS" if R_cash <= TOL_DISCRETE else "FAIL",
                })


# ---------------------------------------------------------------------------
# Test 2: Cash-additivity violation for L^{p,q} with p ≠ q
# ---------------------------------------------------------------------------

def _test_lpq_cash_additivity_violation(rows: list[dict]) -> None:
    """For phi_lpq_quantile with p != q, cash-additivity should fail (R_cash > 0)."""
    base_laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
    }
    # Pairs (p, q) with p != q that are likely to produce a visible violation
    pq_pairs = [(2.0, 0.5), (0.5, 2.0), (3.0, 1.0), (1.0, 3.0)]
    alphas = [0.4, 0.6, 0.8]
    cs = [1.0, 2.0]

    for law_name, law in base_laws.items():
        for alpha in alphas:
            for p, q in pq_pairs:
                phi = phi_lpq_quantile(alpha, p, q)
                H_base = compute_premium(phi, law)
                for c in cs:
                    shifted_law = _shift_law(law, c)
                    H_shifted = compute_premium(phi, shifted_law)
                    R_cash = abs(H_shifted - H_base - c)
                    # For p != q we expect violation (R_cash > 0)
                    observed_violation = R_cash > TOL_DISCRETE
                    rows.append({
                        "test": "L^{p,q} Cash-Additivity Violation",
                        "phi_desc": f"phi_lpq(alpha={alpha}, p={p}, q={q})",
                        "law_name": law_name,
                        "shift_c": c,
                        "H_Phi_X": H_base,
                        "H_Phi_Xc": H_shifted,
                        "R_cash": R_cash,
                        "pass_fail": "VIOLATION" if observed_violation else "NO-VIOLATION",
                    })


# ---------------------------------------------------------------------------
# Test 3: Collapse to expectile at p = 1
# ---------------------------------------------------------------------------

def _test_collapse_to_expectile(rows: list[dict]) -> None:
    """phi_lp_quantile(alpha, 1) == phi_expectile(alpha) so H values coincide."""
    laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
        "Beta(2,3)x3": make_beta_scaled(2.0, 3.0, 3.0),
    }
    alphas = [0.3, 0.5, 0.7, 0.9]

    for law_name, law in laws.items():
        for alpha in alphas:
            phi_lp1 = phi_lp_quantile(alpha, 1.0)
            phi_exp = phi_expectile(alpha)
            H_lp1 = compute_premium(phi_lp1, law)
            H_exp = compute_premium(phi_exp, law)
            e_direct = compute_expectile(law, alpha)
            R_lp1_vs_exp = abs(H_lp1 - H_exp)
            R_lp1_vs_direct = abs(H_lp1 - e_direct)
            tol = TOL_CONTINUOUS if not isinstance(law, DiscreteLaw) else TOL_DISCRETE
            rows.append({
                "test": "Collapse p=1 to Expectile",
                "phi_desc": f"phi_lp(alpha={alpha}, p=1) vs phi_expectile",
                "law_name": law_name,
                "shift_c": float("nan"),
                "H_Phi_X": H_lp1,
                "H_Phi_Xc": H_exp,
                "R_cash": R_lp1_vs_exp,
                "pass_fail": "PASS" if R_lp1_vs_exp <= tol else "FAIL",
            })
            rows.append({
                "test": "Collapse p=1 to Expectile (direct)",
                "phi_desc": f"phi_lp(alpha={alpha}, p=1) vs compute_expectile",
                "law_name": law_name,
                "shift_c": float("nan"),
                "H_Phi_X": H_lp1,
                "H_Phi_Xc": e_direct,
                "R_cash": R_lp1_vs_direct,
                "pass_fail": "PASS" if R_lp1_vs_direct <= tol else "FAIL",
            })


# ---------------------------------------------------------------------------
# Test 4: L^{p,q} premium subadditivity / superadditivity
# ---------------------------------------------------------------------------

def _test_lpq_subadditivity(rows: list[dict]) -> None:
    """Investigate subadditivity of H_{phi_lpq} for various (p, q) combinations.

    Theory: when Phi_{alpha,p,q} is convex, H_Phi is subadditive.
    Phi_{alpha,p,q}(x) has convex positive part iff p >= 1, and the subtracted
    (negative) part becomes "less negative" (concave removal) iff q <= 1.
    Subadditivity is expected for p >= 1; superadditivity for p < 1.
    """
    x_pts = np.array([0.5, 2.0])
    x_ps = np.array([0.4, 0.6])
    y_pts = np.array([0.2, 1.5])
    y_ps = np.array([0.3, 0.7])

    xy_pts = (x_pts[:, None] + y_pts[None, :]).ravel()
    xy_ps = (x_ps[:, None] * y_ps[None, :]).ravel()

    law_x = DiscreteLaw(x_pts, x_ps)
    law_y = DiscreteLaw(y_pts, y_ps)
    law_xy = DiscreteLaw(xy_pts, xy_ps)

    # Global convexity of Phi_{alpha,p,q} requires p=q=1 AND alpha >= 0.5:
    #   - x > 1: convex iff p >= 1; but slope at 1+ is 0 for p > 1 (concavity at join).
    #   - x < 1: convex iff q <= 1; left slope at 1- is finite only for q >= 1.
    #   - At x=1: right_slope(1+) >= left_slope(1-) iff alpha >= 1-alpha iff alpha >= 0.5.
    # Hence subadditivity of H_Phi is guaranteed ONLY for p=q=1, alpha >= 0.5.
    # All other (p,q) combinations give uncertain (possibly sub- or super-additive).
    # (p, q, alpha, expected_behavior)
    cases = [
        (1.0, 1.0, 0.6, "subadditive"),  # expectile, alpha=0.6>=0.5, globally convex
        (1.0, 1.0, 0.7, "subadditive"),  # expectile, alpha=0.7>=0.5, globally convex
        (2.0, 2.0, 0.7, "uncertain"),    # p>1: concave for x<1 at join
        (0.5, 0.5, 0.7, "uncertain"),    # p<1: concave for x>1
        (2.0, 0.5, 0.7, "uncertain"),    # mixed p,q
        (0.5, 2.0, 0.7, "uncertain"),    # mixed p,q
        (3.0, 1.0, 0.6, "uncertain"),    # p>1: slope 0 at 1+ < slope (1-alpha) at 1-
        (0.3, 1.0, 0.8, "uncertain"),    # p<1: concave positive part
    ]

    for p, q, alpha, expected_behavior in cases:
        phi = phi_lpq_quantile(alpha, p, q)
        H_x = compute_premium(phi, law_x)
        H_y = compute_premium(phi, law_y)
        H_xy = compute_premium(phi, law_xy)
        bound = H_x + H_y
        diff = H_xy - bound  # negative = subadditive, positive = superadditive

        if expected_behavior == "subadditive":
            ok = diff <= TOL_DISCRETE
            pf = "PASS" if ok else "FAIL"
        elif expected_behavior == "superadditive":
            ok = diff >= -TOL_DISCRETE
            pf = "PASS" if ok else "FAIL"
        else:
            pf = f"diff={diff:.4e}"

        rows.append({
            "test": "L^{p,q} Subadditivity",
            "phi_desc": f"phi_lpq(alpha={alpha}, p={p}, q={q}), expect={expected_behavior}",
            "law_name": "Two-pt X + Two-pt Y (indep)",
            "shift_c": float("nan"),
            "H_Phi_X": H_x,
            "H_Phi_Xc": H_xy,
            "R_cash": diff,
            "pass_fail": pf,
        })


# ---------------------------------------------------------------------------
# Test 5: L^{p+1}-quantile equivalence with compute_lp_quantile
# ---------------------------------------------------------------------------

def _test_lp_vs_direct(rows: list[dict]) -> None:
    """H_{phi_lp(alpha,p)}(X) should match compute_lp_quantile(law, alpha, p)."""
    laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
    }
    alphas = [0.3, 0.5, 0.7]
    ps = [0.5, 1.0, 2.0]

    for law_name, law in laws.items():
        for alpha in alphas:
            for p in ps:
                phi = phi_lp_quantile(alpha, p)
                H = compute_premium(phi, law)
                z = compute_lp_quantile(law, alpha, p)
                R = abs(H - z)
                tol = TOL_CONTINUOUS if not isinstance(law, DiscreteLaw) else TOL_DISCRETE
                rows.append({
                    "test": "L^{p+1} vs Direct lp-quantile",
                    "phi_desc": f"phi_lp(alpha={alpha}, p={p})",
                    "law_name": law_name,
                    "shift_c": float("nan"),
                    "H_Phi_X": H,
                    "H_Phi_Xc": z,
                    "R_cash": R,
                    "pass_fail": "PASS" if R <= tol else "FAIL",
                })


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment3() -> pd.DataFrame:
    """Run Experiment 3 and return results as a DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns: test, phi_desc, law_name, shift_c, H_Phi_X,
                 H_Phi_Xc, R_cash, pass_fail.
    """
    rows: list[dict] = []

    print("Testing L^{p+1} cash-additivity...")
    _test_lp_cash_additivity(rows)

    print("Testing quantile cash-additivity...")
    _test_quantile_cash_additivity(rows)

    print("Testing L^{p,q} cash-additivity violation (p != q)...")
    _test_lpq_cash_additivity_violation(rows)

    print("Testing collapse to expectile at p=1...")
    _test_collapse_to_expectile(rows)

    print("Testing L^{p,q} subadditivity / superadditivity...")
    _test_lpq_subadditivity(rows)

    print("Testing L^{p+1} premium vs direct lp-quantile...")
    _test_lp_vs_direct(rows)

    df = pd.DataFrame(
        rows,
        columns=["test", "phi_desc", "law_name", "shift_c",
                 "H_Phi_X", "H_Phi_Xc", "R_cash", "pass_fail"],
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "exp3_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = run_experiment3()

    n_pass = (df["pass_fail"] == "PASS").sum()
    n_fail = (df["pass_fail"] == "FAIL").sum()
    n_total = len(df)

    print(f"\n{'='*70}")
    print(f"Experiment 3 Summary: {n_pass}/{n_total} strict PASS, {n_fail} FAIL")
    print(f"{'='*70}")

    if n_fail > 0:
        print("\nFailed cases:")
        fail_df = df[df["pass_fail"] == "FAIL"][
            ["test", "phi_desc", "law_name", "H_Phi_X", "H_Phi_Xc", "R_cash"]
        ]
        print(fail_df.to_string(index=False))
    else:
        print("All deterministic tests passed.")

    # Summary by test category
    print("\nResults by test category:")
    for test_name in df["test"].unique():
        sub = df[df["test"] == test_name]
        n_p = (sub["pass_fail"] == "PASS").sum()
        n_f = (sub["pass_fail"] == "FAIL").sum()
        n_o = len(sub) - n_p - n_f
        print(f"  {test_name}: {n_p} PASS, {n_f} FAIL, {n_o} other")

    # Show L^{p,q} violation summary
    print("\nL^{p,q} cash-additivity violations (p != q):")
    lpq_df = df[df["test"] == "L^{p,q} Cash-Additivity Violation"]
    if len(lpq_df) > 0:
        viol = lpq_df[lpq_df["pass_fail"] == "VIOLATION"]
        noviol = lpq_df[lpq_df["pass_fail"] == "NO-VIOLATION"]
        print(f"  Observed violations: {len(viol)}/{len(lpq_df)}")
        if len(noviol) > 0:
            print(f"  Warning: {len(noviol)} cases showed NO violation (check phi/law combo)")
        if len(viol) > 0:
            print(f"  Max |R_cash|: {viol['R_cash'].max():.4e}")
            print(f"  Min |R_cash|: {viol['R_cash'].min():.4e}")

    # Show L^{p,q} subadditivity summary
    print("\nL^{p,q} subadditivity results:")
    sub_df = df[df["test"] == "L^{p,q} Subadditivity"]
    print(sub_df[["phi_desc", "H_Phi_X", "H_Phi_Xc", "R_cash", "pass_fail"]].to_string(index=False))
