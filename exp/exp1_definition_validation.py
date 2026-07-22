"""Experiment 1 — Definition validation of generalized Orlicz premia.

Validates H_Phi(X) against closed-form comparators for three canonical Phi
families (quantile, expectile, L^{p+1}-quantile) and the equivalence
invariance tilde_Phi ~ Phi => H_{tilde_Phi} = H_Phi.

Results are saved to /workspace/project/results/exp1_results.csv.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.laws import (
    make_constant,
    make_three_point,
    make_two_point,
    make_uniform,
    make_beta_scaled,
)
from src.phi_families import (
    phi_equivalent,
    phi_expectile,
    phi_lp_quantile,
    phi_quantile,
)
from src.premium import (
    compute_expectile,
    compute_left_quantile,
    compute_lp_quantile,
    compute_premium,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TOL = 1e-8


# ---------------------------------------------------------------------------
# Individual test helpers
# ---------------------------------------------------------------------------

def _row(
    phi_formula: str,
    parameters: str,
    law_name: str,
    H_Phi: float,
    comparator: float,
) -> dict:
    residual = abs(H_Phi - comparator)
    return {
        "phi_formula": phi_formula,
        "parameters": parameters,
        "law_name": law_name,
        "H_Phi": H_Phi,
        "comparator": comparator,
        "residual": residual,
        "pass_fail": "PASS" if residual <= TOL else "FAIL",
    }


def _test_quantile_family(rows: list[dict]) -> None:
    """H_Phi_alpha(X) = q_alpha^-(X) for the step-quantile Phi."""
    laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
        "Beta(2,3)x3": make_beta_scaled(2.0, 3.0, 3.0),
    }
    alphas = [0.3, 0.5, 0.7]

    for law_name, law in laws.items():
        for alpha in alphas:
            phi = phi_quantile(alpha)
            H = compute_premium(phi, law)
            q = compute_left_quantile(law, alpha)
            rows.append(
                _row(
                    "Phi_alpha(x)=alpha[x<=1], 1+alpha[x>1]",
                    f"alpha={alpha}",
                    law_name,
                    H,
                    q,
                )
            )


def _test_expectile_family(rows: list[dict]) -> None:
    """H_Phi_alpha(X) = e_alpha(X) for the piecewise-linear Phi."""
    laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
        "Beta(2,3)x3": make_beta_scaled(2.0, 3.0, 3.0),
    }
    alphas = [0.3, 0.5, 0.7]

    for law_name, law in laws.items():
        for alpha in alphas:
            phi = phi_expectile(alpha)
            H = compute_premium(phi, law)
            e = compute_expectile(law, alpha)
            rows.append(
                _row(
                    "Phi_alpha(x)=1+alpha*(x-1)_+ - (1-alpha)*(x-1)_-",
                    f"alpha={alpha}",
                    law_name,
                    H,
                    e,
                )
            )


def _test_lp_quantile_family(rows: list[dict]) -> None:
    """H_Phi_{alpha,p}(X) = z_{alpha,p}(X) for the L^{p+1}-quantile Phi."""
    laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Three-point{0.2:0.2,1.0:0.5,3.0:0.3}": make_three_point(
            0.2, 0.2, 1.0, 0.5, 3.0, 0.3
        ),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
        "Beta(2,3)x3": make_beta_scaled(2.0, 3.0, 3.0),
    }
    alphas = [0.3, 0.5, 0.7]
    ps = [0.5, 1.0, 2.0]

    for law_name, law in laws.items():
        for alpha in alphas:
            for p in ps:
                phi = phi_lp_quantile(alpha, p)
                H = compute_premium(phi, law)
                z = compute_lp_quantile(law, alpha, p)
                rows.append(
                    _row(
                        "Phi_{a,p}(x)=1+a*(x-1)_+^p-(1-a)*(x-1)_-^p",
                        f"alpha={alpha}, p={p}",
                        law_name,
                        H,
                        z,
                    )
                )


def _test_constant_laws(rows: list[dict]) -> None:
    """H_Phi(c) = c for degenerate law at c, for any standard Phi."""
    for c in [0.5, 1.0, 2.0]:
        law = make_constant(c)
        for alpha in [0.3, 0.5, 0.7]:
            for p in [0.5, 1.0, 2.0]:
                phi = phi_lp_quantile(alpha, p)
                H = compute_premium(phi, law)
                rows.append(
                    _row(
                        "Phi_{a,p} constant law H_Phi(c)=c",
                        f"alpha={alpha}, p={p}, c={c}",
                        f"Constant({c})",
                        H,
                        c,
                    )
                )


def _test_equivalence_invariance(rows: list[dict]) -> None:
    """H_{tilde_Phi} = H_Phi where tilde_Phi = 1 + c*(Phi - 1)."""
    laws = {
        "Two-point{0.5:0.4,2.0:0.6}": make_two_point(0.5, 0.4, 2.0, 0.6),
        "Uniform[0,3]": make_uniform(0.0, 3.0),
    }
    alphas = [0.3, 0.5, 0.7]
    cs = [0.3, 2.0, 5.0]

    for law_name, law in laws.items():
        for alpha in alphas:
            base_phi = phi_expectile(alpha)
            H_base = compute_premium(base_phi, law)
            for c in cs:
                phi_eq = phi_equivalent(base_phi, c)
                H_eq = compute_premium(phi_eq, law)
                rows.append(
                    _row(
                        "tilde_Phi=1+c*(Phi_expectile-1)",
                        f"alpha={alpha}, c={c}",
                        law_name,
                        H_eq,
                        H_base,
                    )
                )

    for law_name, law in laws.items():
        for alpha in alphas:
            for p in [1.0, 2.0]:
                base_phi = phi_lp_quantile(alpha, p)
                H_base = compute_premium(base_phi, law)
                for c in cs:
                    phi_eq = phi_equivalent(base_phi, c)
                    H_eq = compute_premium(phi_eq, law)
                    rows.append(
                        _row(
                            "tilde_Phi=1+c*(Phi_lp-1)",
                            f"alpha={alpha}, p={p}, c={c}",
                            law_name,
                            H_eq,
                            H_base,
                        )
                    )


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment1() -> pd.DataFrame:
    """Run Experiment 1 and return results as a DataFrame.

    Validates H_Phi(X) against closed-form comparators for:
      - Step quantile Phi family
      - Piecewise-linear expectile Phi family
      - L^{p+1}-quantile Phi family
      - Constant degenerate laws (H_Phi(c) = c)
      - Equivalence invariance (H_{c*Phi} = H_Phi)

    Returns
    -------
    pd.DataFrame
        Columns: phi_formula, parameters, law_name, H_Phi,
                 comparator, residual, pass_fail.
    """
    rows: list[dict] = []

    print("Running quantile family tests...")
    _test_quantile_family(rows)

    print("Running expectile family tests...")
    _test_expectile_family(rows)

    print("Running L^{p+1}-quantile family tests...")
    _test_lp_quantile_family(rows)

    print("Running constant law tests...")
    _test_constant_laws(rows)

    print("Running equivalence invariance tests...")
    _test_equivalence_invariance(rows)

    df = pd.DataFrame(rows, columns=["phi_formula", "parameters", "law_name",
                                     "H_Phi", "comparator", "residual", "pass_fail"])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "exp1_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = run_experiment1()

    n_pass = (df["pass_fail"] == "PASS").sum()
    n_fail = (df["pass_fail"] == "FAIL").sum()
    n_total = len(df)

    print(f"\n{'='*70}")
    print(f"Experiment 1 Summary: {n_pass}/{n_total} PASSED, {n_fail} FAILED")
    print(f"{'='*70}")

    if n_fail > 0:
        print("\nFailed cases:")
        fail_df = df[df["pass_fail"] == "FAIL"][
            ["phi_formula", "parameters", "law_name", "H_Phi", "comparator", "residual"]
        ]
        print(fail_df.to_string(index=False))
    else:
        print("All tests passed.")

    # Print a condensed summary table
    print("\nSample rows (first 20):")
    summary = df[["phi_formula", "parameters", "law_name", "H_Phi",
                  "comparator", "residual", "pass_fail"]].head(20)
    print(summary.to_string(index=False))
