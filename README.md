# Generalized Orlicz Premia — Definition-Level Validation

This repository implements and numerically validates the theory of
**Generalized Orlicz Premia**

```
H_Phi(X) = inf{ k > 0 : E[Phi(X/k)] <= 1 }
```

across six experiments that reproduce the canonical results of the paper on a
collection of synthetic bounded nonnegative random variables.

## Repository Structure

```
repo/
├── data/                   # (no market data required)
├── src/
│   ├── laws.py             # Discrete and continuous law representations
│   ├── phi_families.py     # Generalized Orlicz function library
│   └── premium.py          # H_Phi computation via bisection
├── exp/
│   ├── exp1_definition_validation.py   # Quantile / expectile / L^{p+1} recovery
│   ├── exp2_core_properties.py         # Monotonicity, homogeneity, positivity
│   ├── exp3_cash_additivity.py         # Cash-additivity characterization
│   ├── exp4_concave_convex.py          # First-order equation, monotonicity in Phi
│   ├── exp5_ga_gg_convexity.py         # GA-convexity → GG-convexity
│   └── exp6_axiomatic.py              # CxLS, wlsc, continuity from above
├── tests/
│   ├── test_exp1.py  …  test_exp6.py   # 77 pytest tests (0 failures)
├── results/
│   ├── RESULTS.md          # Consolidated findings
│   └── exp*.csv            # Per-experiment result tables
├── pytest.ini
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run all experiments
python exp/exp1_definition_validation.py
python exp/exp2_core_properties.py
python exp/exp3_cash_additivity.py
python exp/exp4_concave_convex.py
python exp/exp5_ga_gg_convexity.py
python exp/exp6_axiomatic.py

# Run full test suite
pytest tests/ -q
```

## Experiment Overview

| # | Title | Key result |
|---|---|---|
| 1 | Definition-level validation | `H_Phi` recovers quantiles, expectiles, L^{p+1}-quantiles exactly |
| 2 | Core property validation | Monotonicity, homogeneity, normalization, positivity all verified |
| 3 | Cash-additivity | L^{p+1} ↔ cash-additive; L^{p,q} sub/superadditivity reproduced |
| 4 | Concave-convex premia | First-order equation & monotonicity in components verified |
| 5 | GA / GG convexity | GA-convex Phi ⟹ GG-convex H_Phi; converse probed numerically |
| 6 | Axiomatic validation | CxLS, weak LSC, continuity from above, log-reflection confirmed |

Full metrics and pass/fail tables are in [`results/RESULTS.md`](results/RESULTS.md).

## Numerical Tolerances

| Setting | Tolerance |
|---|---|
| Discrete exact sums | `1e-10` |
| Continuous quadrature (`scipy.integrate.quad`) | `1e-8` |
| Bisection for premium / roots | `1e-10` |

## Dependencies

Core: `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`, `pytest`

No market-data or specialized quant-finance library is required; all
experiments use analytically constructed synthetic distributions.
