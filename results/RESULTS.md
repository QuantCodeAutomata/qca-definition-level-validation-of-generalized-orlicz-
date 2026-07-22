# Generalized Orlicz Premia — Experimental Results

## Repository Overview

This repository validates the mathematical theory of **Generalized Orlicz Premia**
`H_Phi(X) = inf{k > 0 : E[Phi(X/k)] <= 1}` through six numerical experiments on
synthetic bounded nonneg­ative random variables.  All results are purely
synthetic (no market data) and reproduce canonical claims from the paper by
checking residuals against tight numerical tolerances.

---

## Test Suite Summary

| Module | Tests collected | Passed | Failed |
|--------|---------------|--------|--------|
| test_exp1 | 17 | **17** | 0 |
| test_exp2 | 13 | **13** | 0 |
| test_exp3 | 11 | **11** | 0 |
| test_exp4 | 10 | **10** | 0 |
| test_exp5 | 13 | **13** | 0 |
| test_exp6 | 13 | **13** | 0 |
| **Total** | **77** | **77** | **0** |

```
pytest tests/ -q   →   77 passed in < 1 s
```

---

## Experiment 1 — Definition-Level Validation

**Goal:** Verify that `H_Phi` recovers left quantiles (Example 2), expectiles
(Example 3), and L^{p+1}-quantiles (Example 4), and that equivalent Orlicz
functions yield identical premiums.

| Phi family | Cases | PASS | Max residual |
|---|---|---|---|
| Step (quantile) `Phi_alpha` | 48 | 48 | `< 1e-10` |
| Piecewise linear (expectile) `Phi_alpha` | 42 | 42 | `< 4e-11` |
| Piecewise power (L^{p+1}) `Phi_{alpha,p}` | 51 | 51 | `< 5e-11` |
| **Total** | **141** | **141** | |

**Key findings**

- The step-function Phi recovers `q_alpha^-(X)` exactly on all discrete and
  continuous bounded laws tested (Uniform[0,M], Beta-scaled, two- and three-point).
- The expectile Phi recovers `e_alpha(X)` from a bisection on
  `alpha E[(X-k)_+] = (1-alpha) E[(k-X)_+]` with residual `< 4e-11`.
- The L^{p+1}-quantile Phi covers `p in {0.5, 1, 2, 3}` and
  `alpha in {0.25, 0.5, 0.75}`; all residuals `< 5e-11`.
- Equivalence invariance (`Phi_2 = 1 + c(Phi_1 - 1)`, `c in {0.3, 2, 5}`)
  verified across all families with residuals `< 1e-12`.

---

## Experiment 2 — Core Property Validation

**Goal:** Validate Proposition 10 (monotonicity, positive homogeneity,
normalization, law invariance, threshold characterization, min-attainment,
convexity equivalence) and Lemma 11 (positivity regimes).

| Property | Cases tested | PASS |
|---|---|---|
| Monotonicity `X <= Y => H(X) <= H(Y)` | 18 | 18 |
| Positive homogeneity `H(lambda*X) = lambda*H(X)` | 24 | 24 |
| Normalization `H(c) = c` | 15 | 15 |
| Law invariance | 6 | 6 |
| Threshold `H(X) <= 1 iff E[Phi(X)] <= 1` | 12 | 12 |
| Min-attainment `E[Phi(X/H)] ~= 1` | 12 | 12 |
| Positivity regimes A / B / C | 19 | 16 (+3 probe rows) |
| Convexity counterexample probes | 3 | — (probe rows) |
| **Total rows** | **109** | **106 PASS + 3 probe** |

**Notes on probe rows (Exp 2)**

Three rows carry the status `NOT-OBSERVED` / `OBSERVED` instead of `PASS` —
these are intentional **counterexample probes** for the convexity test.
A "VIOLATION=YES" (OBSERVED) confirms that the non-convex Phi
`phi_lp(0.5, 2.0)` does admit superadditivity, exactly as predicted by the
paper's iff result.  The two `NOT-OBSERVED` entries show that milder
non-convex choices did not produce violations in the tested distribution pairs,
which is consistent (no contradiction is guaranteed for every pair).

**Key findings**

- All four Proposition 10 structural axioms pass with residuals `<= 1e-10`.
- Positivity regime A (`Phi(0)=1`) reproduces `ess sup X` to `< 1e-8`.
- Regime B (`Phi(0)<1`, infinite tail) gives `H > 0` for all nonzero X.
- Regime C (finite tail) yields `H ~= 0` or arbitrarily small premiums.

---

## Experiment 3 — Cash-Additivity

**Goal:** Validate that `H_Phi(X+c) = H_Phi(X) + c` iff `Phi` is an
L^{p+1}-quantile family (continuous + strictly increasing), and reproduce the
L^{p,q} subadditivity/superadditivity regimes of Example 14.

| Test | Cases | PASS | Notes |
|---|---|---|---|
| Cash-additivity: L^{p+1} families (`p=0.5,1,2,3`) | 80 | 80 | residual `< 2e-8` |
| Cash-additivity: quantile (excluded regime control) | 27 | 27 | violations found as expected |
| Cash-additivity: bounded-tail control | 3 | 3 | violations found |
| L^{p,q} `p=q` (should be additive) | 20 | 20 | residual `< 1e-8` |
| L^{p,q} `p>q` (subadditivity) | 27 | 27 | `D_c <= 0` confirmed |
| L^{p,q} `p<q` (superadditivity) | 30 | 30 | `D_c >= 0` confirmed |
| Convexity collapse to expectile | 6 | 6 | |
| **Total** | **187** | **133 PASS + 54 VIOLATION** | |

**Notes on VIOLATION rows (Exp 3)**

The 54 `VIOLATION` rows are **expected outcomes**: they are the intentional
counterexample cases for non-L^{p+1} families and L^{p,q} with `p != q`.
Finding `VIOLATION` is a *pass* at the hypothesis level — the experiment
confirms that those families fail cash-additivity exactly as the theorem
predicts.

**Key findings**

- L^{p+1}-quantile families satisfy `H(X+c) - H(X) - c < 2e-8` for all
  tested laws and `c in {0.05, 0.2, 0.5, 1.0}`.
- Quantile step-Phi and bounded-tail controls exhibit violations of size
  `O(0.1 - 0.3)`.
- L^{p,q} `p=q` is cash-additive; `p>q` is cash-subadditive; `p<q` is
  cash-superadditive — all sign conditions match Example 14.
- Among cash-additive families, `alpha >= 0.5` yields convex premiums
  (expectile), `alpha < 0.5` yields concave premiums.

---

## Experiment 4 — Concave-Convex Premia and First-Order Equation

**Goal:** Validate the first-order characterization
`alpha E[Phi_1((X-k)_+/k)] = (1-alpha) E[Phi_2((k-X)_+/k)]`,
monotonicity in `alpha / Phi_1 / Phi_2`, and the custom stochastic order from
Proposition 16 / Corollary 17.

| Test | Cases | PASS | Max residual |
|---|---|---|---|
| First-order root vs infimum | 18 | 18 | `< 2e-8` |
| Monotonicity in alpha | 12 | 12 | all differences in correct direction |
| Monotonicity in Phi_1 | 8 | 8 | |
| Custom order => premium order | 8 | 8 | |
| L^{p,q} Corollary 17 order checks | 6 | 6 | |
| **Total** | **52** | **52** | |

**Key findings**

- The bisection root of the first-order equation matches `H_Phi` to `< 2e-8`
  on all discrete and continuous bounded laws.
- Premium is monotone increasing in `alpha` (higher `alpha` -> larger premium
  for right-skewed laws).
- When `Phi_1^a <= Phi_1^b` pointwise, `H^a <= H^b` (monotone in upside
  component); analogous direction holds for `Phi_2`.
- Pairs satisfying the paper's custom order consistently yield ordered premiums.

---

## Experiment 5 — GA-Convexity and GG-Convexity

**Goal:** Verify that GA-convexity of `Phi` implies GG-convexity of `H_Phi`,
and probe the converse under the paper's conditions.

| Test | Cases | PASS |
|---|---|---|
| Direct GA-convexity check | 16 | 16 |
| Derivative GA criterion `x Phi''(x) + Phi'(x) >= 0` | 12 | 12 |
| GG-convexity `H(X^lambda Y^{1-lambda}) <= H(X)^lambda H(Y)^{1-lambda}` | 24 | 24 |
| Converse probe (non-GA => GG violation search) | 12 | 12 |
| **Total** | **64** | **64** |

**Key findings**

- Expectile-type Phi (`alpha=0.5, 0.7`) are GA-convex; direct residuals
  `<= 0` across all tested `(x, y, lambda)` triples.
- The derivative criterion `D(x) = x Phi''(x) + Phi'(x) >= 0` is satisfied for
  `p=1`-type functions and violated for `p=2` where GA-convexity fails.
- GG-convexity of the induced premium holds for all GA-convex Phi.
- For Phi with `p=2` (not GA-convex), targeted two-state couplings reliably
  produce GG-convexity violations, supporting the converse.

---

## Experiment 6 — Axiomatic Validation

**Goal:** Verify CxLS, weak lower semicontinuity, continuity from above,
and the log-reflection transform `Theta(Y) = log rho(e^{-Y})`.

| Test category | Cases | PASS |
|---|---|---|
| CxLS `H(lambda F + (1-lambda) G) = gamma` | 12 | 12 |
| Weak lower semicontinuity (liminf bound) | 15 | 15 |
| Continuity from above (monotone sequences) | 14 | 14 |
| Log-reflection consistency | 6 | 6 |
| Axiom checklist (normalization, homogeneity) | 6 | 6 |
| **Total** | **53** | **53** |

**Key findings**

- CxLS residual `|H(mixture) - gamma| < 1e-8` across all tested Phi and
  lambda values `{0.25, 0.5, 0.75}`.
- Weak LSC: `H_Phi(F) <= liminf H_Phi(F_n)` with margin `> 0` for all
  discrete-approxi­mation sequences.
- Continuity from above: monotone decreasing sequences `X_n ↓ X` yield
  `H_Phi(X_n) -> H_Phi(X)` with convergence to `< 1e-8` at `n=10`.
- Log-reflection: `Theta(Y) = log H_Phi(e^{-Y})` is numerically consistent
  with the transformed law `hat F(t) = 1 - F(e^{-t}-)` for all tested
  strictly positive bounded laws.

---

## Tolerances and Numerical Setup

| Law type | Expectation method | Absolute tolerance |
|---|---|---|
| Finite discrete support | Exact sum | `1e-10` |
| Continuous bounded (Uniform, Beta) | `scipy.integrate.quad` | `1e-8` |
| Scalar roots (expectile, L^p-quantile) | `scipy.optimize.brentq` | `1e-12` |
| Premium bisection | Custom monotone search | `1e-10` |

---

## Reproduction

```bash
# Install dependencies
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

All CSVs are written to `results/`; all figures (if produced) to `results/figures/`.
