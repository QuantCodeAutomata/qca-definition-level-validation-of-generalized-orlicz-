"""Generalized Orlicz function families Phi : [0, infinity) -> R.

All Phi must satisfy:
  - nondecreasing on [0, infinity),
  - left-continuous,
  - Phi(x) <= 1 for x in (0, 1],
  - Phi(x) > 1  for x > 1.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_orlicz_conditions(
    phi: Callable[[float], float],
    x_grid: np.ndarray | None = None,
    tol: float = 1e-10,
) -> dict:
    """Check that *phi* satisfies the generalized Orlicz conditions on a dense grid.

    Parameters
    ----------
    phi:
        Candidate Phi function.
    x_grid:
        Grid of x-values to test on.  Defaults to a 2000-point grid on
        (0, 5] with extra points near 1.
    tol:
        Absolute tolerance for boundary checks.

    Returns
    -------
    dict with keys:
        ``nondecreasing`` (bool), ``below_one_at_one`` (bool),
        ``above_one_after_one`` (bool), ``passed`` (bool),
        ``violations`` (list of str).
    """
    if x_grid is None:
        x_grid = np.unique(
            np.concatenate(
                [
                    np.linspace(1e-6, 1.0, 1000),
                    np.linspace(1.0, 5.0, 1000),
                    [1.0 - 1e-9, 1.0, 1.0 + 1e-9],
                ]
            )
        )

    vals = np.array([phi(x) for x in x_grid])
    violations: list[str] = []

    # 1. Nondecreasing
    diffs = np.diff(vals)
    neg_idx = np.where(diffs < -tol)[0]
    nondecreasing = len(neg_idx) == 0
    if not nondecreasing:
        violations.append(
            f"Not nondecreasing at x={x_grid[neg_idx[0]]:.6g} "
            f"(drop {diffs[neg_idx[0]]:.3e})"
        )

    # 2. Phi(x) <= 1 for x in (0, 1]
    mask_le1 = x_grid <= 1.0 + tol
    bad_le1 = np.where(vals[mask_le1] > 1.0 + tol)[0]
    below_one_at_one = len(bad_le1) == 0
    if not below_one_at_one:
        idx0 = np.where(mask_le1)[0][bad_le1[0]]
        violations.append(
            f"Phi({x_grid[idx0]:.6g}) = {vals[idx0]:.6g} > 1"
        )

    # 3. Phi(x) > 1 for x > 1
    # Use 1e-6 as strict separation to avoid fp underflow for high-p families
    # where (x-1)^p underflows when x-1 ~ 1e-9 and p >= 2.
    mask_gt1 = x_grid > 1.0 + 1e-6
    bad_gt1 = np.where(vals[mask_gt1] <= 1.0)[0]
    above_one_after_one = len(bad_gt1) == 0
    if not above_one_after_one:
        idx0 = np.where(mask_gt1)[0][bad_gt1[0]]
        violations.append(
            f"Phi({x_grid[idx0]:.6g}) = {vals[idx0]:.6g} <= 1"
        )

    passed = nondecreasing and below_one_at_one and above_one_after_one
    return {
        "nondecreasing": nondecreasing,
        "below_one_at_one": below_one_at_one,
        "above_one_after_one": above_one_after_one,
        "passed": passed,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Core Phi families
# ---------------------------------------------------------------------------

def phi_quantile(alpha: float) -> Callable[[float], float]:
    """Return the step quantile Phi_alpha.

    .. math::
        \\Phi_\\alpha(x) =
        \\begin{cases} \\alpha & 0 \\le x \\le 1 \\\\ 1 + \\alpha & x > 1 \\end{cases}

    Conditions: Phi(x) = alpha <= 1 for x in [0,1]; Phi(x) = 1+alpha > 1 for x>1.

    Parameters
    ----------
    alpha:
        Level in (0, 1).
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0,1), got {alpha}.")

    def _phi(x: float) -> float:
        """Step quantile Phi_alpha(x)."""
        return alpha if float(x) <= 1.0 else 1.0 + alpha

    return _phi


def phi_expectile(alpha: float) -> Callable[[float], float]:
    """Return the piecewise-linear expectile Phi_alpha.

    .. math::
        \\Phi_\\alpha(x) = 1 + \\alpha(x-1)_+ - (1-\\alpha)(x-1)_-

    where $(u)_+ = \\max(u,0)$ and $(u)_- = \\max(-u,0)$.

    Parameters
    ----------
    alpha:
        Level in (0, 1).
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0,1), got {alpha}.")

    def _phi(x: float) -> float:
        """Piecewise-linear expectile Phi_alpha(x)."""
        x = float(x)
        pos = max(x - 1.0, 0.0)
        neg = max(1.0 - x, 0.0)
        return 1.0 + alpha * pos - (1.0 - alpha) * neg

    return _phi


def phi_lp_quantile(alpha: float, p: float) -> Callable[[float], float]:
    """Return the L^{p+1}-quantile Phi_{alpha,p}.

    .. math::
        \\Phi_{\\alpha,p}(x) = 1 + \\alpha(x-1)_+^p - (1-\\alpha)(x-1)_-^p

    Parameters
    ----------
    alpha:
        Level in (0, 1).
    p:
        Exponent p > 0.
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0,1), got {alpha}.")
    if p <= 0:
        raise ValueError(f"p must be > 0, got {p}.")

    def _phi(x: float) -> float:
        """L^{p+1}-quantile Phi_{alpha,p}(x)."""
        x = float(x)
        pos = max(x - 1.0, 0.0)
        neg = max(1.0 - x, 0.0)
        return 1.0 + alpha * (pos ** p) - (1.0 - alpha) * (neg ** p)

    return _phi


def phi_lpq_quantile(alpha: float, p: float, q: float) -> Callable[[float], float]:
    """Return the L^{p,q}-quantile Phi_{alpha,p,q}.

    .. math::
        \\Phi_{\\alpha,p,q}(x) = 1 + \\alpha(x-1)_+^p - (1-\\alpha)(x-1)_-^q

    Parameters
    ----------
    alpha:
        Level in (0, 1).
    p:
        Exponent for the positive part (p > 0).
    q:
        Exponent for the negative part (q > 0).
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0,1), got {alpha}.")
    if p <= 0 or q <= 0:
        raise ValueError(f"p and q must be > 0, got p={p}, q={q}.")

    def _phi(x: float) -> float:
        """L^{p,q}-quantile Phi_{alpha,p,q}(x)."""
        x = float(x)
        pos = max(x - 1.0, 0.0)
        neg = max(1.0 - x, 0.0)
        return 1.0 + alpha * (pos ** p) - (1.0 - alpha) * (neg ** q)

    return _phi


def phi_equivalent(phi: Callable[[float], float], c: float) -> Callable[[float], float]:
    """Return a Phi equivalent to *phi* by scaling the deviation from 1.

    .. math::
        \\tilde{\\Phi}(x) = 1 + c \\bigl(\\Phi(x) - 1\\bigr)

    This preserves the zero-crossing at x = 1 and the ordering structure.

    Parameters
    ----------
    phi:
        Base Orlicz function.
    c:
        Positive scaling constant.
    """
    if c <= 0:
        raise ValueError(f"c must be > 0, got {c}.")

    def _phi(x: float) -> float:
        """Equivalent Orlicz function c*(phi(x)-1)+1."""
        return 1.0 + c * (phi(float(x)) - 1.0)

    return _phi


def phi_concave_convex(
    alpha: float,
    phi1: Callable[[float], float],
    phi2: Callable[[float], float],
) -> Callable[[float], float]:
    """Return a concave-convex Orlicz function.

    .. math::
        \\Phi(x) = 1 + \\alpha\\,\\phi_1\\bigl((x-1)_+\\bigr)
                     - (1-\\alpha)\\,\\phi_2\\bigl((x-1)_-\\bigr)

    Parameters
    ----------
    alpha:
        Level in (0, 1).
    phi1:
        Callable on [0, infinity); governs the right tail (x > 1).
    phi2:
        Callable on [0, infinity); governs the left tail (x < 1).
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0,1), got {alpha}.")

    def _phi(x: float) -> float:
        """Concave-convex Phi(x)."""
        x = float(x)
        pos = max(x - 1.0, 0.0)
        neg = max(1.0 - x, 0.0)
        return 1.0 + alpha * phi1(pos) - (1.0 - alpha) * phi2(neg)

    return _phi


def phi_power(r: float) -> Callable[[float], float]:
    """Return Phi(x) = x^r (power function).

    Satisfies Orlicz conditions when r > 0: Phi nondecreasing, Phi(1) = 1,
    Phi(x) < 1 for x < 1, Phi(x) > 1 for x > 1.

    Parameters
    ----------
    r:
        Positive exponent.
    """
    if r <= 0:
        raise ValueError(f"r must be > 0, got {r}.")

    def _phi(x: float) -> float:
        """Power Phi_r(x) = x^r."""
        return float(x) ** r

    return _phi


def phi_bounded_tail(a: float = 0.5) -> Callable[[float], float]:
    """Return a bounded-tail Phi for regime (c) positivity tests.

    .. math::
        \\Phi(x) =
        \\begin{cases}
        (1-a) + a\\,x & 0 \\le x \\le 1 \\\\
        1 + a \\cdot \\dfrac{x-1}{x} & x > 1
        \\end{cases}

    Properties:
      - Phi(0) = 1 - a < 1 (for a in (0,1)),
      - Phi(1) = 1,
      - Phi(x) > 1 for x > 1 since a*(x-1)/x > 0,
      - Phi(x) -> 1 + a < infinity as x -> infinity (bounded tail).

    Parameters
    ----------
    a:
        Parameter in (0, 1) controlling Phi(0) and the asymptotic value.
    """
    if not (0 < a < 1):
        raise ValueError(f"a must be in (0,1), got {a}.")

    def _phi(x: float) -> float:
        """Bounded-tail Phi(x)."""
        x = float(x)
        if x <= 1.0:
            return (1.0 - a) + a * x
        return 1.0 + a * (x - 1.0) / x

    return _phi
