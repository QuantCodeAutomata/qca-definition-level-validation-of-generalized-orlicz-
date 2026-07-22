"""Computation of the generalized Orlicz premium H_Phi and related risk measures.

The generalized Orlicz premium is defined as:

    H_Phi(X) = inf { k > 0 : E[Phi(X/k)] <= 1 }

All laws are instances of DiscreteLaw or ContinuousLaw from src.laws.
"""

from __future__ import annotations

from typing import Callable

from scipy.optimize import brentq

from src.laws import DiscreteLaw, ContinuousLaw


# ---------------------------------------------------------------------------
# Generalized Orlicz premium
# ---------------------------------------------------------------------------

def compute_premium(
    phi: Callable[[float], float],
    law: DiscreteLaw | ContinuousLaw,
    k_min: float = 1e-12,
    k_max: float = 1e6,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    """Compute the generalized Orlicz premium H_Phi(X).

    .. math::
        H_\\Phi(X) = \\inf\\{k > 0 : E[\\Phi(X/k)] \\le 1\\}

    The algorithm has three phases:

    1. **g definition**: g(k) = E[Phi(X/k)].  For ``ContinuousLaw``, the
       potential kink of Phi at X/k = 1 (i.e. at X = k) is passed as a
       break point to ``scipy.integrate.quad`` for accurate integration.
    2. **Bracket expansion**: double k_high from k_min until g(k_high) is
       well below 1 (< 1 − 1e-10).  This ensures a reliable outer bracket.
    3. **Root finding**: first attempt ``brentq`` (fast and accurate for
       smooth g).  If the returned root has g(root) > 1 (discontinuous g,
       e.g. step-quantile Phi on a discrete law) or if brentq signals a
       sign-change error, fall back to plain bisection on the predicate
       g(k) ≤ 1.

    Parameters
    ----------
    phi:
        Generalized Orlicz function satisfying the standard conditions.
    law:
        Probability law for X.
    k_min:
        Initial search point (should be much smaller than the true premium).
    k_max:
        Hard upper cap for the search.
    tol:
        Absolute tolerance for the root / bisection.
    max_iter:
        Maximum iterations for brentq / bisection.

    Returns
    -------
    float
        The premium H_Phi(X).

    Raises
    ------
    RuntimeError
        If the bracket cannot be established within k_max.
    """
    ess_sup = law.esssup()
    if ess_sup <= 0:
        return 0.0

    # Normalization shortcut: for a degenerate law at a single atom c > 0,
    # H_Phi(c) = c exactly (follows from Phi(1) = 1 and monotonicity).
    # Avoid floating-point gray-zone errors for high-power Phi near x = 1.
    if isinstance(law, DiscreteLaw) and len(law.xs) == 1:
        return float(law.xs[0])

    is_continuous = isinstance(law, ContinuousLaw)

    def g(k: float) -> float:
        """E[Phi(X/k)], with break-point hint for continuous laws."""
        f = lambda x: phi(x / k)  # noqa: E731
        if is_continuous:
            # Phi has a potential discontinuity / kink at X/k = 1, i.e. X = k.
            return law.expectation(f, break_points=[k])
        return law.expectation(f)

    # -----------------------------------------------------------------------
    # Early exit: if g(k_min) <= 1 the premium is essentially 0 (Regime B /
    # degenerate law).
    # -----------------------------------------------------------------------
    if g(k_min) <= 1.0:
        return 0.0

    # -----------------------------------------------------------------------
    # Phase 1: exponential expansion to find k_hi where g ≤ 1.
    # We prefer g(k_hi) < 1 − MARGIN (strict) for brentq; when g saturates
    # at exactly 1 for all large k (Phi(0) = 1 regime), accept g ≤ 1 and
    # skip brentq in favour of direct bisection.
    # -----------------------------------------------------------------------
    BRACKET_MARGIN = 1e-10
    k_hi = k_min
    found_strict = False   # g(k_hi) < 1 - MARGIN
    found_feasible = False  # g(k_hi) <= 1
    while k_hi < k_max:
        k_hi = min(k_hi * 2.0, k_max)
        gval = g(k_hi)
        if gval < 1.0 - BRACKET_MARGIN:
            found_strict = True
            found_feasible = True
            break
        if gval <= 1.0:
            found_feasible = True
            # keep searching for a strict bracket (double k_hi once more)
            break
    if not found_feasible:
        raise RuntimeError(
            f"Could not find k ≤ {k_max} with E[Phi(X/k)] ≤ 1. "
            f"Last value at k={k_hi}: {g(k_hi):.6g}."
        )

    # -----------------------------------------------------------------------
    # Phase 2a: try brentq on [k_min, k_hi] (smooth, monotone g only).
    # Skip when g saturates at exactly 1 (Phi(0)=1 regime, found_strict=False).
    # -----------------------------------------------------------------------
    brentq_ok = False
    root = k_hi  # default fallback
    if found_strict:
        try:
            root = brentq(
                lambda k: g(k) - 1.0,
                k_min,
                k_hi,
                xtol=tol,
                rtol=tol,
                maxiter=max_iter,
            )
            # Verify minimality: if g is also ≤ 1 just to the left of root,
            # root is not leftmost — fall back to bisection.
            if g(root) <= 1.0:
                check_delta = root * 1e-5 + 1e-8
                left_val = g(root - check_delta) if root - check_delta > k_min else 2.0
                if left_val > 1.0:
                    brentq_ok = True
        except ValueError:
            pass

    if brentq_ok:
        return float(root)

    # -----------------------------------------------------------------------
    # Phase 2b: bisection fallback.
    # Finds the leftmost k in [k_min, k_hi] with g(k) <= 1, which is correct
    # even for discontinuous / flat g (step-quantile Phi on discrete laws).
    # -----------------------------------------------------------------------
    k_lo_b, k_hi_b = k_min, k_hi
    for _ in range(max_iter):
        k_mid = 0.5 * (k_lo_b + k_hi_b)
        if g(k_mid) <= 1.0:
            k_hi_b = k_mid
        else:
            k_lo_b = k_mid
        if k_hi_b - k_lo_b < tol:
            break
    return float(k_hi_b)


# ---------------------------------------------------------------------------
# Expectile
# ---------------------------------------------------------------------------

def compute_expectile(
    law: DiscreteLaw | ContinuousLaw,
    alpha: float,
    tol: float = 1e-12,
) -> float:
    """Compute the alpha-expectile e_alpha(X).

    The expectile is the unique root of:

    .. math::
        h(k) = \\alpha\\,E[(X - k)_+] - (1-\\alpha)\\,E[(k - X)_+] = 0

    Parameters
    ----------
    law:
        Probability law for X.
    alpha:
        Level in (0, 1).
    tol:
        Absolute tolerance for the root-finder.

    Returns
    -------
    float
        The alpha-expectile.
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0,1), got {alpha}.")

    def _pos(u: float) -> float:
        return max(u, 0.0)

    def h(k: float) -> float:
        return (
            alpha * law.expectation(lambda x: _pos(x - k))
            - (1.0 - alpha) * law.expectation(lambda x: _pos(k - x))
        )

    lo = law.support_bounds()[0]
    hi = law.esssup()
    # h(lo) >= 0 and h(hi) <= 0
    if abs(h(lo)) < tol:
        return float(lo)
    if abs(h(hi)) < tol:
        return float(hi)
    return float(brentq(h, lo, hi, xtol=tol, rtol=tol, maxiter=1000))


# ---------------------------------------------------------------------------
# L^{p+1}-quantile
# ---------------------------------------------------------------------------

def compute_lp_quantile(
    law: DiscreteLaw | ContinuousLaw,
    alpha: float,
    p: float,
    tol: float = 1e-12,
) -> float:
    """Compute the L^{p+1}-quantile z_{alpha,p}(X).

    The L^{p+1}-quantile is the unique root of:

    .. math::
        h_p(k) = \\alpha\\,E[(X - k)_+^p] - (1-\\alpha)\\,E[(k - X)_+^p] = 0

    Parameters
    ----------
    law:
        Probability law for X.
    alpha:
        Level in (0, 1).
    p:
        Exponent p > 0.  For p = 1 this recovers the expectile.
    tol:
        Absolute tolerance for the root-finder.

    Returns
    -------
    float
        The L^{p+1}-quantile.
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0,1), got {alpha}.")
    if p <= 0:
        raise ValueError(f"p must be > 0, got {p}.")

    def _pos_p(u: float) -> float:
        return max(u, 0.0) ** p

    def h_p(k: float) -> float:
        return (
            alpha * law.expectation(lambda x: _pos_p(x - k))
            - (1.0 - alpha) * law.expectation(lambda x: _pos_p(k - x))
        )

    lo = law.support_bounds()[0]
    hi = law.esssup()
    if abs(h_p(lo)) < tol:
        return float(lo)
    if abs(h_p(hi)) < tol:
        return float(hi)
    return float(brentq(h_p, lo, hi, xtol=tol, rtol=tol, maxiter=1000))


# ---------------------------------------------------------------------------
# Left quantile
# ---------------------------------------------------------------------------

def compute_left_quantile(
    law: DiscreteLaw | ContinuousLaw,
    alpha: float,
) -> float:
    """Compute the left alpha-quantile q_alpha^-(X).

    .. math::
        q_\\alpha^-(X) = \\inf\\{k : P(X \\le k) \\ge \\alpha\\}

    Parameters
    ----------
    law:
        Probability law for X.
    alpha:
        Level in (0, 1].

    Returns
    -------
    float
        The left quantile.
    """
    return law.quantile_left(alpha)
