"""Probability law representations on [0, infinity).

Supports discrete laws (finite support) and continuous bounded laws
defined by a density on a compact interval [a, b] with a >= 0.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


class DiscreteLaw:
    """Probability law with finite support on [0, infinity).

    Parameters
    ----------
    xs:
        Support points x_i >= 0 (not necessarily sorted).
    ps:
        Probabilities p_i >= 0 summing to 1.
    """

    def __init__(self, xs: list[float] | np.ndarray, ps: list[float] | np.ndarray) -> None:
        xs = np.asarray(xs, dtype=float)
        ps = np.asarray(ps, dtype=float)
        if xs.shape != ps.shape:
            raise ValueError("xs and ps must have the same length.")
        if np.any(xs < 0):
            raise ValueError("All support points must be >= 0.")
        if np.any(ps < 0):
            raise ValueError("All probabilities must be >= 0.")
        if not np.isclose(ps.sum(), 1.0, atol=1e-12):
            raise ValueError(f"Probabilities must sum to 1, got {ps.sum()}.")
        order = np.argsort(xs)
        self.xs: np.ndarray = xs[order]
        self.ps: np.ndarray = ps[order]

    # ------------------------------------------------------------------
    def expectation(self, f: Callable[[float], float]) -> float:
        """Return E[f(X)] = sum_i p_i * f(x_i)."""
        return float(np.sum(self.ps * np.array([f(x) for x in self.xs])))

    def cdf(self, x: float) -> float:
        """Return P(X <= x) = sum_{x_i <= x} p_i."""
        return float(np.sum(self.ps[self.xs <= x]))

    def quantile_left(self, alpha: float) -> float:
        """Return the left alpha-quantile: inf{k : P(X <= k) >= alpha}."""
        if alpha <= 0:
            return float(self.xs[0])
        cumulative = np.cumsum(self.ps)
        idx = np.searchsorted(cumulative, alpha - 1e-15, side="left")
        idx = min(idx, len(self.xs) - 1)
        return float(self.xs[idx])

    def support_bounds(self) -> tuple[float, float]:
        """Return (min, max) of the support."""
        return float(self.xs[0]), float(self.xs[-1])

    def esssup(self) -> float:
        """Return the essential supremum (maximum support point)."""
        return float(self.xs[-1])

    def __repr__(self) -> str:
        pairs = ", ".join(f"{x}:{p:.4f}" for x, p in zip(self.xs, self.ps))
        return f"DiscreteLaw({{{pairs}}})"


class ContinuousLaw:
    """Probability law on [a, b] with a >= 0, given by a density function.

    Parameters
    ----------
    a, b:
        Endpoints of the support with 0 <= a < b.
    density:
        Callable density f(x) >= 0 with integral over [a, b] equal to 1.
    cdf_fn:
        Optional callable CDF F(x).  If None, it is computed by numerical
        integration of the density.
    """

    def __init__(
        self,
        a: float,
        b: float,
        density: Callable[[float], float],
        cdf_fn: Callable[[float], float] | None = None,
    ) -> None:
        if a < 0:
            raise ValueError("Lower bound a must be >= 0.")
        if b <= a:
            raise ValueError("Upper bound b must be > a.")
        self.a = float(a)
        self.b = float(b)
        self._density = density
        self._cdf_fn = cdf_fn

    # ------------------------------------------------------------------
    def expectation(
        self,
        f: Callable[[float], float],
        break_points: list[float] | None = None,
    ) -> float:
        """Return E[f(X)] = integral_a^b f(x) * density(x) dx.

        Parameters
        ----------
        f:
            Function to integrate against the density.
        break_points:
            Optional list of x-values inside (a, b) where the integrand
            has a known discontinuity or kink.  Passed as ``points`` to
            ``scipy.integrate.quad`` so the integrator can bracket them.
        """
        pts: list[float] = []
        if break_points is not None:
            pts = [p for p in break_points if self.a < p < self.b]
        result, _ = quad(
            lambda x: f(x) * self._density(x),
            self.a,
            self.b,
            limit=200,
            points=pts if pts else None,
        )
        return float(result)

    def cdf(self, x: float) -> float:
        """Return P(X <= x)."""
        x = float(x)
        if x <= self.a:
            return 0.0
        if x >= self.b:
            return 1.0
        if self._cdf_fn is not None:
            return float(self._cdf_fn(x))
        val, _ = quad(self._density, self.a, x, limit=200)
        return float(val)

    def quantile_left(self, alpha: float) -> float:
        """Return the left alpha-quantile via numerical root-finding."""
        if alpha <= 0.0:
            return self.a
        if alpha >= 1.0:
            return self.b
        f = lambda x: self.cdf(x) - alpha
        if f(self.a) >= 0:
            return self.a
        return float(brentq(f, self.a, self.b, xtol=1e-14, rtol=1e-14))

    def support_bounds(self) -> tuple[float, float]:
        """Return (a, b)."""
        return self.a, self.b

    def esssup(self) -> float:
        """Return b (the essential supremum for a bounded continuous law)."""
        return self.b

    def __repr__(self) -> str:
        return f"ContinuousLaw([{self.a}, {self.b}])"


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def make_uniform(a: float, b: float) -> ContinuousLaw:
    """Return a Uniform[a, b] law (a >= 0).

    Parameters
    ----------
    a, b:
        Endpoints with 0 <= a < b.
    """
    width = float(b - a)
    density = lambda x: 1.0 / width
    cdf_fn = lambda x: (float(x) - a) / width
    return ContinuousLaw(a, b, density, cdf_fn)


def make_beta_scaled(alpha_param: float, beta_param: float, M: float) -> ContinuousLaw:
    """Return a Beta(alpha_param, beta_param) law scaled to [0, M].

    Parameters
    ----------
    alpha_param, beta_param:
        Shape parameters of the Beta distribution (both > 0).
    M:
        Upper bound (M > 0); the law has support [0, M].
    """
    from scipy.special import beta as beta_fn, betainc, gamma

    B = beta_fn(alpha_param, beta_param)

    def density(x: float) -> float:
        t = float(x) / M
        if t <= 0.0 or t >= 1.0:
            return 0.0
        return (t ** (alpha_param - 1) * (1 - t) ** (beta_param - 1)) / (B * M)

    def cdf_fn(x: float) -> float:
        t = float(x) / M
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return float(betainc(alpha_param, beta_param, t))

    return ContinuousLaw(0.0, float(M), density, cdf_fn)


def make_two_point(x1: float, p1: float, x2: float, p2: float) -> DiscreteLaw:
    """Return a two-point discrete law with P(X = x1) = p1, P(X = x2) = p2.

    Parameters
    ----------
    x1, x2:
        Support points (>= 0).
    p1, p2:
        Probabilities (>= 0, summing to 1).
    """
    return DiscreteLaw([x1, x2], [p1, p2])


def make_three_point(
    x1: float, p1: float, x2: float, p2: float, x3: float, p3: float
) -> DiscreteLaw:
    """Return a three-point discrete law.

    Parameters
    ----------
    x1, x2, x3:
        Support points (>= 0).
    p1, p2, p3:
        Probabilities (>= 0, summing to 1).
    """
    return DiscreteLaw([x1, x2, x3], [p1, p2, p3])


def make_constant(c: float) -> DiscreteLaw:
    """Return a degenerate law concentrated at the single point c >= 0."""
    return DiscreteLaw([c], [1.0])
