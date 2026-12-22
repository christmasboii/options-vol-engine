"""Closed-form European option prices, greeks and implied volatility (Black-76 and Black-Scholes-Merton).

Everything depends on the total volatility ``s = sigma * sqrt(tau)`` and the log-moneyness ``ln(F/K)``:

    d1 = ln(F/K) / s + s / 2,   d2 = d1 - s,   call = df * (F N(d1) - K N(d2))

Black-Scholes-Merton is Black-76 on the forward ``F = S exp((r - q) tau)`` with ``df = exp(-r tau)``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr  # standard normal CDF

SQRT_2PI = np.sqrt(2 * np.pi)
EPS = np.finfo(float).eps


def _pdf(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def _inputs(F, K, tau, sigma, is_call, df):
    """Broadcast to float arrays, put NaN where an input is invalid, and turn is_call into +1 / -1."""
    w = np.where(np.asarray(is_call, dtype=bool), 1.0, -1.0)
    arrays = (np.asarray(x, dtype=float) for x in (F, K, tau, sigma, w, df))
    F, K, tau, sigma, w, df = np.broadcast_arrays(*arrays)
    valid = (F > 0) & (K > 0) & (tau >= 0) & (sigma >= 0) & (df > 0)
    return np.where(valid, F, np.nan), K, np.where(valid, tau, np.nan), sigma, w, df


def _d1_d2(F, K, s):
    """d1 and d2. At s = 0 they are +inf or -inf, and NaN exactly at the money."""
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.log(F / K) / s
    return d + s / 2, d - s / 2


def price(F, K, tau, sigma, is_call, df=1.0):
    """Black-76 price of a European option on the forward F. Intrinsic value at tau = 0 or sigma = 0."""
    F, K, tau, sigma, w, df = _inputs(F, K, tau, sigma, is_call, df)
    s = sigma * np.sqrt(tau)
    d1, d2 = _d1_d2(F, K, s)
    intrinsic = np.maximum(w * (F - K), 0.0)
    value = w * (F * ndtr(w * d1) - K * ndtr(w * d2))
    # maximum() removes rounding noise below intrinsic, a true lower bound for the undiscounted price
    return (df * np.where(s > 0, np.maximum(value, intrinsic), intrinsic))[()]


def greeks(F, K, tau, sigma, is_call, df=1.0) -> dict:
    """Black-76 greeks. delta and gamma are in the forward, vega per 1.00 of vol, theta per year with
    F and df held fixed, vanna = d(delta)/d(sigma), volga = d(vega)/d(sigma).

    With no volatility left (s = 0), delta is 0 or +-df, the rest are 0, and all are NaN at the kink F = K.
    """
    F, K, tau, sigma, w, df = _inputs(F, K, tau, sigma, is_call, df)
    root = np.sqrt(tau)
    s = sigma * root
    d1, d2 = _d1_d2(F, K, s)
    n1 = _pdf(d1)
    vega = df * F * n1 * root
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "gamma": df * n1 / (F * s),
            "vega": vega,
            "theta": -df * F * n1 * sigma / (2 * root),
            "vanna": -df * n1 * d2 / sigma,
            "volga": vega * d1 * d2 / sigma,
        }
    at_zero = np.where(np.isnan(d1), np.nan, 0.0)
    out = {name: np.where(s > 0, g, at_zero)[()] for name, g in out.items()}
    return {"delta": (df * w * ndtr(w * d1))[()], **out}


def _forward(S, tau, r, q):
    tau, r, q = (np.asarray(x, dtype=float) for x in (tau, r, q))
    return S * np.exp((r - q) * tau), np.exp(-r * tau)


def bs_price(S, K, tau, sigma, is_call, r=0.0, q=0.0):
    """Black-Scholes-Merton price on spot S, with rate r and dividend yield q (both continuous)."""
    S = np.asarray(S, dtype=float)
    F, df = _forward(S, tau, r, q)
    return price(F, K, tau, sigma, is_call, df)


def bs_greeks(S, K, tau, sigma, is_call, r=0.0, q=0.0) -> dict:
    """Spot greeks by the chain rule through F(S, tau, r) and df(tau, r). theta is -dV/d(tau), per year."""
    S = np.asarray(S, dtype=float)
    F, df = _forward(S, tau, r, q)
    g = greeks(F, K, tau, sigma, is_call, df)
    value = price(F, K, tau, sigma, is_call, df)
    growth = F / S  # dF/dS
    return {
        "delta": g["delta"] * growth,
        "gamma": g["gamma"] * growth**2,
        "vega": g["vega"],
        "theta": g["theta"] + r * value - g["delta"] * F * (r - q),
        "rho": tau * (g["delta"] * F - value),
    }


def implied_vol(price, F, K, tau, is_call, df=1.0, max_iter=60):
    """Implied volatility by Newton's method on ln(price), kept inside a bracket by bisection.

    1. Put-call parity turns an in-the-money price into the out-of-the-money one at the same strike.
       The vol is the same, and we no longer look for a tiny time value inside a large price.
    2. Scale by sqrt(F K): the price is then b(x, s) with x = -|ln(F/K)|, and s is the only unknown.
    3. Newton on ln b, because b itself is almost flat for far out-of-the-money options.

    NaN when the price is not strictly inside the no-arbitrage bounds, or when an in-the-money price is
    so close to intrinsic that floating point cannot resolve any time value.
    """
    P = np.asarray(price, dtype=float)
    F, K, tau, P, w, df = _inputs(F, K, tau, P, is_call, df)  # P >= 0 is checked in sigma's place
    shape = F.shape
    F, K, tau, w = (a.ravel() for a in (F, K, tau, w))
    undiscounted = (P / df).ravel()

    intrinsic = np.maximum(w * (F - K), 0.0)
    otm = undiscounted - intrinsic
    noise = np.where(intrinsic > 0, 4 * EPS * np.maximum(F, K), 0.0)
    solvable = (tau > 0) & (otm > noise) & (otm < np.minimum(F, K))
    out = np.full(F.shape, np.nan)

    idx = np.flatnonzero(solvable)
    x = -np.abs(np.log(F[idx] / K[idx]))
    target = otm[idx] / np.sqrt(F[idx] * K[idx])
    s = np.maximum(np.sqrt(-2 * x), target * SQRT_2PI)  # inflection point of b in s; at-the-money formula
    lo, hi = np.zeros_like(s), np.full_like(s, 100.0)

    for _ in range(max_iter):
        if idx.size == 0:
            break
        d1, d2 = x / s + s / 2, x / s - s / 2
        b = np.exp(x / 2) * ndtr(d1) - np.exp(-x / 2) * ndtr(d2)
        vega = np.exp(x / 2) * _pdf(d1)
        lo, hi = np.where(b < target, s, lo), np.where(b < target, hi, s)
        with np.errstate(all="ignore"):
            new = s - np.log(b / target) * b / vega
        newton = (new >= lo) & (new <= hi)  # False for NaN too. Equality matters: at the root new == s
        new = np.where(newton, new, (lo + hi) / 2)
        done = (np.abs(new - s) <= 1e-10 * s) | (hi - lo <= 1e-14 * hi)
        out[idx[done]] = new[done]
        s, idx, x, target, lo, hi = (a[~done] for a in (new, idx, x, target, lo, hi))
    out[idx] = s  # still moving by rounding noise only
    with np.errstate(divide="ignore", invalid="ignore"):
        return (out / np.sqrt(tau)).reshape(shape)[()]
