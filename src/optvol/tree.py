"""Cox-Ross-Rubinstein binomial tree for European and American options, vectorised over contracts.

One step multiplies the spot by u = exp(sigma sqrt(dt)) or d = 1/u. The up probability that makes the
discounted spot (with dividends) a martingale is p = (exp((r - q) dt) - d) / (u - d).
"""

from __future__ import annotations

import numpy as np


def _backward(S, K, tau, sigma, is_call, r, q, steps, american, exercise_every=1):
    """Backward induction. Returns option values at the first three time levels, plus dt and u.

    p outside [0, 1] means drift beats volatility within one step, so the tree admits arbitrage. Those
    contracts (including sigma = 0) come back as NaN; more steps usually bring p back inside.
    """
    if steps < 2:
        raise ValueError("steps must be at least 2")
    if exercise_every < 1:
        raise ValueError("exercise_every must be at least 1")
    w = np.where(np.asarray(is_call, dtype=bool), 1.0, -1.0)
    S, K, tau, sigma, r, q, w = np.broadcast_arrays(
        *(np.asarray(x, dtype=float)[..., None] for x in (S, K, tau, sigma, r, q, w))
    )
    dt = tau / steps
    with np.errstate(all="ignore"):
        log_u = sigma * np.sqrt(dt)
        u = np.exp(log_u)
        p = (np.exp((r - q) * dt) - 1 / u) / (u - 1 / u)
        valid = (S > 0) & (K > 0) & (sigma > 0) & (p >= 0) & (p <= 1)
        p = np.where(valid, p, np.nan)
        # Every node is S u^j with -steps <= j <= steps; time level i uses j = -i, -i + 2, ..., i.
        payoff = np.maximum(w * (S * np.exp(log_u * np.arange(-steps, steps + 1)) - K), 0.0)
    up, down = np.exp(-r * dt) * p, np.exp(-r * dt) * (1 - p)

    value = payoff[..., ::2]
    levels = {}
    for i in range(steps - 1, -1, -1):
        value = up * value[..., 1:] + down * value[..., :-1]
        if american and i % exercise_every == 0:
            value = np.maximum(value, payoff[..., steps - i : steps + i + 1 : 2])
        if i <= 2:
            levels[i] = value
    if steps == 2:
        levels[2] = np.where(valid, payoff[..., ::2], np.nan)
    return levels, dt[..., 0], u[..., 0]


def binomial_price(S, K, tau, sigma, is_call, r=0.0, q=0.0, steps=500, american=False, exercise_every=1):
    """CRR price. Intrinsic value at tau = 0; NaN for invalid inputs or a probability outside [0, 1].

    With american=True, exercise_every=m allows exercise only at every m-th step (a Bermudan option).
    """
    levels, dt, _ = _backward(S, K, tau, sigma, is_call, r, q, steps, american, exercise_every)
    S, K = np.asarray(S, dtype=float), np.asarray(K, dtype=float)
    intrinsic = np.maximum(np.where(is_call, S - K, K - S), 0.0)
    expired = (dt == 0) & (S > 0) & (K > 0) & (np.asarray(sigma) >= 0)
    return np.where(expired, intrinsic, levels[0][..., 0])[()]


def binomial_greeks(S, K, tau, sigma, is_call, r=0.0, q=0.0, steps=500, american=False) -> dict:
    """delta, gamma and theta read off the first nodes of the tree; vega and rho by bump and reprice."""
    levels, dt, u = _backward(S, K, tau, sigma, is_call, r, q, steps, american)
    S, sigma, r = (np.asarray(x, dtype=float) for x in (S, sigma, r))
    v0, v1, v2 = levels[0][..., 0], levels[1], levels[2]
    with np.errstate(all="ignore"):
        slope_up = (v2[..., 2] - v2[..., 1]) / (S * u**2 - S)
        slope_down = (v2[..., 1] - v2[..., 0]) / (S - S / u**2)
        out = {
            "delta": (v1[..., 1] - v1[..., 0]) / (S * u - S / u),
            "gamma": (slope_up - slope_down) / ((S * u**2 - S / u**2) / 2),
            "theta": (v2[..., 1] - v0) / (2 * dt),  # the middle node at step 2 is back at spot S
        }

    def reprice(vol, rate):
        return binomial_price(S, K, tau, vol, is_call, rate, q, steps, american)

    # The tree price is slightly saw-toothed in vol and rate, so a very small bump would amplify the noise.
    dv, dr = 0.05 * sigma, 0.01
    with np.errstate(all="ignore"):
        out["vega"] = (reprice(sigma + dv, r) - reprice(sigma - dv, r)) / (2 * dv)
    out["rho"] = (reprice(sigma, r + dr) - reprice(sigma, r - dr)) / (2 * dr)
    return out
