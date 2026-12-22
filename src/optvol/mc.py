"""Monte Carlo prices under geometric Brownian motion, with antithetic paths and a control variate.

Each draw Z is used twice, as Z and -Z. The two paths of a pair are dependent, so the pair average is the
independent observation, and the standard error is computed over pair averages, never over single paths.

A control variate is a second payoff C with known mean. We average Y - beta (C - E[C]), where
beta = Cov(Y, C) / Var(C) minimises the variance.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .black import price as black_price


class MCResult(NamedTuple):
    price: float
    stderr: float
    n_paths: int


def _check(S, K, tau, sigma, n_paths):
    if not (S > 0 and K > 0 and tau >= 0 and sigma >= 0):
        raise ValueError("need S > 0, K > 0, tau >= 0 and sigma >= 0")
    if n_paths < 4 or n_paths % 2:
        raise ValueError("n_paths must be an even number, at least 4")


def _normals(seed, n_paths, n_steps, antithetic):
    """(n_paths, n_steps) standard normals; when antithetic, the second half is minus the first."""
    rng = np.random.default_rng(seed)
    if not antithetic:
        return rng.standard_normal((n_paths, n_steps))
    z = rng.standard_normal((n_paths // 2, n_steps))
    return np.concatenate([z, -z])


def _estimate(payoff, control, control_mean, antithetic, use_control) -> MCResult:
    n_paths = payoff.size
    if not (np.isfinite(payoff).all() and np.isfinite(control).all() and np.isfinite(control_mean)):
        raise ValueError("inputs too extreme: simulated prices overflow")
    if antithetic:
        payoff, control = (x.reshape(2, -1).mean(axis=0) for x in (payoff, control))
    fitted = 1  # parameters estimated from the sample: the mean, and beta if there is a control
    if use_control and control.var() > 0:
        c = control - control.mean()
        beta = (c @ payoff) / (c @ c)
        payoff = payoff - beta * (control - control_mean)
        fitted = 2
    stderr = payoff.std(ddof=fitted) / np.sqrt(payoff.size)
    return MCResult(float(payoff.mean()), float(stderr), n_paths)


def mc_european(S, K, tau, sigma, is_call, r=0.0, q=0.0, n_paths=200_000, seed=0,
                antithetic=True, control=True) -> MCResult:
    """European option. Control: the discounted terminal spot, whose mean is S exp(-q tau)."""
    _check(S, K, tau, sigma, n_paths)
    z = _normals(seed, n_paths, 1, antithetic)[:, 0]
    terminal = S * np.exp((r - q - sigma**2 / 2) * tau + sigma * np.sqrt(tau) * z)
    df = np.exp(-r * tau)
    payoff = df * np.maximum(terminal - K if is_call else K - terminal, 0.0)
    return _estimate(payoff, df * terminal, S * np.exp(-q * tau), antithetic, control)


def geometric_asian_price(S, K, tau, sigma, is_call, r=0.0, q=0.0, n_fixings=12):
    """Closed form for the geometric average of n equally spaced fixings, the last one at expiry.

    The average of the log fixings is normal, so this is Black-76 with that mean and variance.
    """
    n = n_fixings
    mean = np.log(S) + (r - q - sigma**2 / 2) * tau * (n + 1) / (2 * n)
    var = sigma**2 * tau * (n + 1) * (2 * n + 1) / (6 * n**2)
    return black_price(np.exp(mean + var / 2), K, 1.0, np.sqrt(var), is_call, np.exp(-r * tau))


def mc_asian(S, K, tau, sigma, is_call, r=0.0, q=0.0, n_fixings=12, n_paths=100_000, seed=0,
             antithetic=True, control=True) -> MCResult:
    """Arithmetic-average Asian option on n equally spaced fixings. Control: the geometric-average one."""
    _check(S, K, tau, sigma, n_paths)
    if n_fixings < 1:
        raise ValueError("n_fixings must be at least 1")
    dt = tau / n_fixings
    z = _normals(seed, n_paths, n_fixings, antithetic)
    log_path = np.log(S) + np.cumsum((r - q - sigma**2 / 2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    w, df = (1.0 if is_call else -1.0), np.exp(-r * tau)
    arithmetic = df * np.maximum(w * (np.exp(log_path).mean(axis=1) - K), 0.0)
    geometric = df * np.maximum(w * (np.exp(log_path.mean(axis=1)) - K), 0.0)
    known = geometric_asian_price(S, K, tau, sigma, is_call, r, q, n_fixings)
    return _estimate(arithmetic, geometric, known, antithetic, control)
