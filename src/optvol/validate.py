"""Checks of the pricing code against theory and published values. Writes results/validation.json."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from . import black, mc, tree

# Published value and the number of decimals printed. Hull = Options, Futures, and Other Derivatives;
# Haug = The Complete Guide to Option Pricing Formulas.
HULL_GREEKS = {"delta": (0.522, 3), "gamma": (0.066, 3), "vega": (12.1, 1),
               "theta": (-4.31, 2), "rho": (8.91, 2)}
# Longstaff & Schwartz (2001), Table 1, finite-difference puts, exercisable 50 times a year. K = 40, r = 6%.
# Rows are S; columns are (sigma, T) = (.2, 1), (.2, 2), (.4, 1), (.4, 2).
LS_PUTS = {
    36: (4.478, 4.840, 7.101, 8.508),
    38: (3.250, 3.745, 6.148, 7.670),
    40: (2.314, 2.885, 5.312, 6.920),
    42: (1.617, 2.212, 4.582, 6.248),
    44: (1.110, 1.690, 3.948, 5.647),
}


def published_values() -> dict:
    bs = black.bs_price
    rows = [
        ("Hull, BSM, call", bs(42, 40, 0.5, 0.2, True, 0.1), 4.76, 2),
        ("Hull, BSM, put", bs(42, 40, 0.5, 0.2, False, 0.1), 0.81, 2),
        ("Hull, index call with dividend yield",
         bs(930, 900, 2 / 12, 0.2, True, 0.08, 0.03), 51.83, 2),
        ("Hull, Black-76 put",
         black.price(20, 20, 4 / 12, 0.25, False, np.exp(-0.09 * 4 / 12)), 1.12, 2),
        ("Haug, Merton put with dividend yield", bs(100, 95, 0.5, 0.2, False, 0.1, 0.05), 2.4648, 4),
        ("Haug, Black-76 call", black.price(19, 19, 0.75, 0.28, True, np.exp(-0.1 * 0.75)), 1.7011, 4),
        ("Hull, American put, 500 steps",
         tree.binomial_price(50, 50, 5 / 12, 0.4, False, 0.1, steps=500, american=True), 4.283, 3),
    ]
    g = black.bs_greeks(49, 50, 0.3846, 0.2, True, 0.05)
    rows += [(f"Hull, greeks example, {k}", g[k], ref, digits) for k, (ref, digits) in HULL_GREEKS.items()]
    table = [{"source": source, "ours": float(ours), "published": ref,
              "matches_as_printed": round(float(ours), digits) == ref} for source, ours, ref, digits in rows]

    S = np.array(list(LS_PUTS))[:, None]
    # 40 tree steps between exercise dates, so 2000 steps for one year and 4000 for two
    ours = np.hstack([
        tree.binomial_price(S, 40, T, sigma, False, 0.06, steps=2000 * T, american=True, exercise_every=40)
        for sigma, T in ((0.2, 1), (0.2, 2), (0.4, 1), (0.4, 2))])
    error = np.abs(ours - np.array(list(LS_PUTS.values())))
    return {
        "table": table,
        "all_match_as_printed": all(r["matches_as_printed"] for r in table),
        "longstaff_schwartz_puts_50_exercise_dates_a_year": {
            "n": error.size, "max_abs_error": float(error.max()), "median_abs_error": float(np.median(error)),
        },
    }


def random_contracts(n: int, seed: int = 0) -> dict:
    """Wide random set: one hour to three years, 5% to 300% vol, strikes within 5 sd of the forward."""
    rng = np.random.default_rng(seed)
    tau = np.exp(rng.uniform(np.log(1 / 8766), np.log(3), n))
    sigma = np.exp(rng.uniform(np.log(0.05), np.log(3), n))
    F = np.exp(rng.uniform(np.log(10), np.log(1e5), n))
    K = F * np.exp(rng.uniform(-5, 5, n) * sigma * np.sqrt(tau))
    return dict(F=F, K=K, tau=tau, sigma=sigma, is_call=rng.random(n) < 0.5, df=rng.uniform(0.8, 1, n))


def parity() -> dict:
    c = random_contracts(100_000)
    call, put = (black.price(**{**c, "is_call": flag}) for flag in (True, False))
    error = np.abs(call - put - c["df"] * (c["F"] - c["K"])) / np.maximum(c["F"], c["K"])
    return {"n": error.size, "max_abs_error_relative_to_price_scale": float(error.max())}


def greeks_vs_finite_differences() -> dict:
    """Largest relative error of each spot greek against a fourth-order central difference."""
    S, K, tau, sigma, is_call = (a.ravel() for a in np.meshgrid(
        [100.0], [70.0, 85.0, 95.0, 100.0, 108.0, 120.0, 140.0],
        [0.1, 0.5, 2.0], [0.2, 0.5, 1.0], [True, False]))
    base = dict(S=S, K=K, tau=tau, sigma=sigma, is_call=is_call, r=0.05, q=0.02)
    g = black.bs_greeks(**base)

    def diff(fn, name, h):
        f = [fn(**{**base, name: base[name] + m * h}) for m in (-2, -1, 1, 2)]
        return (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h)

    numeric = {
        "delta": diff(black.bs_price, "S", 1e-3 * S),
        "gamma": diff(lambda **k: black.bs_greeks(**k)["delta"], "S", 1e-3 * S),
        "vega": diff(black.bs_price, "sigma", 1e-3),
        "theta": -diff(black.bs_price, "tau", 1e-2 * tau),
        "rho": diff(black.bs_price, "r", 1e-3),
    }
    # scale by the largest value on the grid as well, so a greek crossing zero does not divide by ~0
    return {k: float(np.max(np.abs(g[k] - v) / np.maximum(np.abs(v), 1e-3 * np.abs(v).max())))
            for k, v in numeric.items()}


def iv_round_trip() -> dict:
    c = random_contracts(100_000, seed=1)
    prices = black.price(**c)
    args = (prices, c["F"], c["K"], c["tau"], c["is_call"], c["df"])
    times = []
    for _ in range(3):
        start = time.perf_counter()
        iv = black.implied_vol(*args)
        times.append(time.perf_counter() - start)
    error = np.abs(iv - c["sigma"])
    itm = np.where(c["is_call"], c["F"] > c["K"], c["F"] < c["K"])
    reprice = np.abs(black.price(**{**c, "sigma": iv}) - prices) / np.maximum(c["F"], c["K"])
    return {
        "n": iv.size,
        "max_abs_vol_error_otm": float(np.nanmax(error[~itm])),
        "max_abs_vol_error_itm": float(np.nanmax(error[itm])),
        "max_reprice_error_relative_to_price_scale": float(np.nanmax(reprice)),
        "n_nan_otm": int(np.isnan(iv[~itm]).sum()),
        "n_nan_itm_time_value_lost_to_rounding": int(np.isnan(iv[itm]).sum()),
        "quotes_per_second": round(iv.size / min(times), -4),
    }


def tree_convergence() -> dict:
    """Maximum error over strikes. The order is the slope of log(error) on log(steps)."""
    K, steps = np.linspace(80, 120, 21), [50, 100, 200, 400, 800, 1600]
    exact = black.bs_price(100, K, 1.0, 0.3, False, 0.05, 0.02)
    prices = [tree.binomial_price(100, K, 1.0, 0.3, False, 0.05, 0.02, n) for n in steps]
    errors = [float(np.abs(p - exact).max()) for p in prices]
    return {"steps": steps, "max_abs_error": errors,
            "observed_order": float(-np.polyfit(np.log(steps), np.log(errors), 1)[0])}


def asian_two_fixings(S, K, tau, sigma, r) -> float:
    """Exact arithmetic Asian call with two fixings, by one-dimensional quadrature.

    Given the first fixing S1, the payoff max((S1 + S2)/2 - K, 0) is half a European call on S2 with
    strike 2K - S1, or a forward once that strike is negative.
    """
    h = tau / 2

    def integrand(z):
        s1 = S * np.exp((r - sigma**2 / 2) * h + sigma * np.sqrt(h) * z)
        strike = 2 * K - s1
        call = black.bs_price(s1, strike, h, sigma, True, r) if strike > 0 else s1 - strike * np.exp(-r * h)
        return 0.5 * call * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)

    kink = (np.log(2 * K / S) - (r - sigma**2 / 2) * h) / (sigma * np.sqrt(h))
    return float(np.exp(-r * h) * quad(integrand, -10, 10, points=[kink], epsabs=1e-11, limit=200)[0])


def monte_carlo(n_seeds: int = 300) -> dict:
    """Coverage of the 95% interval over independent seeds, and variance relative to plain Monte Carlo."""
    contract = dict(S=100.0, K=105.0, tau=1.0, sigma=0.3, is_call=True, r=0.05)
    cases = {
        "european": (mc.mc_european, {}, float(black.bs_price(**contract))),
        "asian_2_fixings": (mc.mc_asian, {"n_fixings": 2}, asian_two_fixings(100.0, 105.0, 1.0, 0.3, 0.05)),
    }
    out = {"n_seeds": n_seeds, "coverage_95": {}, "variance_reduction_vs_plain": {}}
    for name, (fn, extra, true) in cases.items():
        runs = np.array([fn(**contract, **extra, n_paths=10_000, seed=s)[:2] for s in range(n_seeds)])
        z = (runs[:, 0] - true) / runs[:, 1]
        out["coverage_95"][name] = {"true_price": true, "coverage": float(np.mean(np.abs(z) < 1.96)),
                                    "mean_z": float(z.mean()), "std_z": float(z.std(ddof=1))}
    cases = {"european": (mc.mc_european, {}), "asian_12_fixings": (mc.mc_asian, {"n_fixings": 12})}
    for name, (fn, extra) in cases.items():
        def variance(antithetic, control, fn=fn, extra=extra):
            result = fn(**contract, **extra, n_paths=200_000, antithetic=antithetic, control=control)
            return result.stderr**2

        plain = variance(False, False)
        out["variance_reduction_vs_plain"][name] = {
            "antithetic": plain / variance(True, False),
            "control": plain / variance(False, True),
            "both": plain / variance(True, True),
        }
    return out


def run(out_dir) -> dict:
    results = {
        "published_values": published_values(),
        "put_call_parity": parity(),
        "greeks_max_relative_error": greeks_vs_finite_differences(),
        "implied_vol_round_trip": iv_round_trip(),
        "tree_convergence": tree_convergence(),
        "monte_carlo": monte_carlo(),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
