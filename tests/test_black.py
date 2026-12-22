import time

import numpy as np
import pytest

from optvol import black
from optvol.validate import random_contracts

GRID = [g.ravel() for g in np.meshgrid(  # K, tau, sigma, is_call
    [60.0, 90.0, 100.0, 115.0, 170.0], [0.02, 0.5, 2.0], [0.15, 0.6, 1.5], [True, False])]


def test_published_values():
    # Hull, BSM example; Haug (Merton put with dividends; Black-76)
    assert black.bs_price(42, 40, 0.5, 0.2, [True, False], r=0.1) == pytest.approx([4.76, 0.81], abs=0.005)
    assert black.bs_price(100, 95, 0.5, 0.2, False, r=0.1, q=0.05) == pytest.approx(2.4648, abs=5e-5)
    assert black.price(19, 19, 0.75, 0.28, True, np.exp(-0.075)) == pytest.approx(1.7011, abs=5e-5)


def test_parity_and_no_arbitrage_bounds():
    c = random_contracts(20_000)
    F, K, df = c["F"], c["K"], c["df"]
    call, put = (black.price(**{**c, "is_call": flag}) for flag in (True, False))
    assert np.all(np.abs(call - put - df * (F - K)) <= 1e-14 * np.maximum(F, K))
    assert np.all((call >= df * np.maximum(F - K, 0)) & (call <= df * F * (1 + 1e-14)))
    assert np.all((put >= df * np.maximum(K - F, 0)) & (put <= df * K * (1 + 1e-14)))


def test_monotone_and_convex_in_strike_and_increasing_in_vol():
    K = np.linspace(50, 200, 301)
    call = black.price(100, K, 0.5, 0.6, True)
    assert np.all(np.diff(call) < 0) and np.all(np.diff(call, 2) > 0)
    assert np.all(np.diff(black.price(100, 130, 0.5, np.linspace(0.05, 5, 200), True)) > 0)


@pytest.mark.parametrize("tau, sigma", [(0.0, 0.5), (0.5, 0.0), (0.0, 0.0)])
def test_no_volatility_left_gives_intrinsic(tau, sigma):
    K = np.array([90.0, 100.0, 110.0])
    assert black.price(100, K, tau, sigma, True, 0.9) == pytest.approx([9, 0, 0])
    assert black.price(100, K, tau, sigma, False, 0.9) == pytest.approx([0, 0, 9])
    g = black.greeks(100, K, tau, sigma, True, 0.9)
    assert g["delta"][[0, 2]] == pytest.approx([0.9, 0]) and np.isnan(g["delta"][1])
    assert np.all(g["gamma"][[0, 2]] == 0) and np.all(g["vega"][[0, 2]] == 0)


def test_invalid_inputs_give_nan_and_do_not_spoil_neighbours():
    p = black.price([100, -1, 100, 100, 100, np.nan], [100, 100, 0, 100, 100, 100], [1, 1, 1, -1, 1, 1],
                    [0.2, 0.2, 0.2, 0.2, -0.2, 0.2], True)
    assert np.isfinite(p[0]) and np.all(np.isnan(p[1:]))


def test_broadcasting_and_scalars():
    assert np.isscalar(black.price(100, 100, 1, 0.2, True))
    p = black.price(100, np.array([90, 100, 110]), np.array([[0.5], [1.0]]), 0.2, True)
    assert p.shape == (2, 3) and p[1, 2] == black.price(100, 110, 1.0, 0.2, True)
    iv = black.implied_vol(p, 100, np.array([90, 100, 110]), np.array([[0.5], [1.0]]), True)
    assert iv == pytest.approx(np.full((2, 3), 0.2), abs=1e-12)


def _slope(fn, base, name, h):
    return (fn(**{**base, name: base[name] + h}) - fn(**{**base, name: base[name] - h})) / (2 * h)


def test_forward_greeks_match_finite_differences():
    K, tau, sigma, is_call = GRID
    base = dict(F=np.full(K.shape, 100.0), K=K, tau=tau, sigma=sigma, is_call=is_call, df=0.95)
    g = black.greeks(**base)
    dF = 1e-3 * sigma * np.sqrt(tau) * 100
    checks = {
        "delta": _slope(black.price, base, "F", dF),
        "gamma": _slope(lambda **k: black.greeks(**k)["delta"], base, "F", dF),
        "vega": _slope(black.price, base, "sigma", 1e-4),
        "theta": -_slope(black.price, base, "tau", 1e-3 * tau),
        "vanna": _slope(lambda **k: black.greeks(**k)["delta"], base, "sigma", 1e-4),
        "volga": _slope(lambda **k: black.greeks(**k)["vega"], base, "sigma", 1e-4),
    }
    for name, numeric in checks.items():
        atol = 1e-5 * np.abs(numeric).max()
        np.testing.assert_allclose(g[name], numeric, rtol=1e-3, atol=atol, err_msg=name)


def test_spot_greeks_match_finite_differences():
    K, tau, sigma, is_call = GRID
    base = dict(S=np.full(K.shape, 100.0), K=K, tau=tau, sigma=sigma, is_call=is_call, r=0.06, q=0.02)
    g = black.bs_greeks(**base)
    dS = 1e-3 * sigma * np.sqrt(tau) * 100
    checks = {
        "delta": _slope(black.bs_price, base, "S", dS),
        "gamma": _slope(lambda **k: black.bs_greeks(**k)["delta"], base, "S", dS),
        "vega": _slope(black.bs_price, base, "sigma", 1e-4),
        "theta": -_slope(black.bs_price, base, "tau", 1e-3 * tau),
        "rho": _slope(black.bs_price, base, "r", 1e-4),
    }
    for name, numeric in checks.items():
        atol = 1e-5 * np.abs(numeric).max()
        np.testing.assert_allclose(g[name], numeric, rtol=1e-3, atol=atol, err_msg=name)


def test_iv_round_trip_on_wide_random_grid():
    c = random_contracts(50_000, seed=3)
    p = black.price(**c)
    iv = black.implied_vol(p, c["F"], c["K"], c["tau"], c["is_call"], c["df"])
    itm = np.where(c["is_call"], c["F"] > c["K"], c["F"] < c["K"])
    assert np.max(np.abs(iv - c["sigma"])[~itm]) < 1e-10
    # Deep in the money the vol is not pinned down by a rounded price, but the price must come back.
    scale = np.maximum(c["F"], c["K"])
    assert np.nanmax(np.abs(black.price(**{**c, "sigma": iv}) - p) / scale) < 1e-14


@pytest.mark.parametrize("K, tau, sigma", [
    (100, 1e-7, 0.5), (100.01, 1e-7, 0.5), (1000, 0.1, 0.5), (5, 0.1, 0.4),
    (100, 1, 5.0), (300, 2, 5.0), (100, 1, 1e-4)])
def test_iv_extreme_out_of_the_money(K, tau, sigma):
    is_call = K >= 100
    p = black.price(100, K, tau, sigma, is_call)
    assert black.implied_vol(p, 100, K, tau, is_call) == pytest.approx(sigma, rel=1e-8)


def test_iv_is_nan_outside_bounds():
    price = [0.0, -1.0, 100.0, 120.0, np.nan]
    assert np.all(np.isnan(black.implied_vol(price, 100, 110, 0.5, True)))
    assert np.isnan(black.implied_vol(19.0, 100, 80, 0.5, True))  # below intrinsic
    assert np.isnan(black.implied_vol(20.0, 100, 80, 0.5, True))  # exactly intrinsic: vol not identified
    assert np.isnan(black.implied_vol(80.0, 100, 80, 0.5, False))  # a put is worth less than its strike
    assert np.isnan(black.implied_vol(5.0, 100, 100, 0.0, True))
    assert black.implied_vol(np.array([]), 100, 100, 1.0, True).shape == (0,)


def test_iv_is_fast():
    c = random_contracts(100_000)
    p = black.price(**c)
    start = time.perf_counter()
    black.implied_vol(p, c["F"], c["K"], c["tau"], c["is_call"], c["df"])
    assert time.perf_counter() - start < 2
