from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from optvol import attribution as at, data, hedging as hd
from optvol.black import greeks, price
from test_hedging import fake_market

HOUR = 1 / hd.HOURS_PER_YEAR
START = pd.Timestamp("2024-01-01 08:00")


def make_book(spot, vol, strike=100.0, rate=0.0) -> hd.Book:
    """One call per row, expiring in the last column, sold at its Black-76 price."""
    spot = np.atleast_2d(spot).astype(float)
    n, m = spot.shape
    vol, tau = np.broadcast_to(vol, spot.shape), np.broadcast_to((m - 1 - np.arange(m)) * HOUR, spot.shape)
    forward = spot * np.exp(rate * tau)
    dead = np.zeros(spot.shape, dtype=bool)
    p = pd.DataFrame({"ts": START, "expiry": START + (m - 1) * hd.HOUR, "strike": strike, "is_call": True,
                      "spot": spot[:, 0], "mid": price(forward[:, 0], strike, tau[:, 0], vol[:, 0], True)},
                     index=range(n))
    return hd.Book(p, spot, forward, tau, vol, vol, dead, dead)


def gbm(n, m, sigma, seed=0):
    z = np.random.default_rng(seed).standard_normal((n, m - 1))
    steps = sigma * np.sqrt(HOUR) * z - sigma**2 * HOUR / 2
    return 100 * np.exp(np.cumsum(np.column_stack([np.zeros(n), steps]), axis=1))


@pytest.fixture(scope="module")
def market():
    return fake_market()


@pytest.fixture(scope="module")
def book(market):
    return hd.build_book(*market)


# ---------------------------------------------------------------- attribution

@pytest.mark.parametrize("step", [1, 24, None])
@pytest.mark.parametrize("vol_first", [False, True])
def test_terms_add_up_to_the_ledger(book, step, vol_first):
    """The ledger knows nothing about the terms, and the mid is moved so that entry_mark is not 0."""
    book = replace(book, positions=book.positions.assign(mid=book.positions["mid"] + 7))
    hold = hd._closed(book, hd.rebalance_every(hd.hedge_ratio(book), step))
    ledger = hd.backtest(book, {"x": hold})["gross"]["x"]
    for multiple in (1.0, 4.0):  # 1.0 puts many hours in the jump term
        terms = at.attribute(book, hold, multiple, vol_first)
        assert list(terms) == at.TERMS
        np.testing.assert_allclose(terms.sum(axis=1), ledger, atol=1e-9)
        np.testing.assert_allclose(terms["entry_mark"], 700 / book.positions["spot"], atol=1e-7)
    assert (at.attribute(book, hold, 1.0)["jump"] != 0).all()


def test_every_term_of_one_hour_by_hand():
    """One hour of a two-hour option with spot, vol and basis all moving; the second hour is flat."""
    spot, vol, K = np.array([100.0, 100.2, 100.2]), np.array([0.5, 0.52, 0.52]), 100.5
    book = make_book(spot, vol, K, rate=2.0)
    hold = np.array([[0.3, 0.0, 0.0]])
    F0, F1, dF = 100 * np.exp(4 * HOUR), 100.2 * np.exp(2 * HOUR), 0.2 * np.exp(4 * HOUR)
    g0, g1 = greeks(F0, K, 2 * HOUR, 0.5, True), greeks(F0, K, HOUR, 0.5, True)

    def v(F, vol, hours):
        return price(F, K, hours * HOUR, vol, True)

    first = {"gamma_theta": g0["delta"] * dF - v(F0 + dF, 0.5, 1) + v(F0, 0.5, 2),
             "stale_delta": (0.3 - g0["delta"] * F0 / 100) * 0.2,
             "vega": -g1["vega"] * 0.02, "vanna": -g1["vanna"] * dF * 0.02,
             "volga": -g1["volga"] * 0.02**2 / 2,
             "carry": v(F0 + dF, 0.52, 1) - v(F1, 0.52, 1), "jump": 0.0, "entry_mark": 0.0}
    vol_leg = v(F0 + dF, 0.52, 1) - v(F0 + dF, 0.5, 1)
    first["residual"] = -vol_leg - first["vega"] - first["vanna"] - first["volga"]
    # second hour: only time value (constant-vol leg at an unchanged F*) and the last of the basis
    first["gamma_theta"] += v(F1, 0.52, 1) - max(F1 - K, 0)
    first["carry"] += max(F1 - K, 0) - max(100.2 - K, 0)
    terms = at.attribute(book, hold).iloc[0]
    for name, value in first.items():
        assert terms[name] == pytest.approx(value, abs=1e-10), name
    assert abs(terms["residual"]) < 0.05 * abs(terms["vega"])


def test_constant_vol_world_is_all_gamma_theta():
    sigma, m = 0.5, 10 * 24 + 1
    book = make_book(gbm(2000, m, sigma), sigma)
    terms = at.attribute(book, hd.hedge_ratio(book))
    others = ["vega", "vanna", "volga", "residual", "carry", "stale_delta"]
    assert terms[others].abs().to_numpy().max() < 1e-10
    p = book.positions
    vega = greeks(100, 100, book.tau[0, 0], sigma, True)["vega"]
    assert terms["gamma_theta"].std() == pytest.approx(hd.discrete_hedge_std(vega, sigma, m - 1), rel=0.07)
    expiry = pd.Series(pd.Timestamp("2024-01-05") + pd.to_timedelta(np.arange(len(p)) % 20, "D"))
    shares = at.variance_shares(terms, expiry)
    assert shares["gamma_theta"]["share"] > 0.98
    daily = at.attribute(book, hd._closed(book, hd.rebalance_every(hd.hedge_ratio(book), 24)))
    assert at.variance_shares(daily, expiry)["stale_delta"]["share"] > 0.8  # moves add up between hedges


def test_vol_only_shock_is_vega_and_is_paid_back_by_theta():
    spot = np.full((2, 49), 100.0)
    vol = np.full((2, 49), 0.5)
    vol[1, 10:] = 0.6
    terms = at.attribute(make_book(spot, vol, 101.0), np.zeros((2, 49)))
    tau = 38 * HOUR
    vol_leg = price(100, 101, tau, 0.6, True) - price(100, 101, tau, 0.5, True)
    calm, shocked = terms.iloc[0], terms.iloc[1]
    assert shocked[at.VOL_TERMS].sum() == pytest.approx(-vol_leg, abs=1e-12)
    assert shocked["vega"] == pytest.approx(-0.1 * greeks(100, 101, tau, 0.5, True)["vega"])
    assert abs(shocked["vega"] + vol_leg) < 0.05 * vol_leg
    assert shocked["jump"] == shocked["vanna"] == calm["vega"] == 0
    assert shocked["gamma_theta"] - calm["gamma_theta"] == pytest.approx(vol_leg)  # nets out by expiry


def test_injected_jump_lands_in_the_jump_term():
    spot, vol = np.full((1, 49), 100.0), np.full((1, 49), 0.5)
    spot[0, 20:] = 110.0
    vol[0, 20:] = 0.7
    book = make_book(spot, vol)
    hold = hd.hedge_ratio(book)
    terms = at.attribute(book, hold).iloc[0]
    before, after = price(100, 100, 29 * HOUR, 0.5, True), price(110, 100, 28 * HOUR, 0.7, True)
    assert terms["jump"] == pytest.approx(before - after + 10 * hold[0, 19])
    assert terms["vega"] == terms["vanna"] == terms["volga"] == 0
    assert at.is_jump(book).sum() == 1 and at.is_jump(book)[0, 19]


def test_jump_threshold_uses_the_hourly_std():
    std = 0.5 * np.sqrt(HOUR)
    spot = 100 * np.exp(np.cumsum([0, 3.9 * std, -4.1 * std, 4.1 * std, 0]))
    assert at.is_jump(make_book(spot, 0.5)).tolist() == [[False, True, True, False]]
    assert at.is_jump(make_book(spot, 0.5), 3.0).tolist() == [[True, True, True, False]]
    vol = np.array([0.5, 1.0, 0.5, 0.5, 0.5])  # the limit uses the vol known before the move, not after it
    assert at.is_jump(make_book(spot, vol)).tolist() == [[False, False, True, False]]


def test_variance_shares_by_hand():
    terms = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.0, 0.0, 2.0, -2.0]})
    expiry = pd.Series(pd.to_datetime(["2024-01-05", "2024-01-05", "2024-01-12", "2024-01-12"]))
    out = at.variance_shares(terms, expiry)
    # totals 1, 2, 5, 2: var 2.25; cov(a, total) = 28/4 - 2.5 * 2.5 = 0.75; cov(b, total) = 6/4 - 0
    assert out["a"]["share"] == pytest.approx(0.75 / 2.25) and out["b"]["share"] == pytest.approx(1.5 / 2.25)
    assert (out["a"]["mean"], out["a"]["std"]) == pytest.approx((2.5, np.sqrt(1.25)))
    # with 2 expiries a block of 3 always draws both once, so the interval collapses on the estimate
    assert out["a"]["ci"] == pytest.approx([1 / 3, 1 / 3])


def test_share_intervals_match_a_slow_bootstrap():
    rng = np.random.default_rng(3)
    terms = pd.DataFrame(rng.standard_normal((60, 2)) * [1, 2], columns=["a", "b"])
    group = np.sort(rng.integers(0, 8, 60))
    expiry = pd.Series(START + pd.to_timedelta(group * 7, "D"))
    _, draw = hd.block_draws(expiry)
    slow = []
    for d in draw:
        x = np.concatenate([terms.to_numpy()[group == e] for e in d])
        slow.append(np.cov(x[:, 0], x.sum(axis=1), ddof=0)[0, 1] / x.sum(axis=1).var())
    assert at.variance_shares(terms, expiry)["a"]["ci"] == pytest.approx(np.percentile(slow, [2.5, 97.5]))


# ---------------------------------------------------------------- minimum-variance delta

def vol_market(beta: float, seed: int = 1, noise: float = 0.0, days: int = 60):
    """Hourly spot, but quotes only at 08:00: one expiry far away, flat smile, vol = level - beta * return."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01 08:00", periods=days * 24 + 1, freq="h")
    r = 0.005 * rng.standard_normal(len(ts))
    close = pd.Series(30_000 * np.exp(np.cumsum(r)), index=ts)
    level = pd.Series(0.6 - beta * np.cumsum(r) + noise * rng.standard_normal(len(ts)), index=ts)
    expiries = ts[0] + pd.to_timedelta(np.arange(8, days + 30, 8), "D")
    grid = pd.MultiIndex.from_product([ts[::24], expiries, np.arange(16_000, 60_000, 1_000.0), [False, True]],
                                      names=["ts", "expiry", "strike", "is_call"]).to_frame(index=False)
    grid["tau"] = (grid["expiry"] - grid["ts"]) / pd.Timedelta(days=365.25)
    grid = grid[(grid["tau"] > 0) & (grid["tau"] * 365.25 < 36)].reset_index(drop=True)
    F, vol = close.reindex(grid["ts"]).to_numpy(), level.reindex(grid["ts"]).to_numpy()
    grid["mid"] = price(F, grid["strike"], grid["tau"], vol, grid["is_call"])
    grid["bid"], grid["ask"] = 0.99 * grid["mid"], 1.01 * grid["mid"]
    return grid, close


def panel_of(options, close):
    vols = hd.quoted_vols(options, hd.implied_forwards(options))
    return at.daily_panel(options, vols, close), vols


def with_hull_white(panel):
    fits = at.fit_walk_forward(panel)
    extra = at.hull_white(fits, panel["ts"].to_numpy(), panel["call_delta"], panel["vega_rt"])
    return fits, panel.assign(hull_white=extra).dropna(subset=["hull_white", "error"])


def test_panel_row_by_hand():
    options, close = vol_market(1.0)
    panel, _ = panel_of(options, close)
    assert (panel["call_delta"].between(0.05, 0.95) & (panel["tau"] * 365.25).between(1.99, 35.01)).all()
    for i in (0, len(panel) // 2):
        r = panel.iloc[i]
        same = options[(options["expiry"] == r["expiry"]) & (options["strike"] == r["strike"])
                       & (options["is_call"] == r["is_call"])].set_index("ts")["mid"]
        S0, S1 = close[r["ts"]], close[r["ts"] + pd.Timedelta(days=1)]
        g = greeks(S0, r["strike"], r["tau"], r["iv"], r["is_call"])  # forward = spot in this market
        error = (same[r["ts"] + pd.Timedelta(days=1)] - same[r["ts"]] - g["delta"] * (S1 - S0)) / S0
        assert r["error"] == pytest.approx(error, rel=1e-5)
        assert r["vega_rt"] == pytest.approx(g["vega"] / (S0 * np.sqrt(r["tau"])), rel=1e-5)
        assert r["ret"] == pytest.approx(S1 / S0 - 1)


def test_fit_recovers_known_coefficients_and_expands():
    rng = np.random.default_rng(0)
    n = 40 * 30
    end = START + pd.to_timedelta(np.repeat(np.arange(1, 41), 30), "D")
    panel = pd.DataFrame({"end": end, "call_delta": rng.uniform(0.05, 0.95, n), "vega_rt": 0.3,
                          "ret": np.repeat(rng.normal(0, 0.02, 40), 30)})
    d = panel["call_delta"]
    panel["error"] = 0.3 * panel["ret"] * (0.4 - 0.7 * d + 0.2 * d**2)
    fits = at.fit_walk_forward(panel)
    assert len(fits) == 11 and fits.index[0] == START + pd.Timedelta(days=30)
    np.testing.assert_allclose(fits, np.tile([0.4, -0.7, 0.2], (11, 1)), atol=1e-8)
    # used from the hour after the last error ended, not in that hour
    t = np.array([fits.index[0], fits.index[0] + hd.HOUR], dtype="datetime64[ns]")
    extra = at.hull_white(fits, t, np.array([0.5, 0.5]), np.array([0.3, 0.3]))
    assert np.isnan(extra[0]) and extra[1] == pytest.approx(0.3 * (0.4 - 0.35 + 0.05))


def test_correction_is_zero_when_vol_ignores_spot_and_helps_when_it_does_not():
    _, none = with_hull_white(panel_of(*vol_market(0.0, noise=0.01))[0])
    _, linked = with_hull_white(panel_of(*vol_market(0.8, noise=0.002))[0])
    assert none["hull_white"].abs().max() < 0.03 and none["hull_white"].abs().mean() < 0.01  # in coins
    low, high = at.panel_gain(none, none[["hull_white"]])["hull_white"]["ci"]
    assert low < 0 < high
    # vol falls 0.8 points per 1% rise, so the best hedge is Black - 0.8 * vega / S. Hull-White cannot match
    # it exactly: it assumes a vol change shrinking with sqrt(tau), here it is the same for all expiries.
    linked["best"] = -0.8 * linked["vega_rt"] * np.sqrt(linked["tau"])
    assert linked["hull_white"].mean() == pytest.approx(linked["best"].mean(), rel=0.15)
    gain = at.panel_gain(linked, linked[["hull_white", "best"]])
    assert gain["hull_white"]["ci"][0] > 0
    assert 0.7 * gain["best"]["gain"] < gain["hull_white"]["gain"] < gain["best"]["gain"]


def test_panel_gain_by_hand():
    panel = pd.DataFrame({"ts": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
                          "error": [0.03, -0.01, 0.02], "ret": [0.1, 0.1, -0.1]})
    out = at.panel_gain(panel, pd.DataFrame({"m": [0.1, 0.0, -0.1]}))["m"]  # errors become 0.02, -0.01, 0.01
    assert out["gain"] == pytest.approx(1 - 6 / 14) and out["ci"] == pytest.approx([1 - 6 / 14] * 2)
    assert out["rmse"] == pytest.approx(100 * np.sqrt(6e-4 / 3))


def test_smile_slope_and_sticky_moneyness(market):
    """The fake smile is level + 0.5 k^2, so its slope is k."""
    options, close = market
    panel, vols = panel_of(options, close)
    k = np.log(panel["strike"] / panel["forward"])
    slope = at.smile_slope(k, panel["atm_vol"], panel["tau"], panel["c1"], panel["c2"])
    inside = k.abs() < 1.9 * panel["atm_vol"] * np.sqrt(panel["tau"])
    np.testing.assert_allclose(slope[inside], k[inside], atol=1e-6)
    # reprice after a small move of spot with the vol following K / F
    r, up = panel[inside].iloc[5], 1.0001
    level = r["iv"] - 0.5 * k[inside].iloc[5] ** 2

    def value(F):
        return price(F, r["strike"], r["tau"], level + 0.5 * np.log(r["strike"] / F) ** 2, r["is_call"])

    coins = (value(r["forward"] * up) - value(r["forward"] / up)) / (r["spot"] * (up - 1 / up))
    delta = greeks(r["forward"], r["strike"], r["tau"], r["iv"], r["is_call"])["delta"]
    black = delta * r["forward"] / r["spot"]
    assert black + r["sticky_moneyness"] == pytest.approx(coins, abs=1e-6)
    held = at.smile_slope(np.array([0.2, 0.3]), 0.5, 0.01, 0.1, 0.02)
    np.testing.assert_allclose(held, (0.1 + 2 * 0.02 * 2) / 0.05)  # z = 4 and 6 are both held at 2


def test_book_ratios_match_the_panel(market):
    """At entry the book and the panel see the same quotes, so the same option gets the same correction."""
    options, close = market
    panel, vols = panel_of(options, close)
    bk = hd.build_book(options, close, vols)
    fits = at.fit_walk_forward(panel, burn_in=5)
    ratios = at.book_ratios(bk, fits, at.fit_smiles(vols))
    np.testing.assert_array_equal(ratios["black"], hd.hedge_ratio(bk))
    panel["hw"] = at.hull_white(fits, panel["ts"].to_numpy(), panel["call_delta"], panel["vega_rt"])
    entry = bk.positions[["ts", "expiry", "strike"]].assign(row=range(len(bk.positions)))
    both = entry.merge(panel, on=["ts", "expiry", "strike"])
    assert len(both) > 20 and both["hw"].notna().sum() > 5
    for name, column in (("hull_white", "hw"), ("sticky_moneyness", "sticky_moneyness")):
        extra = (ratios[name] - ratios["black"])[both["row"], 0]
        np.testing.assert_allclose(extra, both[column], atol=1e-9)
    for ratio in ratios.values():
        assert (ratio[bk.tau == 0] == 0).all()
    later = (at.book_times(bk) > fits.index[0]) & (bk.tau > 0)
    np.testing.assert_array_equal(np.isfinite(ratios["hull_white"]), later | (bk.tau == 0))


@pytest.mark.parametrize("cut", ["2024-01-11 08:00", "2024-01-11 07:00"])
def test_min_variance_delta_does_not_look_ahead(market, cut):
    """08:00 is the refit time: an error ending then may only be used from 09:00."""
    options, close = market
    cut = pd.Timestamp(cut)

    def ratios(options, close):
        panel, vols = panel_of(options, close)
        bk = hd.build_book(options, close, vols)
        fits = at.fit_walk_forward(panel, burn_in=5)
        return bk, fits, at.book_ratios(bk, fits, at.fit_smiles(vols))

    bk, fits, a = ratios(options, close)
    changed_options, changed_close = options.copy(), close.copy()
    changed_options.loc[options["ts"] > cut, ["bid", "mid", "ask"]] *= 1.3
    changed_close[close.index > cut] *= 1.1
    other, other_fits, b = ratios(changed_options, changed_close)
    pd.testing.assert_frame_equal(fits[fits.index <= cut], other_fits[other_fits.index <= cut])
    assert not fits[fits.index > cut].iloc[0].equals(other_fits[other_fits.index > cut].iloc[0])
    n = int((bk.positions["ts"] <= cut).sum())
    seen = at.book_times(bk)[:n] <= cut
    for name in a:
        np.testing.assert_array_equal(a[name][:n][seen], b[name][:n][seen])
        assert not np.array_equal(a[name][:n], b[name][:n], equal_nan=True)
    # breaking only the fit that ends at the cut must not move the hedge made at the cut
    broken = fits.copy()
    broken.loc[broken.index >= cut] = 99.0
    c = at.book_ratios(bk, broken, at.fit_smiles(hd.quoted_vols(options, hd.implied_forwards(options))))
    np.testing.assert_array_equal(a["hull_white"][:n][seen], c["hull_white"][:n][seen])
    just_after = at.book_times(bk)[:n] == fits.index[fits.index >= cut][0] + hd.HOUR
    assert not np.isclose(a["hull_white"][:n][just_after], c["hull_white"][:n][just_after]).any()


def test_attribution_results_on_the_fake_market(book):
    book = replace(book, atm_vol=book.atm_vol / 2)  # so that a move of 2 real stds counts as a jump
    out = at.attribution_results(book)
    p, smile, jump = book.positions, hd.hedge_ratio(book), at.is_jump(book)
    alive_hours = ((p["expiry"] - p["ts"]) / hd.HOUR).sum()
    assert out["pct_position_hours_in_jumps"] == pytest.approx(100 * jump.sum() / alive_hours)
    assert out["pct_positions_with_a_jump"] == pytest.approx(100 * np.mean(jump.sum(axis=1) > 0))
    clock = {t + j * hd.HOUR for t, row in zip(p["ts"], jump) for j in np.flatnonzero(row)}
    assert out["n_jump_hours"] == len(clock) > 0
    wing = (p["bucket"] == "wing").to_numpy()
    terms = at.attribute(book, smile)[wing]
    table = out["marked_at_current_vol"]["1h"]["wing"]
    assert table["total_std"] == pytest.approx(terms.sum(axis=1).std(ddof=0))
    corr = np.corrcoef(terms["vega"], terms["gamma_theta"])[0, 1]
    assert table["corr_vega_gamma_theta"] == pytest.approx(corr)
    assert table["terms"] == at.variance_shares(terms, p.loc[wing, "expiry"])
    entry = out["marked_at_entry_vol"]["1h"]["all"]["terms"]
    assert entry["vega"]["std"] == 0 and entry["stale_delta"]["std"] > 0

    order = out["order_check_1h"]
    every = out["marked_at_current_vol"]["1h"]["all"]["terms"]
    assert order["vol_last"]["vol"] == pytest.approx(sum(every[t]["share"] for t in at.VOL_TERMS))
    assert order["vol_last"]["other"] == pytest.approx(every["carry"]["share"] + every["entry_mark"]["share"])
    assert order["vol_last"] != order["vol_first"]
    assert out["jump_multiple_check_1h"]["4.0"] == order["vol_last"]
    assert out["jump_multiple_check_1h"]["inf"]["jump"] == 0
    for shares in (*order.values(), *out["jump_multiple_check_1h"].values()):
        assert sum(shares.values()) == pytest.approx(1)


def test_min_variance_results_on_the_linked_market():
    options, close = vol_market(0.8, noise=0.002)
    panel, vols = panel_of(options, close)
    bk = hd.build_book(options, close, vols)
    out = at.min_variance_results(options, vols, close, bk)
    fits, test = with_hull_white(panel)
    below, methods = test[test["call_delta"] < 0.5], ["hull_white", "sticky_moneyness"]
    result = out["panel"]
    assert (result["n_options"], result["n_days"]) == (len(test), test["ts"].nunique())
    assert result["black_rmse_pct_of_spot"] == pytest.approx(100 * np.sqrt((test["error"] ** 2).mean()))
    dropped = 100 * panel["error"].isna().mean()
    assert result["pct_dropped_without_a_quote_one_day_later"] == pytest.approx(dropped) and dropped > 0
    assert result["all"] == at.panel_gain(test, test[methods])
    assert result["call_delta_below_half"] == at.panel_gain(below, below[methods])
    assert result["call_delta_above_half"] != result["call_delta_below_half"]
    np.testing.assert_allclose(out["coefficients"]["b"], fits["b"])

    ratios = at.book_ratios(bk, fits, at.fit_smiles(vols))
    late = (bk.positions["ts"] > fits.index[0]).to_numpy()  # the same positions for every method
    assert out["book"]["n_positions"] == late.sum() > 20
    for name, ratio in ratios.items():
        hold = hd._closed(bk, hd.rebalance_every(ratio, 4))
        pnl = {k: v["x"][late] for k, v in hd.backtest(bk, {"x": hold}).items()}
        cell = out["book"]["grid"][f"{name}_4h"]
        assert cell["mean"] == pytest.approx(pnl["gross"].mean())
        assert cell["std"] == pytest.approx(pnl["gross"].std(ddof=0))
        assert cell["cost_at_5bps"] == pytest.approx(pnl["turnover"].mean() * 0.0005)
        assert cell["std_after_5bps"] == pytest.approx((pnl["gross"] - pnl["turnover"] * 0.0005).std(ddof=0))
        boot = hd.block_bootstrap(pnl["gross"].to_numpy()[:, None], bk.positions.loc[late, "expiry"])[1]
        assert cell["std_ci"] == pytest.approx(np.percentile(boot, [2.5, 97.5]))


@pytest.mark.data
@pytest.mark.skipif(not data.have_data(), reason="dataset absent")
def test_real_run_is_consistent(tmp_path):
    out = hd.run(tmp_path)
    backtest, result, mv = (out[k] for k in ("backtest", "attribution", "min_variance_delta"))
    for rule in ("1h", "24h"):
        for marks in ("marked_at_current_vol", "marked_at_entry_vol"):  # two views of the same ledger P&L
            for bucket, table in result[marks][rule].items():
                assert table["total_std"] == pytest.approx(backtest[bucket]["grid"][rule]["0bps"]["std"])
                assert sum(t["share"] for t in table["terms"].values()) == pytest.approx(1)
                assert sum(t["mean"] for t in table["terms"].values()) == pytest.approx(
                    backtest[bucket]["grid"][rule]["0bps"]["mean"])
    for bar in result["figure"]["bars"]:
        table = result["marked_at_" + bar["marks"]][bar["hedge"]][bar["bucket"]]["terms"]
        assert bar["shares"] == [table[t]["share"] for t in result["figure"]["terms"]]
    std = backtest["atm"]["grid"]["1h"]["0bps"]["std"]
    theory = backtest["atm_std_if_only_discrete_hedging_mattered"]["1h"]
    assert backtest["atm_variance_share_of_discrete_hedging"]["1h"] == pytest.approx((theory / std) ** 2)
    grid = mv["book"]["grid"]
    for pair, gap in mv["book"]["std_differences_at_zero_cost"].items():
        a, b = pair.split(" minus ")
        assert gap["difference"] == pytest.approx(grid[a]["std"] - grid[b]["std"])
        assert a.split("_")[-1] == b.split("_")[-1] and b.startswith("black")
    assert grid["black_1h"]["cost_at_5bps"] == pytest.approx(grid["black_1h"]["turnover"] * 0.0005)
    assert pd.Timestamp(mv["book"]["first_entry"]) > pd.Timestamp(mv["coefficients"]["end"][0])


def test_panel_keeps_low_strikes_and_drops_wide_quotes(market):
    options, close = market
    low = panel_of(options, close)[0].query("strike < forward")
    assert len(low) and (low["call_delta"] > 0.4).all()  # a CALL delta, although the quote is a put

    strike = low["strike"].iloc[0]
    wide = options.copy()
    rows = wide["strike"] == strike
    wide.loc[rows, "bid"], wide.loc[rows, "ask"] = 0.92 * wide["mid"], 1.08 * wide["mid"]  # 16% of mid
    assert strike not in set(panel_of(wide, close)[0]["strike"])


def test_far_strikes_do_not_bend_the_fitted_smile(market):
    options, _ = market
    vols = hd.quoted_vols(options, hd.implied_forwards(options))
    vols = vols[vols["ts"] == vols["ts"].iloc[0]]
    atm = hd.atm_vols(vols).set_index("expiry")["iv"]
    z = np.log(vols["strike"] / vols["forward"]) / (vols["expiry"].map(atm) * np.sqrt(vols["tau"]))
    far = z.abs() > at.MAX_Z
    assert far.any()
    pd.testing.assert_frame_equal(at.fit_smiles(vols), at.fit_smiles(vols.assign(iv=vols["iv"] + 0.3 * far)))
