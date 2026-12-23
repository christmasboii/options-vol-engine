import numpy as np
import pandas as pd
import pytest

from optvol import data, hedging as hd
from optvol.black import greeks, price


def fake_market(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Twenty days of hourly quotes, priced by Black-76 with a smile and a moving vol level."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=20 * 24 + 1, freq="h")
    close = pd.Series(30_000 * np.exp(np.cumsum(0.005 * rng.standard_normal(len(ts)))), index=ts)
    level = pd.Series(0.5 + 0.05 * np.sin(np.arange(len(ts)) / 30), index=ts)
    strikes = np.arange(20_000, 42_000, 1_000.0)
    expiries = pd.to_datetime(["2024-01-12 08:00", "2024-01-19 08:00", "2024-02-09 08:00"])
    grid = pd.MultiIndex.from_product([ts, expiries, strikes, [False, True]],
                                      names=["ts", "expiry", "strike", "is_call"]).to_frame(index=False)
    grid["tau"] = (grid["expiry"] - grid["ts"]).dt.total_seconds() / data.YEAR_SECONDS
    grid = grid[grid["tau"] > 0].reset_index(drop=True)
    F = close.reindex(grid["ts"]).to_numpy() * np.exp(0.05 * grid["tau"])
    vol = level.reindex(grid["ts"]).to_numpy() + 0.5 * np.log(grid["strike"] / F) ** 2
    grid["mid"] = price(F, grid["strike"], grid["tau"], vol, grid["is_call"])
    grid["bid"], grid["ask"] = 0.99 * grid["mid"], 1.01 * grid["mid"]
    return grid, close


@pytest.fixture(scope="module")
def market():
    return fake_market()


@pytest.fixture(scope="module")
def book(market):
    return hd.build_book(*market)


def test_cost_accounting_by_hand():
    spot = np.array([[100.0, 110.0, 105.0, 120.0]])
    hold = np.array([[0.5, 0.7, 0.4, 0.0]])
    gain, turnover = hd.hedge_ledger(spot, hold)
    assert gain[0] == pytest.approx(0.5 * 10 + 0.7 * -5 + 0.4 * 15)  # 7.5
    assert turnover[0] == pytest.approx(0.5 * 100 + 0.2 * 110 + 0.3 * 105 + 0.4 * 120)  # 151.5
    with pytest.raises(ValueError):
        hd.hedge_ledger(spot, np.ones((1, 4)))


def test_rebalancing_rules_by_hand():
    target = np.array([[0.50, 0.53, 0.58, 0.60, 0.40]])
    np.testing.assert_array_equal(hd.rebalance_every(target, 2), [[0.50, 0.50, 0.58, 0.58, 0.40]])
    np.testing.assert_array_equal(hd.rebalance_every(target, None), np.full((1, 5), 0.50))
    np.testing.assert_array_equal(hd.rebalance_band(target, 0.05), [[0.50, 0.50, 0.58, 0.58, 0.40]])


@pytest.mark.parametrize("strike", [90.0, 110.0])
def test_zero_vol_hedge_is_exact(strike):
    pnl = hd.simulate_gbm_hedge(10, n_paths=3, strike=strike, sigma=0.0)
    np.testing.assert_allclose(pnl, 0, atol=1e-12)


def test_gbm_error_halves_when_hedges_quadruple_and_matches_theory():
    small, large = hd.simulate_gbm_hedge(50), hd.simulate_gbm_hedge(200)
    assert small.std() / large.std() == pytest.approx(2, rel=0.05)
    vega = greeks(100, 100, 30 / 365.25, 0.5, True)["vega"]
    assert large.std() == pytest.approx(hd.discrete_hedge_std(vega, 0.5, 200), rel=0.05)
    assert abs(large.mean()) < 4 * large.std() / np.sqrt(len(large))


def test_expiries_beyond_the_data_are_excluded(book):
    assert book.positions["expiry"].max() == pd.Timestamp("2024-01-19 08:00")


def test_book_recovers_the_vols_and_forward_it_was_priced_with(book):
    p = book.positions
    assert len(p) > 60 and p["expiry"].nunique() == 2
    np.testing.assert_allclose(book.forward, book.spot * np.exp(0.05 * book.tau), rtol=1e-6)
    assert not book.stale.any() and not book.gap.any()


def test_unhedged_pnl_is_premium_minus_payoff(book, market):
    p = book.positions
    gross = hd.backtest(book, hd.rules(book))["gross"]["unhedged"]
    settle = market[1].reindex(p["expiry"]).to_numpy()
    payoff = np.where(p["is_call"], np.maximum(settle - p["strike"], 0), np.maximum(p["strike"] - settle, 0))
    np.testing.assert_allclose(gross, 100 * (p["mid"] - payoff) / market[1].reindex(p["ts"]).to_numpy())


def test_summary_by_hand():
    """Two positions with P&L 3 and -1 before costs and turnover 100% and 300% of spot."""
    positions = pd.DataFrame({"mid": [2.0, 4.0], "bid": [1.0, 3.0], "spot": [100.0, 100.0],
                              "expiry": pd.to_datetime(["2024-01-05", "2024-01-12"])})
    result = {"gross": pd.DataFrame({"unhedged": [8.0, -8.0], "rule": [3.0, -1.0]}),
              "turnover": pd.DataFrame({"unhedged": [0.0, 0.0], "rule": [100.0, 300.0]})}
    grid = hd.summarise(positions, result, [0, 100])["rule"]
    free, paid = grid["0bps"], grid["100bps"]  # 100 bps turns the P&L into 2 and -4
    assert (free["mean"], free["std"], free["mean_cost"]) == pytest.approx((1.0, 2.0, 0.0))
    assert (paid["mean"], paid["std"], paid["mean_cost"]) == pytest.approx((-1.0, 3.0, 2.0))
    assert free["variance_reduction_pct"] == pytest.approx(100 * (1 - 4 / 64))
    assert free["mean_if_sold_at_bid"] == pytest.approx(0.0)


def test_hedge_ratio_offsets_a_move_in_spot(book):
    """The option is priced on the forward, but the hedge is spot: check against repricing after a move."""
    ratio, p, up = hd.hedge_ratio(book)[:, 0], book.positions, 1.0001
    args = (p["strike"], book.tau[:, 0], book.smile_vol[:, 0], p["is_call"])
    change = price(book.forward[:, 0] * up, *args) - price(book.forward[:, 0] / up, *args)
    np.testing.assert_allclose(ratio, change / (book.spot[:, 0] * (up - 1 / up)), rtol=1e-6)


def test_backtest_does_not_look_ahead(book, market):
    options, close = market
    cut = pd.Timestamp("2024-01-09 15:00")
    options, close = options.copy(), close.copy()
    later = options["ts"] > cut
    options.loc[later, ["bid", "mid", "ask"]] *= 1.3
    close[close.index > cut] *= 1.2
    other = hd.build_book(options, close)
    a, b = (bk.positions[bk.positions["ts"] <= cut] for bk in (book, other))
    pd.testing.assert_frame_equal(a, b)
    hours_seen = ((cut - a["ts"]) / hd.HOUR).to_numpy().astype(int)
    changed = 0
    for name, hold in hd.rules(book).items():
        hold_b = hd.rules(other)[name]
        for i, j in enumerate(hours_seen):
            np.testing.assert_array_equal(hold[i, : j + 1], hold_b[i, : j + 1])
            changed += not np.array_equal(hold[i], hold_b[i])
    assert changed > 0  # later trades do react


def test_missing_snapshots_keep_the_last_vol(book, market):
    options, close = market
    gone = (options["ts"] >= "2024-01-09 00:00") & (options["ts"] <= "2024-01-09 05:00")
    other = hd.build_book(options[~gone], close)
    first = other.positions["ts"].tolist().index(pd.Timestamp("2024-01-08 08:00"))  # hour 16 is midnight
    assert other.gap[first].sum() == other.stale[first].sum() == 6
    np.testing.assert_array_equal(other.smile_vol[first, 16:22], other.smile_vol[first, 15])
    np.testing.assert_array_equal(other.spot, book.spot)  # spot is still observed


def test_bootstrap_draws_whole_expiries():
    expiry = pd.Series(pd.to_datetime(["2024-01-05"] * 3 + ["2024-01-12"] * 3))
    pnl = np.array([1.0, 1, 1, 5, 5, 5])[:, None]
    mean, std = hd.block_bootstrap(pnl, expiry, block=1, n_boot=500)
    assert set(np.round(mean[:, 0], 9)) == {1.0, 3.0, 5.0}
    assert std[np.isclose(mean, 1.0)].max() == pytest.approx(0)


@pytest.mark.data
@pytest.mark.skipif(not data.have_data(), reason="dataset absent")
def test_real_book_is_complete():
    real = hd.build_book(data.load_options(), data.load_spot()["close"])
    assert real.positions["expiry"].max() <= pd.Timestamp("2023-10-24")
    for x in (real.spot, real.forward, real.smile_vol, real.atm_vol):
        assert np.isfinite(x).all()


def test_std_differences_have_the_stated_sign():
    positions = pd.DataFrame({"expiry": pd.to_datetime(["2024-01-05", "2024-01-12"]).repeat(50)})
    z = np.random.default_rng(0).standard_normal(100)
    d = hd.std_differences(positions, pd.DataFrame({"a": 3 * z, "b": z}), [("a", "b")])["a minus b"]
    assert d["difference"] == pytest.approx(2 * z.std())
    assert 0 < d["ci"][0] <= d["ci"][1]
