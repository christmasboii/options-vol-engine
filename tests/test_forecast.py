import numpy as np
import pandas as pd
import pytest

from optvol import data, forecast as fc


def fake_daily(n: int = 900, seed: int = 0) -> pd.DataFrame:
    """Persistent log variance with returns drawn from it, ending in mid-2021."""
    rng = np.random.default_rng(seed)
    log_var = np.zeros(n)
    for i in range(1, n):
        log_var[i] = 0.9 * log_var[i - 1] + 0.4 * rng.standard_normal()
    var = 1e-3 * np.exp(log_var)
    index = pd.date_range(end="2021-06-30", periods=n)
    ret = np.sqrt(var) * rng.standard_normal(n)
    return pd.DataFrame({"rv": var, "ret": ret, "complete": True}, index=index)


@pytest.mark.parametrize("horizon", [1, 7])
@pytest.mark.parametrize("cut", ["2021-03-17", "2021-03-31"])  # the second is a refit day, where leaks show
def test_no_model_uses_future_data(horizon, cut):
    daily = fake_daily()
    cut = pd.Timestamp(cut)
    changed = daily.copy()
    changed.loc[changed.index > cut, ["rv", "ret"]] *= 5
    a, b = (fc.walk_forward(d, horizon, decay=0.9) for d in (daily, changed))
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])
    assert (a.loc[cut + fc.DAY:] != b.loc[cut + fc.DAY:]).all().all()  # the change does reach later forecasts


def test_decay_choice_ignores_the_test_period():
    daily = fake_daily()
    changed = daily.copy()
    changed.loc[fc.TEST_START:, "rv"] *= np.tile([1, 20], 200)[: len(changed.loc[fc.TEST_START:])]
    assert fc.choose_decay(daily, 7) == fc.choose_decay(changed, 7)


def test_daily_variance_and_target_by_hand():
    ts = pd.date_range("2024-01-01 01:00", periods=24 * 5, freq="h")
    r = np.repeat([0.01, 0.02, 0.03, 0.04, 0.05], 24)
    close = pd.Series(np.exp(np.cumsum(r)), index=ts)
    d = fc.daily_variance(close)
    np.testing.assert_allclose(d["rv"], 24 * np.array([0.02, 0.03, 0.04, 0.05]) ** 2)
    assert d.index[0] == pd.Timestamp("2024-01-02")
    np.testing.assert_allclose(fc.make_target(d, 2).iloc[0], 24 * (0.03**2 + 0.04**2) / 2)
    assert fc.make_target(d, 2).iloc[-2:].isna().all()

    gap = fc.daily_variance(close.drop(pd.Timestamp("2024-01-03 10:00")))
    assert gap["complete"].tolist() == [True, False, True, True]
    np.testing.assert_allclose(gap["rv"], d["rv"])  # 22 hourly returns scaled up to 24
    assert np.isnan(fc.make_target(gap, 1).iloc[0])


def test_garch_recovers_parameters():
    omega, alpha, beta = 2e-5, 0.10, 0.85
    rng = np.random.default_rng(1)
    z = rng.standard_normal(20_000)
    ret, h = np.empty_like(z), omega / (1 - alpha - beta)
    for t in range(len(z)):
        ret[t] = np.sqrt(h) * z[t]
        h = omega + alpha * ret[t] ** 2 + beta * h
    fitted = fc.fit_garch(ret)
    np.testing.assert_allclose(fitted[1:], [alpha, beta], atol=0.02)
    assert fitted[0] == pytest.approx(omega, rel=0.3)


def test_garch_multi_day_forecast_matches_recursion():
    omega, alpha, beta = 2e-5, 0.10, 0.85
    ret = np.array([0.01, -0.03, 0.02])
    h = fc.garch_filter(ret, omega, alpha, beta, 1e-3)[-1]
    path = [h]
    for _ in range(6):
        path.append(omega + (alpha + beta) * path[-1])
    assert fc.garch_forecast(ret, (omega, alpha, beta), 1e-3, 7)[-1] == pytest.approx(np.mean(path))


def test_har_forecasts_the_mean_not_the_median():
    rng = np.random.default_rng(3)
    index = pd.date_range(end="2021-06-30", periods=4000)
    rv = np.exp(rng.standard_normal(4000))  # mean exp(1/2), median 1
    daily = pd.DataFrame({"rv": rv, "ret": 0.01 * rng.standard_normal(4000), "complete": True}, index=index)
    assert fc.walk_forward(daily, 1, 0.9)["har"].mean() == pytest.approx(np.exp(0.5), rel=0.08)


def test_qlike_is_minimised_at_the_true_variance():
    actual = 2.0 * np.random.default_rng(0).chisquare(5, 200_000) / 5
    grid = np.linspace(1.0, 3.0, 41)
    losses = [fc.qlike(actual, f).mean() for f in grid]
    assert grid[int(np.argmin(losses))] == pytest.approx(2.0, abs=0.051)
    assert fc.qlike(np.array([0.3]), np.array([0.3]))[0] == 0


def test_diebold_mariano_sign():
    rng = np.random.default_rng(0)
    good, bad = rng.random(500), rng.random(500) + 0.5
    better = fc.diebold_mariano(bad, good, 1)
    worse = fc.diebold_mariano(good, bad, 1)
    assert better["t"] > 5 and better["p"] < 0.001
    assert worse["t"] == pytest.approx(-better["t"])


@pytest.mark.data
@pytest.mark.skipif(not data.have_data(), reason="dataset absent")
def test_real_data_has_few_incomplete_days():
    daily = fc.daily_variance(data.load_spot()["close"])
    assert np.isfinite(daily["rv"]).all() and (daily["rv"] > 0).all()
    assert (~daily["complete"]).sum() < 40


def test_diebold_mariano_counts_overlap_by_hand():
    """d = 1, 1, 0, 0 repeated: autocovariances are 1/4, 0, -1/4, 0 (up to end effects)."""
    d = np.tile([1.0, 1.0, 0.0, 0.0], 25)
    e = d - 0.5
    result = fc.diebold_mariano(d, np.zeros(100), 7)
    assert result["lags"] == 14
    long_run = 0.25 + 2 * sum((1 - k / 15) * (e[k:] * e[:-k]).sum() / 100 for k in range(1, 15))
    assert result["t"] == pytest.approx(0.5 / np.sqrt(long_run / 100))
    assert fc.diebold_mariano(d, np.zeros(100) + 0.5, 1)["p"] == pytest.approx(1.0)  # two-sided


def test_overlapping_losses_make_the_test_less_sure():
    noise = np.random.default_rng(0).standard_normal(3000)
    overlapping = 0.05 + pd.Series(noise).rolling(7).mean().dropna().to_numpy()
    assert fc.diebold_mariano(overlapping, 0 * overlapping, 7)["t"] < 0.6 * overlapping.mean() / (
        overlapping.std() / np.sqrt(len(overlapping)))


def test_har_features_are_day_week_month():
    rv = pd.Series(np.arange(1.0, 41.0))
    np.testing.assert_allclose(fc.har_features(rv)[-1], [1, np.log(40), np.log(37), np.log(25.5)])


def test_vol_points_annualises_over_365_days():
    assert fc.vol_points(0.5**2 / 365.25) == pytest.approx(50)


def test_implied_variance_is_daily_and_dated_to_the_day_just_ended():
    from test_surface import make_quotes

    quotes = make_quotes(lambda k, tau: 0.4 + 0.0 * k, {5: 30_000.0, 12: 30_000.0})
    midnight = pd.Timestamp("2023-06-01")
    shift = quotes["ts"] - midnight
    quotes["ts"], quotes["expiry"] = midnight, quotes["expiry"] - shift
    implied = fc.implied_variance(quotes, 7)
    assert implied.index.tolist() == [pd.Timestamp("2023-05-31")]
    assert implied.iloc[0] == pytest.approx(0.4**2 / 365.25, rel=1e-6)
