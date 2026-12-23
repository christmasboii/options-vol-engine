import json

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


# ---------------------------------------------------------------- the improved HAR


def fake_bars(start: str = "2017-06-01", end: str = "2022-02-01", seed: int = 0) -> pd.Series:
    """5-minute closes whose log variance follows a slow daily random process and is lower at weekends."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, end, freq="5min", inclusive="right")
    days = pd.date_range(start, end, inclusive="left")
    log_var = np.zeros(len(days))
    for i in range(1, len(days)):
        log_var[i] = 0.9 * log_var[i - 1] + 0.4 * rng.standard_normal()
    log_var -= 0.7 * (days.day_of_week >= 5)
    r = np.repeat(np.sqrt(1e-3 / 288 * np.exp(log_var)), 288) * rng.standard_normal(len(index))
    return pd.Series(np.exp(np.cumsum(r)), index=index)


def daily_from_bars(bars: pd.Series) -> pd.DataFrame:
    return fc.daily_variance(bars[bars.index.minute == 0]).join(fc.intraday_measures(bars))


@pytest.fixture(scope="module")
def bars() -> pd.Series:
    close = fake_bars()
    return close.drop(pd.Timestamp("2021-05-10 10:00"))  # makes one test day incomplete


@pytest.fixture(scope="module")
def daily(bars) -> pd.DataFrame:
    return daily_from_bars(bars)


def test_intraday_measures_by_hand():
    r = pd.Series(0.0, index=pd.date_range("2024-01-01 00:05", "2024-01-05", freq="5min"))
    r["2024-01-02 00:00"] = 0.05  # last bar of 1 January
    r["2024-01-02 00:05"] = -0.04  # first bar of 2 January, adjacent to it
    r["2024-01-02 12:00"], r["2024-01-02 12:05"], r["2024-01-02 12:15"] = 0.02, -0.01, 0.03
    r["2024-01-03 12:00"] = -0.02
    close = np.exp(r.cumsum())
    m = fc.intraday_measures(close)
    assert m.index[0] == pd.Timestamp("2024-01-01") and len(m) == 4
    np.testing.assert_allclose(m["rv5"], [288 / 287 * 0.0025, 0.0030, 0.0004, 0], atol=1e-15)
    np.testing.assert_allclose(m["down5"], [0, 0.0017, 0.0004, 0], atol=1e-15)
    # neighbours only: 0.04 x 0.05 across midnight and 0.01 x 0.02; the lone jump on 3 January adds nothing
    np.testing.assert_allclose(m["bipower5"], [0, np.pi / 2 * (0.002 + 0.0002), 0, 0], atol=1e-15)

    gap = fc.intraday_measures(close.drop(pd.Timestamp("2024-01-02 06:00")))  # loses 2 returns and 3 products
    np.testing.assert_allclose(gap.loc["2024-01-02"], m.loc["2024-01-02"] * [288 / 286, 288 / 286, 288 / 285])
    sparse = fc.intraday_measures(close.drop(close["2024-01-03 12:00":"2024-01-04 00:00"].index))
    np.testing.assert_allclose(sparse.loc["2024-01-03"], m.loc["2024-01-02"])  # 143 returns: too few


def test_features_by_hand():
    index = pd.date_range(end="2021-01-03", periods=40)  # a Sunday
    daily = pd.DataFrame({"rv": np.arange(1.0, 41), "rv5": np.arange(2.0, 82, 2)}, index=index)
    daily = daily.assign(down5=20.0, bipower5=40.0)
    x = fc.features(daily, fc.FEATURE_SETS["har5+all"], decay=0.75)
    last = x.iloc[-1]
    np.testing.assert_allclose(last.iloc[:4], [1, np.log(80), np.log(74), np.log(51)])
    assert last.index[:5].tolist() == ["const", "day", "week", "month", "weekday1"]
    assert last["down"] == pytest.approx(np.log(20 / 80)) and last["jump"] == pytest.approx(np.log(2))
    assert x["jump"].iloc[0] == 0  # variance below its jump-free estimate counts as no jump
    level = 1.0
    for v in range(2, 41):
        level = 0.75 * level + 0.25 * v
    assert last["ewma"] == pytest.approx(np.log(level))
    np.testing.assert_allclose(fc.features(daily, ("rv",), 0.75), fc.har_features(daily["rv"]))
    with pytest.raises(ValueError, match="unknown"):
        fc.features(daily, ("rv", "moon"), 0.75)


def test_weekday_feature_is_the_day_being_forecast():
    index = pd.date_range("2021-01-01", periods=7)  # Friday to Thursday
    x = fc.features(pd.DataFrame({"rv5": 1.0}, index=index), ("rv5", "weekday"), 0.9).filter(like="weekday")
    on = [", ".join(x.columns[row == 1]) for row in x.to_numpy()]
    assert on == ["weekday5", "weekday6", "", "weekday1", "weekday2", "weekday3", "weekday4"]


def test_bias_corrections_on_skewed_data():
    """Exponential noise: the log's residuals are far from normal, so only two of the three fits are right."""
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(40_000), rng.standard_normal(40_000)])
    actual = np.exp(x @ [-7.0, 0.5]) * rng.exponential(size=40_000)  # mean exp(x b)
    b = {fit: fc.fit_log_linear(x, np.log(actual), fit) for fit in fc.FITS}
    for fit in ("ratio", "qlike"):
        np.testing.assert_allclose(b[fit], [-7.0, 0.5], atol=0.03)
        assert np.mean(actual / np.exp(x @ b[fit])) == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(b["lognormal"], [-7 - np.euler_gamma + np.pi**2 / 12, 0.5], atol=0.03)
    assert b["lognormal"][1] == b["ratio"][1] != b["qlike"][1]
    best = fc.qlike(actual, np.exp(x @ b["qlike"])).mean()
    for nudge in ([0.01, 0], [-0.01, 0], [0, 0.01], [0, -0.01]):
        assert fc.qlike(actual, np.exp(x @ (b["qlike"] + nudge))).mean() > best


def test_lognormal_correction_by_hand():
    """Mean of log y is 2, residuals are -1, 1, 0 and 2 degrees of freedom are left: variance 1."""
    assert fc.fit_log_linear(np.ones((3, 1)), np.array([1.0, 3.0, 2.0]), "lognormal")[0] == pytest.approx(2.5)


@pytest.mark.parametrize("horizon", [1, 7])
@pytest.mark.parametrize("cut", ["2021-03-17", "2021-03-31"])  # mid-month, and the day before a refit
def test_new_models_use_no_future_5_minute_data(bars, daily, horizon, cut):
    after = bars.index > pd.Timestamp(cut) + fc.DAY  # the bar stamped 00:00 still belongs to the cut day
    wild = np.where(after, np.random.default_rng(1).normal(0, 0.02, len(bars)), 0.0)
    changed = daily_from_bars(bars * np.exp(wild))
    for name in ("har5+all/qlike", "average"):
        a, b = (fc.candidate_forecast(d, horizon, name, 0.9) for d in (daily, changed))
        pd.testing.assert_series_equal(a.loc[:cut], b.loc[:cut])
        assert (a.loc[pd.Timestamp(cut) + fc.DAY:] != b.loc[pd.Timestamp(cut) + fc.DAY:]).all()


def test_walk_forward_refits_monthly_on_finished_targets(daily):
    """The March 2021 forecasts come from one fit on rows whose 7-day targets had ended by 28 February."""
    x, y = fc.features(daily, ("rv5", "weekday"), 0.9), fc.make_target(daily, 7)
    f = fc.log_linear_walk_forward(x, y, 7, "ratio")
    train = x.loc[:"2021-02-21"].dropna()
    b = fc.fit_log_linear(train.to_numpy(), np.log(y[train.index].to_numpy()), "ratio")
    np.testing.assert_allclose(f.loc["2021-02-28":"2021-03-30"], np.exp(x.loc["2021-02-28":"2021-03-30"] @ b))
    assert f.index[0] == pd.Timestamp("2020-12-31")


def test_average_candidate(daily):
    members = [fc.candidate_forecast(daily, 1, m, 0.9) for m in fc.AVERAGE_OF]
    np.testing.assert_allclose(fc.candidate_forecast(daily, 1, "average", 0.9), np.mean(members, axis=0))
    np.testing.assert_allclose(members[2], fc.walk_forward(daily, 1, 0.9)["ewma"])


FEW = {"har": ("rv",), "har5+weekday": ("rv5", "weekday")}  # keeps the tests fast


@pytest.mark.parametrize("horizon", [1, 7])
def test_choice_and_its_report_use_development_data_only(daily, horizon, monkeypatch):
    monkeypatch.setattr(fc, "FEATURE_SETS", FEW)
    d = fc.compare_on_development(daily, horizon)
    changed = daily.copy()
    later = changed.index >= fc.TEST_START
    noise = np.random.default_rng(2).lognormal(2, 2, (later.sum(), 4))
    changed.loc[later, ["rv", "rv5", "down5", "bipower5"]] *= noise
    assert fc.compare_on_development(changed, horizon) == d

    assert d["ewma_decay"] == fc.choose_decay(daily, horizon, fc.VALID_START)
    grid = {f"{s}/{f}" for s in fc.FEATURE_SETS for f in fc.FITS}
    assert set(d["candidates"]) == {"ewma", "average"} | grid
    assert d["chosen"] == min(set(d["candidates"]) - {"ewma"}, key=lambda n: d["candidates"][n]["qlike"])
    assert (d["first_target_day"], d["last_target_day"]) == ("2019-01-01", "2020-12-31")
    assert d["n_forecasts"] == 731 - horizon + 1

    dev = daily.loc[:"2020-12-31"]
    actual = fc.make_target(dev, horizon).loc["2018-12-31":].dropna()
    loss = {}
    for n in (d["chosen"], "har/lognormal"):
        f = fc.candidate_forecast(dev, horizon, n, d["ewma_decay"], fc.VALID_START)
        loss[n] = fc.qlike(actual, f[actual.index])
    row = d["candidates"]["har/lognormal"]
    assert row["qlike"] == pytest.approx(loss["har/lognormal"].mean())
    assert row["dm_qlike_chosen_vs_this"] == pytest.approx(
        fc.diebold_mariano(loss["har/lognormal"], loss[d["chosen"]], horizon))
    assert "dm_qlike_chosen_vs_this" not in d["candidates"][d["chosen"]]
    assert "without week" in d["ablation"]


def test_every_candidate_is_compared():
    """The written-down list: 8 feature sets x 3 fits, and an average whose members are defined."""
    assert len(fc.FEATURE_SETS) == 8 and fc.FITS == ("lognormal", "ratio", "qlike")
    assert all(m == "ewma" or (m.split("/")[0] in fc.FEATURE_SETS and m.split("/")[1] in fc.FITS)
               for m in fc.AVERAGE_OF)


def test_ablation_changes_one_thing_at_a_time(daily):
    dev = daily.loc[:"2020-12-31"]
    table = fc._ablation(dev, 1, "har5+weekday+ewma/qlike", 0.9)
    assert list(table) == ["without day", "without week", "without month", "without weekday", "without ewma",
                           "hourly inputs", "lognormal fit", "ratio fit"]
    x, y = fc.features(dev, ("rv5", "weekday", "ewma"), 0.9), fc.make_target(dev, 1)
    no_week = fc.log_linear_walk_forward(x.drop(columns="week"), y, 1, "qlike", fc.VALID_START)
    np.testing.assert_allclose(table["without week"], no_week)  # and the weekday columns stay
    for label, name in {"without weekday": "har5+ewma/qlike", "without ewma": "har5+weekday/qlike",
                        "ratio fit": "har5+weekday+ewma/ratio"}.items():
        np.testing.assert_allclose(table[label], fc.candidate_forecast(dev, 1, name, 0.9, fc.VALID_START))
    x = fc.features(dev, ("rv", "weekday", "ewma"), 0.9)
    hourly = fc.log_linear_walk_forward(x, y, 1, "qlike", fc.VALID_START)
    np.testing.assert_allclose(table["hourly inputs"], hourly)
    assert fc._ablation(dev, 1, "average", 0.9).empty


def test_score_by_hand():
    actual = pd.Series([1.0, 4.0]) / 365.25 / 1e4  # 1 and 2 vol points
    row = fc.score(actual, pd.DataFrame({"m": [4 * actual[0], actual[1]]}))["m"]  # forecasts of 2 and 2
    assert row["qlike"] == pytest.approx((0.25 + np.log(4) - 1) / 2)
    assert row["rmse_vol_points"] == pytest.approx(np.sqrt(0.5))
    assert row["bias_vol_points"] == pytest.approx(0.5)
    assert row["mse_variance_x1e6"] == pytest.approx(1e6 * (3 * actual[0]) ** 2 / 2)
    assert row["mean_actual_over_forecast"] == pytest.approx(0.625)


@pytest.fixture(scope="module")
def report(bars, tmp_path_factory) -> dict:
    """``run`` on synthetic prices, read back from the file it writes."""
    folder = tmp_path_factory.mktemp("results")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fc, "load_spot", lambda: bars[bars.index.minute == 0].to_frame("close"))
        mp.setattr(fc, "load_spot_5m", lambda: bars.to_frame("close"))
        mp.setattr(fc, "load_options", lambda: None)
        mp.setattr(fc, "FEATURE_SETS", FEW)
        mp.setattr(fc, "FITS", ("ratio",))
        mp.setattr(fc, "implied_variance", lambda options, horizon: pd.Series(
            1e-3, index=pd.date_range("2021-06-01", periods=30)))
        fc.run(folder)
    return json.loads((folder / "forecast.json").read_text())


def test_reported_statistics(daily, report):
    """One test for everything in the file, so that parallel workers build the slow fixture once."""
    for horizon in (1, 7):
        check_test_period(daily, report[f"horizon_{horizon}d"], horizon)
    check_months_and_implied(daily, report)


def check_test_period(daily: pd.DataFrame, r: dict, horizon: int) -> None:
    assert r["chosen_model"] == r["development"]["chosen"]
    decay = r["ewma_decay_chosen_on_development"]
    assert decay == fc.choose_decay(daily, horizon)
    f = fc.walk_forward(daily, horizon, decay)
    f["chosen"] = fc.candidate_forecast(daily, horizon, r["chosen_model"], decay)
    f = f.assign(actual=fc.make_target(daily, horizon)).dropna()
    assert r["n_forecasts"] == len(f) == 396 - 2 * horizon + 1  # 396 target days, one of them incomplete
    assert (r["n_dropped_incomplete"], r["n_non_overlapping"]) == (horizon, len(f) // horizon)
    assert (r["first_target_day"], r["last_target_day"]) == ("2021-01-01", "2022-01-31")

    loss = f.apply(lambda col: fc.qlike(f["actual"], col))
    sq_err = f.apply(lambda col: (fc.vol_points(col) - fc.vol_points(f["actual"])) ** 2)
    expected = fc.score(f["actual"], f.drop(columns="actual"))
    assert set(r["models"]) == {*fc.MODELS, "chosen"}
    for m, row in r["models"].items():
        assert {k: row[k] for k in expected[m]} == pytest.approx(expected[m])
        assert row["qlike_reduction_vs_yesterday_pct"] == pytest.approx(
            100 * (1 - loss[m].mean() / loss["yesterday"].mean()))
        tests = {k: v for k, v in row.items() if k.startswith("dm_")}
        wanted = {}
        if m != "yesterday":
            wanted["dm_qlike_vs_yesterday"] = (loss["yesterday"], loss[m])
            wanted["dm_vol_sq_error_vs_yesterday"] = (sq_err["yesterday"], sq_err[m])
        if m not in ("har", "chosen"):
            wanted["dm_qlike_har_vs_this"] = (loss[m], loss["har"])
        if m != "chosen":
            wanted["dm_qlike_chosen_vs_this"] = (loss[m], loss["chosen"])
            wanted["dm_vol_sq_error_chosen_vs_this"] = (sq_err[m], sq_err["chosen"])
        assert set(tests) == set(wanted)
        for key, (base, model) in wanted.items():
            assert tests[key] == pytest.approx(fc.diebold_mariano(base, model, horizon))

    years = (f.index + fc.DAY).year
    assert [y["n"] for y in r["by_year"].values()] == [sum(years == 2021), sum(years == 2022)]
    for year, y in r["by_year"].items():
        g = f[years == int(year)]
        assert y["models"]["chosen"] == pytest.approx(fc.score(g["actual"], g[["chosen"]])["chosen"])


def check_months_and_implied(daily: pd.DataFrame, report: dict) -> None:
    r, monthly = report["horizon_1d"], report["monthly_vol_points_1d"]
    chosen = fc.candidate_forecast(daily, 1, r["chosen_model"], r["ewma_decay_chosen_on_development"])
    assert (monthly["month"][0], monthly["month"][-1], len(monthly["month"])) == ("2021-01", "2022-01", 13)
    january = slice("2020-12-31", "2021-01-30")  # days on which January is forecast
    assert monthly["chosen"][0] == pytest.approx(fc.vol_points(chosen.loc[january].mean()), abs=1e-3)
    assert monthly["realised"][0] == pytest.approx(fc.vol_points(daily["rv"].loc["2021-01"].mean()), abs=1e-3)
    implied = report["implied_vol_comparison_7d"]
    assert (implied["first_day"], implied["last_day"]) == ("2021-06-01", "2021-06-30")
    assert implied["n_forecasts"] == 30
    assert implied["n_non_overlapping"] == 4 and set(implied["models"]) == {*fc.MODELS, "chosen", "implied"}
    assert (report["n_days"], report["n_incomplete_days"]) == (len(daily), 1)


def test_test_period_uses_the_decay_from_all_development_data(daily, monkeypatch):
    chosen = "har5+weekday+ewma/qlike"
    monkeypatch.setattr(fc, "compare_on_development", lambda *a: {"chosen": chosen, "ewma_decay": 0.5})
    monkeypatch.setattr(fc, "choose_decay", lambda *a: 0.96)
    got = fc.evaluate(daily, 7)[1]["chosen"]
    np.testing.assert_allclose(got, fc.candidate_forecast(daily, 7, chosen, 0.96))
    assert not np.allclose(got, fc.candidate_forecast(daily, 7, chosen, 0.5))
