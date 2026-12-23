from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from optvol import black, surface
from optvol.data import have_data, load_options
from optvol.surface import SSVISurface, SVISlice

TS = pd.Timestamp("2023-06-01 12:00")
STRIKES = np.arange(20000, 42001, 2000.0)


def make_quotes(smile, forwards, strikes=STRIKES, half_spread=0.01):
    """Synthetic calls and puts for one snapshot. smile(k, tau) -> vol; forwards maps days to forward."""
    rows = []
    for days, F in forwards.items():
        tau = days / 365.25
        for is_call in (True, False):
            mid = black.price(F, strikes, tau, smile(np.log(strikes / F), tau), is_call)
            rows.append(pd.DataFrame({
                "ts": TS, "expiry": TS + pd.Timedelta(days=days), "strike": strikes, "is_call": is_call,
                "bid": mid * (1 - half_spread), "ask": mid * (1 + half_spread), "mid": mid, "tau": tau}))
    return pd.concat(rows, ignore_index=True)


def skewed(k, tau):
    return SVISlice(0.01, 0.12, -0.3, 0.02, 0.15).vol(k) * 5


def test_forwards_recovered_despite_an_outlier():
    q = make_quotes(skewed, {30: 30123.0, 90: 30456.0})
    bad = (q["strike"] == 30000) & q["is_call"]  # the strike nearest the money, so it is certainly used
    q.loc[bad, ["bid", "ask", "mid"]] += 900.0
    f = surface.implied_forwards(q)
    assert (f["n_pairs"] == surface.N_PAIRS).all()
    np.testing.assert_allclose(f["forward"], [30123.0, 30456.0], rtol=1e-9)


def test_forward_needs_a_two_sided_pair():
    q = make_quotes(skewed, {30: 30000.0})
    q.loc[q["is_call"], ["ask", "mid"]] = np.nan
    assert surface.implied_forwards(q).empty


def test_otm_vols_recover_the_smile_and_apply_filters():
    q = make_quotes(skewed, {30: 30100.0})
    wide = q["strike"] == 28000
    q.loc[wide, "bid"], q.loc[wide, "ask"] = 0.5 * q["mid"], 1.5 * q["mid"]
    v = surface.otm_vols(q, surface.implied_forwards(q))
    np.testing.assert_allclose(v["iv"], skewed(v["k"], v["tau"]), rtol=1e-6)
    assert (v["is_call"] == (v["k"] >= 0)).all()
    assert 28000 not in set(v["strike"])
    assert (v["vega"] >= surface.MIN_VEGA).all()


def test_svi_recovers_known_parameters():
    true = SVISlice(0.02, 0.15, -0.35, 0.05, 0.2, tau=0.25)
    k = np.linspace(-0.8, 0.8, 21)
    fit = SVISlice.fit(k, true.vol(k), 0.25)
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(fit, name) == pytest.approx(getattr(true, name), abs=1e-3)


def test_butterfly_g_matches_the_density():
    """g is proportional to the second strike derivative of the call price."""
    s, F, tau = SVISlice(0.02, 0.15, -0.35, 0.05, 0.2, tau=0.25), 100.0, 0.25
    K, h = np.array([70.0, 95.0, 110.0, 140.0]), 0.02
    call = lambda K: black.price(F, K, tau, s.vol(np.log(K / F)), True)  # noqa: E731
    density = (call(K + h) - 2 * call(K) + call(K - h)) / h**2
    k = np.log(K / F)
    w = s.total_variance(k)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    expected = s.butterfly_g(k) * np.exp(-(d2**2) / 2) / np.sqrt(2 * np.pi * w) / K
    np.testing.assert_allclose(density, expected, rtol=1e-4)


def test_vogt_example_is_flagged_and_repaired():
    vogt = SVISlice(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    k = np.linspace(-1.5, 1.5, 31)
    assert vogt.min_g(k) < 0
    assert SVISlice.fit(k, vogt.vol(k), 1.0, no_butterfly=False).min_g(k) < 0
    fixed = SVISlice.fit(k, vogt.vol(k), 1.0)
    assert fixed.min_g(k) >= 0
    assert np.abs(fixed.vol(k) - vogt.vol(k)).max() < 0.02


def test_flat_smile_gives_flat_fits():
    k = np.linspace(-0.5, 0.5, 11)
    np.testing.assert_allclose(SVISlice.fit(k, np.full(11, 0.6), 0.1).vol(k), 0.6, atol=1e-3)
    tau = np.repeat([0.1, 0.5], 11)
    s = SSVISurface.fit(np.tile(k, 2), np.full(22, 0.6), tau)
    np.testing.assert_allclose(s.vol(np.tile(k, 2), tau), 0.6, atol=5e-3)


def test_ssvi_has_no_static_arbitrage_even_on_crossing_input():
    k = np.tile(np.linspace(-0.6, 0.6, 13), 3)
    tau = np.repeat([0.05, 0.10, 0.50], 13)
    level = np.repeat([0.9, 0.5, 0.45], 13)  # the second expiry has less total variance than the first
    s = SSVISurface.fit(k, level + 0.5 * k**2 - 0.1 * k, tau)
    assert s.eta * (1 + abs(s.rho)) <= 2 + 1e-9
    grid = np.linspace(-3, 3, 601)
    w = np.array([s.total_variance(grid, t) for t in np.linspace(0.01, 0.8, 60)])
    assert np.diff(w, axis=0).min() >= -1e-12
    for theta in s.thetas:  # an SSVI slice is an SVI slice, so the same butterfly check applies
        phi = s.eta / (theta**s.gamma * (1 + theta) ** (1 - s.gamma))
        root = np.sqrt(1 - s.rho**2)
        svi = SVISlice(theta / 2 * (1 - s.rho**2), theta * phi / 2, s.rho, -s.rho / phi, root / phi)
        ssvi_w = surface._ssvi_w(grid, theta, s.rho, s.eta, s.gamma)
        np.testing.assert_allclose(svi.total_variance(grid), ssvi_w)
        assert svi.butterfly_g(grid).min() >= -1e-9


def crossing(k, tau):
    return (1.0 if tau < 0.1 else 0.5) + 0.3 * k**2 - 0.1 * k  # total variance falls with expiry


@pytest.mark.parametrize("smile", [skewed, crossing])
@pytest.mark.parametrize("mode", ["interpolation", "extrapolation"])
def test_heldout_quotes_do_not_influence_predictions(mode, smile):
    q = make_quotes(smile, {30: 30100.0, 90: 30400.0})
    held = surface.choose_heldout(surface.otm_vols(q, surface.implied_forwards(q)), mode)
    assert len(held)
    if mode == "interpolation":  # make sure an at-the-money strike, which drives the forward, is hidden too
        held = pd.concat([held, held.iloc[:2].assign(strike=30000.0)]).drop_duplicates()
    before = surface.predict_heldout(q, held)
    mutated = q.copy()
    hidden = q.set_index(["expiry", "strike"]).index.isin(held.set_index(["expiry", "strike"]).index)
    mutated.loc[hidden, ["bid", "ask", "mid"]] *= 1.10
    after = surface.predict_heldout(mutated, held)
    both = before.merge(after, on=["expiry", "strike"])
    assert len(both) >= 4
    for name in surface.METHODS:
        np.testing.assert_array_equal(both[f"{name}_x"], both[f"{name}_y"])
    assert (both["iv_x"] != both["iv_y"]).all()  # the targets did move
    if smile is crossing:
        assert (both["svi_joint_x"] != both["svi_x"]).all()  # the repair was really exercised


def test_interpolation_never_hides_the_outermost_strikes():
    q = make_quotes(skewed, {30: 30100.0})
    v = surface.otm_vols(q, surface.implied_forwards(q))
    held = surface.choose_heldout(v, "interpolation")["strike"]
    assert v["strike"].min() < held.min() and held.max() < v["strike"].max()
    assert list(held) == list(surface.choose_heldout(v, "interpolation")["strike"])  # fixed seed


@pytest.mark.data
@pytest.mark.skipif(not have_data(), reason="dataset not downloaded")
def test_svi_beats_flat_vol_on_real_heldout_strikes():
    q = load_options()
    q = q[(q["ts"].dt.hour == 12) & q["ts"].between("2023-07-01", "2023-07-21")]
    result, _ = surface.heldout_test(q)
    m = result["methods"]
    assert m["flat_expiry"]["svi_rmse_minus_this_ci95"][1] < 0
    assert m["flat_snapshot"]["svi_rmse_minus_this_ci95"][1] < 0


def test_flat_vol_baseline_is_the_best_constant():
    rng = np.random.default_rng(0)
    iv, weight = rng.uniform(0.3, 0.9, 12), rng.uniform(1, 100, 12)
    grid = np.linspace(0.3, 0.9, 6001)
    losses = [np.sum((weight * (iv - v)) ** 2) for v in grid]
    assert surface.flat_vol(iv, weight) == pytest.approx(grid[int(np.argmin(losses))], abs=1e-4)


def test_bootstrap_resamples_days_not_quotes():
    """All quotes of a day share one error, so 400 quotes on 4 days carry 4 observations, not 400."""
    day = np.repeat(pd.date_range("2023-06-01", periods=4), 100)
    errors = pd.DataFrame({"day": day, "method": "svi", "vol": np.repeat([0.0, 0.0, 0.0, 4.0], 100)})
    boot = surface._bootstrap_days(errors, "vol", ["svi"])[:, 0]
    assert set(np.round(boot**2, 6)) == {0.0, 4.0, 8.0, 12.0, 16.0}


def _fit(day_shift: int, level: float, days=(30, 90)):
    q = make_quotes(lambda k, tau: level + 0.3 * k**2, dict.fromkeys(days, 30_000.0))
    q["ts"] += pd.Timedelta(days=day_shift)
    vols = surface.otm_vols(q, surface.implied_forwards(q))
    fit = surface._fit_snapshot(vols)
    for s in fit["slices"].values():
        s["forward"] = 30_000.0
    return vols, fit


def test_stability_uses_yesterdays_smile():
    (v0, f0), (v1, f1) = _fit(0, 0.50), _fit(1, 0.60)
    m = surface.stability_test(pd.concat([v0, v1]), [f0, f1])["methods"]
    assert m["svi_same_moneyness"]["iv_rmse"] == pytest.approx(10, abs=0.1)  # level rose by 10 points
    assert m["svi_shape_todays_atm"]["iv_rmse"] == pytest.approx(0, abs=0.1)  # the shape did not change


def test_calendar_check_flags_falling_total_variance():
    k, slices = np.linspace(-0.3, 0.3, 9), {}
    for tau, vol in ((0.1, 0.9), (0.2, 0.4)):  # w falls from 0.081 to 0.032
        s = SVISlice.fit(k, np.full(9, vol), tau)
        slices[tau] = {"free": s, "clean": s, "k": k}
    ssvi = SSVISurface.fit(np.tile(k, 2), np.repeat([0.9, 0.4], 9), np.repeat([0.1, 0.2], 9))
    d = surface.arbitrage_diagnostics([{"slices": slices, "ssvi": ssvi}])
    assert (d["calendar_share_svi_quoted_strikes"], d["calendar_share_ssvi_wide"]) == (1.0, 0.0)


K = np.linspace(-0.5, 0.5, 11)
CLEAN = [SVISlice(0.01, 0.05, -0.2, 0.0, 0.15, 0.1), SVISlice(0.03, 0.08, -0.2, 0.0, 0.2, 0.2),
         SVISlice(0.06, 0.12, -0.2, 0.0, 0.25, 0.4)]


def quotes_of(slices):
    return [(K, s.vol(K), s.tau, np.ones_like(K)) for s in slices]


def ssvi_of(slices):
    return SSVISurface.fit(np.tile(K, len(slices)), np.concatenate([s.vol(K) for s in slices]),
                           np.repeat([s.tau for s in slices], len(K)))


def smallest_gap(near, far):
    """Smallest w_far / w_near - 1 over ALL k. Squaring twice turns w_far = w_near into a quartic, so the
    sign can only change at its four roots; one point is tested at, between and beyond them."""
    line = np.array([far.b * far.rho - near.b * near.rho,
                     far.a - far.b * far.rho * far.m - near.a + near.b * near.rho * near.m])
    root2 = [s.b**2 * np.array([1, -2 * s.m, s.m**2 + s.sigma**2]) for s in (near, far)]
    rest = np.polysub(root2[0] - root2[1], np.polymul(line, line))
    quartic = np.polysub(np.polymul(rest, rest), 4 * np.polymul(np.polymul(line, line), root2[1]))
    roots = np.sort(np.roots(quartic).real)
    k = np.r_[-1e4, roots[0] - 1, roots, (roots[1:] + roots[:-1]) / 2, roots[-1] + 1, 1e4]
    return (far.total_variance(k) / near.total_variance(k)).min() - 1


def test_smallest_gap_finds_a_narrow_crossing():
    near, far = SVISlice(0.04, 0.1, 0.0, 0.0, 0.1), SVISlice(0.0498, 0.1, 0.0, 0.0, 1e-3)
    gap = lambda k: far.total_variance(k) / near.total_variance(k) - 1  # noqa: E731
    assert gap(1.0) > 0 > gap(0.0)
    assert smallest_gap(near, far) == pytest.approx(gap(0.0), rel=0.02)
    assert smallest_gap(CLEAN[0], CLEAN[1]) > 0


def test_clean_slices_are_returned_untouched():
    out, fell_back = surface.repair(CLEAN, quotes_of(CLEAN), ssvi_of(CLEAN))
    assert not fell_back and all(a is b for a, b in zip(out, CLEAN))


@pytest.mark.parametrize("case", ["at the money", "wing only", "butterfly", "three in a row"])
def test_repair_removes_arbitrage_and_leaves_the_rest_alone(case):
    far = SVISlice(0.4, 0.6, -0.2, 0.0, 0.4, 1.0)
    slices = {
        "at the money": [CLEAN[0], SVISlice(0.004, 0.06, -0.2, 0.0, 0.17, 0.15), far],
        "wing only": [CLEAN[0], SVISlice(0.03, 0.045, -0.2, 0.0, 0.2, 0.2), far],
        "butterfly": [SVISlice(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153, 0.2), far],
        "three in a row": [CLEAN[1], CLEAN[0], SVISlice(0.02, 0.07, -0.2, 0.0, 0.2, 0.3), far],
    }[case]
    butterfly, calendar = surface.violations(slices)
    assert butterfly.any() == (case == "butterfly") and calendar.any() == (case != "butterfly")
    if case == "wing only":  # the quotes and everything near them look fine
        k = np.linspace(-1.5, 1.5, 601)
        assert (slices[1].total_variance(k) > slices[0].total_variance(k)).all()
    out, fell_back = surface.repair(slices, quotes_of(slices), ssvi_of(slices))
    assert not fell_back
    fine = np.linspace(-6, 6, 60_001)
    for s in out:
        assert s.butterfly_g(fine).min() >= -1e-9
    for near, later in zip(out, out[1:]):
        assert smallest_gap(near, later) >= -1e-9
        assert later.b * (1 - later.rho) >= near.b * (1 - near.rho)
        assert later.b * (1 + later.rho) >= near.b * (1 + near.rho)
    assert out[-1] is slices[-1]  # never in conflict, so not refitted
    if case == "wing only":
        assert max(np.abs(a.vol(K) - b.vol(K)).max() for a, b in zip(out, slices)) < 0.01


def test_repair_falls_back_to_ssvi(monkeypatch):
    slices = [CLEAN[1], CLEAN[0]]
    slices = [replace(s, tau=t) for s, t in zip(slices, (0.1, 0.2))]
    ssvi = ssvi_of(slices)
    monkeypatch.setattr(surface, "PENALTIES", ())  # no refit allowed
    out, fell_back = surface.repair(slices, quotes_of(slices), ssvi)
    assert fell_back
    for s in out:
        np.testing.assert_allclose(s.vol(K), ssvi.vol(K, s.tau))
    assert not any(v.any() for v in surface.violations(out, surface.AUDIT_GRID))


def test_repair_respects_quote_weights():
    """A bad quote with almost no weight changes the repair no more than leaving it out."""
    slices = [CLEAN[0], SVISlice(0.004, 0.06, -0.2, 0.0, 0.17, 0.15)]
    good = quotes_of(slices)
    iv, weight = good[0][1].copy(), np.full_like(K, 50.0)
    iv[3], weight[3] = iv[3] + 0.3, 1e-4
    kept = np.arange(len(K)) != 3
    without = (K[kept], iv[kept], slices[0].tau, weight[kept])
    want, _ = surface.repair(slices, [without, good[1]], ssvi_of(slices))
    got, _ = surface.repair(slices, [(K, iv, slices[0].tau, weight), good[1]], ssvi_of(slices))
    for a, b in zip(got, want):
        np.testing.assert_allclose(a.vol(K), b.vol(K), atol=1e-4)


def test_repair_is_wired_into_both_reports(monkeypatch):
    """It starts from the penalised fits, and its slices and fallback flag are the ones passed on."""
    vogt = SVISlice(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    q = make_quotes(lambda k, tau: vogt.vol(k) * 2, {90: 30_000.0, 180: 30_000.0},
                    np.arange(12000, 90001, 3000.0))
    vols = surface.otm_vols(q, surface.implied_forwards(q))
    given = []

    def fake(slices, quotes, ssvi):
        given[:] = slices
        return CLEAN[:2], True

    monkeypatch.setattr(surface, "repair", fake)
    f = surface._fit_snapshot(vols)
    fitted = list(f["slices"].values())
    assert given == [s["clean"] for s in fitted] != [s["free"] for s in fitted]
    assert [s["joint"] for s in fitted] == CLEAN[:2] and f["joint_fell_back"]
    p = surface.predict_heldout(q, surface.choose_heldout(vols, "extrapolation"))
    assert p["joint_fell_back"].all()
    np.testing.assert_array_equal(p["svi_joint"][:2], CLEAN[0].vol(p["k"][:2].to_numpy()))


def test_joint_diagnostics_count_every_method():
    """One snapshot whose second pair crosses and whose third slice has a butterfly; one clean snapshot."""
    crossing = SVISlice(0.02, 0.01, 0.0, 0.0, 0.1, 0.2)
    vogt = SVISlice(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153, 0.4)
    plain, joint = [CLEAN[0], crossing, vogt], [CLEAN[0], replace(crossing, a=0.03), CLEAN[2]]

    def snapshot(plain, joint, fell_back):
        return {"slices": {s.tau: {"clean": s, "joint": j, "k": K} for s, j in zip(plain, joint)},
                "ssvi": ssvi_of(CLEAN), "joint_fell_back": fell_back}

    d = surface.joint_diagnostics([snapshot(plain, joint, True), snapshot(CLEAN, CLEAN, False)])
    assert d["butterfly_share_svi"] == 1 / 6
    assert d["butterfly_share_svi_joint"] == d["butterfly_share_ssvi"] == d["calendar_share_ssvi"] == 0
    assert d["calendar_share_svi"] == 2 / 4  # crossing below CLEAN[0] in the wings, vogt below crossing
    assert d["calendar_share_svi_joint"] == 1 / 4
    assert (d["snapshots"], d["fallback_snapshots"], d["share_of_slices_changed"]) == (2, 1, 2 / 6)
    rms = [np.sqrt(np.mean((j.vol(K) - p.vol(K)) ** 2)) for p, j in zip(plain, joint)]
    assert d["mean_vol_change_points"] == pytest.approx(100 * sum(rms) / 6)


def test_heldout_summary_of_the_repair(monkeypatch):
    """rmse_minus_svi is svi_joint minus svi, and fallbacks are counted once per snapshot."""
    q = make_quotes(skewed, {30: 30100.0, 90: 30400.0})
    q = pd.concat([q.assign(**{c: q[c] + pd.Timedelta(days=d) for c in surface.KEYS}) for d in (0, 1, 2)])
    real = surface.predict_heldout

    def worse_joint(quotes, held):
        p = real(quotes, held)
        day = p["ts"].dt.day.iloc[0]
        return p.assign(svi=p["iv"] + 0.01, svi_joint=p["iv"] + 0.01 * (1 + day), joint_fell_back=day < 3)

    monkeypatch.setattr(surface, "predict_heldout", worse_joint)
    summary, _ = surface.heldout_test(q)
    m = summary["methods"]["svi_joint"]
    assert summary["svi_joint_fallback_snapshots"] == 2  # days 1 and 2 of 1, 2, 3
    assert m["rmse_minus_svi"] == pytest.approx(np.sqrt((4 + 9 + 16) / 3) - 1)
    assert m["rmse_minus_svi_ci95"] == pytest.approx([1, 3], abs=0.01)
    assert "rmse_minus_svi" not in summary["methods"]["svi"]


def test_wide_parity_pairs_are_dropped():
    q = make_quotes(skewed, {30: 30_000.0})
    q["bid"], q["ask"] = q["mid"] - 1_000, q["mid"] + 1_000  # call + put spread is over 5% of every strike
    assert surface.implied_forwards(q).empty


def test_tighter_quotes_weigh_more():
    q = make_quotes(skewed, {30: 30_100.0})
    loose = q["strike"] == 28_000
    q.loc[loose, "bid"], q.loc[loose, "ask"] = 0.85 * q["mid"], 1.15 * q["mid"]
    v = surface.otm_vols(q, surface.implied_forwards(q)).set_index("strike")
    assert v["weight"][28_000] < 0.5 * v["weight"][26_000]
    np.testing.assert_allclose(v["weight"], 1 / np.maximum(v["iv_ask"] - v["iv_bid"], surface.WEIGHT_FLOOR))


def test_violations_catch_tiny_and_distant_arbitrage():
    near = SVISlice(0.04, 0.10, 0.0, 0.0, 0.1, tau=0.1)
    clean = SVISlice(0.05, 0.11, 0.0, 0.0, 0.1, tau=0.2)
    assert not np.any(surface.violations([near, clean])[1])
    slightly_lower = SVISlice(0.04 * (1 - 1e-5), 0.10, 0.0, 0.0, 0.1, tau=0.2)
    assert surface.violations([near, slightly_lower])[1].all()
    # below ``near`` only around k = 3, with both wings and everything up to |k| = 1 in order
    distant = SVISlice(0.04, 0.11, 0.0, 3.0, 0.1, tau=0.2)
    k = np.linspace(-1, 1, 201)
    assert (distant.total_variance(k) > near.total_variance(k)).all()
    assert surface.violations([near, distant])[1].all()


def test_violations_catch_a_tiny_butterfly():
    def vogt(a: float) -> SVISlice:
        return SVISlice(a, 0.1331, 0.3060, 0.3586, 0.4153)

    k = np.linspace(-3, 3, 60_001)
    a = brentq(lambda a: vogt(a).butterfly_g(k).min() + 1e-5, -0.041, -0.01)  # worst g is -0.00001
    assert surface.violations([vogt(a)])[0].all()
    assert not surface.violations([vogt(a + 1e-3)])[0].any()
