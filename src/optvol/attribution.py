"""Where hedged P&L comes from, and whether a hedge that expects vol to move with spot does better.

Part 1, P&L attribution. Every hour a short option is marked at Black-76 with the book's last known vol, and
that hour's P&L is split by repricing in a fixed order (F* is the forward if the basis had not moved):

    (F0, vol0, tau0) -> (F*, vol0, tau1) -> (F*, vol1, tau1) -> (F1, vol1, tau1)
        constant-vol leg         vol leg            carry leg

* gamma_theta: constant-vol leg after a perfect delta hedge: realised against implied variance. Spot and time
  move together because a Taylor expansion fails near expiry, where this leg must end at the payoff.
* stale_delta: (coins held - current Black delta) * spot move. Zero when hedging every hour.
* vega, vanna, volga: first and second-order terms of the vol leg, expanded around (F0, vol0) at tau1.
* residual: the vol leg minus those three terms, the only part that is not explained.
* carry: the forward moving relative to spot.
* jump: the whole P&L of hours in which spot moved more than JUMP_MULTIPLE ATM-implied hourly stds. If quotes
  overshoot in such an hour (on 17 August 2023 the implied forward fell 2% below spot for a few hours), the
  rebound is booked later, under carry or vega, so the shares of those terms partly offset the jump's.
* entry_mark: sale price minus the model mark at entry (in-the-money quotes differ from the smile vol).

Part 2, minimum-variance delta. All choices below were fixed before any result was seen:
* Hull and White (2017): coins = Black + vega / (S sqrt(tau)) * (a + b d + c d^2), with d the call delta. The
  coefficients come from least squares on one-day hedging errors, refitted daily on an expanding window of
  errors that ended strictly before the hedge time, after BURN_IN_DAYS days.
* Sticky strike (the vol of a strike stays put as spot moves) is the Black smile delta itself, the baseline.
  Sticky moneyness (the smile moves along with the forward) adds -vega * slope / S, with the slope d(vol)/dk
  taken from a quadratic smile fitted to that hour's quotes.
* Tested on one-day errors of every liquid option, and on the book of positions held to expiry.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from optvol import hedging as hd
from optvol.black import greeks, price

TERMS = ["gamma_theta", "stale_delta", "vega", "vanna", "volga", "jump", "carry", "entry_mark", "residual"]
VOL_TERMS = ["vega", "vanna", "volga", "residual"]  # these add up to the exact vol leg
JUMP_MULTIPLE = 4.0  # a normal hourly return passes this about once in two years

BURN_IN_DAYS = 30
PANEL_DAYS = (2, 35)  # days to expiry at the start of the one-day error
PANEL_DELTAS = (0.05, 0.95)  # call delta; the spread filter is hedging.MAX_SPREAD
DAY_BLOCK = 5  # consecutive days drawn together in the panel bootstrap
MAX_Z = 2.0  # the smile is fitted and evaluated within 2 stds of the forward
MIN_STRIKES = 5


# ---------------------------------------------------------------- P&L attribution

def attribute(book: hd.Book, hold: np.ndarray, jump_multiple: float = JUMP_MULTIPLE,
              vol_first: bool = False) -> pd.DataFrame:
    """TERMS per position, in % of spot at entry. Each row adds up to the ledger P&L before costs.

    ``vol_first`` moves vol before spot and time, to show how much the order matters. The spot-vol cross
    effect then falls in gamma_theta instead of vanna.
    """
    p = book.positions
    i, j = np.nonzero(book.tau[:, :-1] > 0)  # the hours j to j+1 that each position is alive
    strike, is_call = p["strike"].to_numpy()[i], p["is_call"].to_numpy()[i]
    (S0, F0, vol0, tau0), (S1, F1, vol1, tau1) = (
        [a[i, col] for a in (book.spot, book.forward, book.smile_vol, book.tau)] for col in (j, j + 1))
    F_star = F0 * S1 / S0
    dS, dF, dvol = S1 - S0, F_star - F0, vol1 - vol0

    def value(F, vol, tau):
        return price(F, strike, tau, vol, is_call)

    delta = greeks(F0, strike, tau0, vol0, is_call)["delta"]
    if vol_first:
        constant_vol = value(F_star, vol1, tau1) - value(F0, vol1, tau0)
        vol_leg = value(F0, vol1, tau0) - value(F0, vol0, tau0)
        tau_vol, move = tau0, 0.0
    else:
        constant_vol = value(F_star, vol0, tau1) - value(F0, vol0, tau0)
        vol_leg = value(F_star, vol1, tau1) - value(F_star, vol0, tau1)
        tau_vol, move = tau1, dF
    g = {k: np.where(tau_vol > 0, v, 0.0) for k, v in greeks(F0, strike, tau_vol, vol0, is_call).items()}

    hours = pd.DataFrame({  # signs are those of the seller
        "gamma_theta": delta * dF - constant_vol,
        "stale_delta": (hold[i, j] - delta * F0 / S0) * dS,
        "vega": -g["vega"] * dvol,
        "vanna": -g["vanna"] * move * dvol,
        "volga": -g["volga"] * dvol**2 / 2,
        "carry": value(F_star, vol1, tau1) - value(F1, vol1, tau1),
    })
    hours["residual"] = -vol_leg - hours[["vega", "vanna", "volga"]].sum(axis=1)
    jump = is_jump(book, jump_multiple)[i, j]
    hours["jump"] = np.where(jump, hours.sum(axis=1), 0.0)
    hours.loc[jump, hours.columns != "jump"] = 0.0

    out = hours.groupby(i).sum()
    mark = price(book.forward[:, 0], p["strike"], book.tau[:, 0], book.smile_vol[:, 0], p["is_call"])
    out["entry_mark"] = p["mid"].to_numpy() - mark
    return out[TERMS].mul(100 / p["spot"].to_numpy(), axis=0)


def is_jump(book: hd.Book, multiple: float = JUMP_MULTIPLE) -> np.ndarray:
    """True for hours j to j+1 whose log return exceeds ``multiple`` stds implied by the ATM vol at j."""
    limit = multiple * book.atm_vol[:, :-1] / np.sqrt(hd.HOURS_PER_YEAR)
    return (np.abs(np.diff(np.log(book.spot), axis=1)) > limit) & (book.tau[:, :-1] > 0)


def variance_shares(terms: pd.DataFrame, expiry: pd.Series) -> dict:
    """cov(term, total) / var(total) with block-bootstrap intervals over expiries. The shares add up to 1."""
    x = terms.to_numpy()
    total = x.sum(axis=1, keepdims=True)
    member, draw = hd.block_draws(expiry)

    def average(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return weight @ (member @ values) / (weight @ member.sum(axis=1))[:, None]

    def share(weight: np.ndarray) -> np.ndarray:
        """``weight[b, e]`` is how often expiry e was drawn in resample b."""
        cov = average(x * total, weight) - average(x, weight) * average(total, weight)
        return cov / (average(total**2, weight) - average(total, weight) ** 2)

    point = share(np.ones((1, len(member))))[0]
    boot = share((draw[:, :, None] == np.arange(len(member))).sum(axis=1).astype(float))
    return {name: {"share": point[k], "ci": hd._interval(boot[:, k]),
                   "mean": x[:, k].mean(), "std": x[:, k].std()} for k, name in enumerate(terms)}


def attribution_results(book: hd.Book) -> dict:
    """Shares for hourly and daily hedging, by bucket, with checks on the order and the jump threshold."""
    p = book.positions
    smile = hd.hedge_ratio(book)
    holds = {"1h": smile, "24h": hd._closed(book, hd.rebalance_every(smile, 24))}
    atm = (p["bucket"] == "atm").to_numpy()
    groups = {"all": np.ones(len(p), dtype=bool), "atm": atm, "wing": ~atm}
    frozen = replace(book, smile_vol=np.broadcast_to(book.smile_vol[:, :1], book.smile_vol.shape))

    def tables(marks: hd.Book, hold: np.ndarray) -> dict:
        terms = attribute(marks, hold)
        out = {}
        for name, keep in groups.items():
            t = terms[keep]
            out[name] = {
                "total_std": t.sum(axis=1).std(ddof=0),
                "corr_vega_gamma_theta": t["vega"].corr(t["gamma_theta"]) if t["vega"].std() > 0 else None,
                "terms": variance_shares(t, p.loc[keep, "expiry"])}
        return out

    def brief(terms: pd.DataFrame) -> dict:
        """Shares of the main groups of terms; ``vol`` is the whole vol leg."""
        merged = terms[["gamma_theta", "jump"]].assign(
            vol=terms[VOL_TERMS].sum(axis=1), other=terms[["stale_delta", "carry", "entry_mark"]].sum(axis=1))
        return {k: v["share"] for k, v in variance_shares(merged, p["expiry"]).items()}

    jump = is_jump(book)
    times = pd.DatetimeIndex(book_times(book)[:, :-1][jump])
    by_rule = {name: tables(book, hold) for name, hold in holds.items()}
    at_entry_vol = {name: tables(frozen, hold) for name, hold in holds.items()}
    return {
        "units": "percent of spot at entry; share = cov(term, total) / var(total)",
        "jump_multiple": JUMP_MULTIPLE,
        "n_jump_hours": int(times.nunique()),
        "pct_position_hours_in_jumps": 100 * jump.sum() / (book.tau > 0).sum(),
        "pct_positions_with_a_jump": 100 * jump.any(axis=1).mean(),
        "marked_at_current_vol": by_rule,
        "marked_at_entry_vol": at_entry_vol,
        "order_check_1h": {"vol_last": brief(attribute(book, smile)),
                           "vol_first": brief(attribute(book, smile, vol_first=True))},
        # "inf" has no jump term, so it shows which legs the jump hours are made of
        "jump_multiple_check_1h": {str(m): brief(attribute(book, smile, m)) for m in (3.0, 4.0, 5.0, np.inf)},
        "figure": {"terms": TERMS, "bars": [
            {"hedge": rule, "bucket": bucket, "marks": marks,
             "shares": [table[rule][bucket]["terms"][t]["share"] for t in TERMS]}
            for marks, table in (("current_vol", by_rule), ("entry_vol", at_entry_vol))
            for rule in holds for bucket in groups]},
    }


# ---------------------------------------------------------------- minimum-variance delta

def fit_smiles(vols: pd.DataFrame) -> pd.DataFrame:
    """Quadratic smile per (ts, expiry): vol = c0 + c1 z + c2 z^2 with z = ln(K/F) / (atm vol * sqrt(tau))."""
    atm = hd.atm_vols(vols)[["ts", "expiry", "iv"]].rename(columns={"iv": "atm"})
    v = vols.merge(atm, on=["ts", "expiry"])
    v["z"] = np.log(v["strike"] / v["forward"]) / (v["atm"] * np.sqrt(v["tau"]))
    v = v[v["z"].abs() <= MAX_Z]
    v = v[v.groupby(["ts", "expiry"])["z"].transform("size") >= MIN_STRIKES]
    group = v.groupby(["ts", "expiry"]).ngroup().to_numpy()
    X = np.vander(v["z"], 3, increasing=True)
    A, y = np.zeros((group.max() + 1, 3, 3)), np.zeros((group.max() + 1, 3))
    np.add.at(A, group, X[:, :, None] * X[:, None, :])
    np.add.at(y, group, X * v["iv"].to_numpy()[:, None])
    c = np.linalg.solve(A, y[:, :, None])[:, :, 0]
    keys = v[["ts", "expiry"]].drop_duplicates().sort_values(["ts", "expiry"], ignore_index=True)
    return keys.assign(c1=c[:, 1], c2=c[:, 2])


def smile_slope(k, atm_vol, tau, c1, c2):
    """d(vol)/dk of the fitted smile at log-moneyness k, held flat beyond MAX_Z."""
    scale = atm_vol * np.sqrt(tau)
    return (c1 + 2 * c2 * np.clip(k / scale, -MAX_Z, MAX_Z)) / scale


def daily_panel(options: pd.DataFrame, vols: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """One-day changes, ENTRY_HOUR to ENTRY_HOUR, of every liquid out-of-the-money option.

    One row per strike: a call and a put share one vol, so their hedging errors are the same. Filters use the
    first day's quotes only, but the strike must also have a vol exactly one day later to be repriced.
    ``error`` is the option's price change less the gain on the Black hedge, per unit of spot.
    """
    atm = hd.atm_vols(vols)[["ts", "expiry", "iv"]].rename(columns={"iv": "atm_vol"})
    q = vols[(vols["ts"].dt.hour == hd.ENTRY_HOUR) & (vols["tau"] * 365.25).between(*PANEL_DAYS)]
    q = q.assign(is_call=q["strike"] >= q["forward"])
    q = q.merge(options[["ts", "expiry", "strike", "is_call", "bid", "mid", "ask"]],
                on=["ts", "expiry", "strike", "is_call"])
    q["call_delta"] = greeks(q["forward"], q["strike"], q["tau"], q["iv"], True)["delta"]
    q = q[(q["ask"] - q["bid"] <= hd.MAX_SPREAD * q["mid"]) & q["call_delta"].between(*PANEL_DELTAS)]
    q = q.merge(atm, on=["ts", "expiry"]).merge(fit_smiles(vols), on=["ts", "expiry"])
    q["end"] = q["ts"] + pd.Timedelta(days=1)
    later = vols.rename(columns={"ts": "end", "tau": "tau1", "forward": "forward1", "iv": "iv1"})
    q = q.merge(later, on=["end", "expiry", "strike"], how="left").sort_values(["ts", "expiry", "strike"])
    q["spot"], q["spot1"] = (close.reindex(q[c]).to_numpy() for c in ("ts", "end"))
    g = greeks(q["forward"], q["strike"], q["tau"], q["iv"], q["is_call"])
    change = price(q["forward1"], q["strike"], q["tau1"], q["iv1"], q["is_call"]) - q["mid"]
    q["ret"] = q["spot1"] / q["spot"] - 1
    q["error"] = change / q["spot"] - g["delta"] * q["forward"] / q["spot"] * q["ret"]
    q["vega_rt"] = g["vega"] / (q["spot"] * np.sqrt(q["tau"]))
    slope = smile_slope(np.log(q["strike"] / q["forward"]), q["atm_vol"], q["tau"], q["c1"], q["c2"])
    q["sticky_moneyness"] = -g["vega"] * slope / q["spot"]
    return q.reset_index(drop=True)


def fit_walk_forward(panel: pd.DataFrame, burn_in: int = BURN_IN_DAYS) -> pd.DataFrame:
    """Hull-White a, b, c by the end time of the last error used: an expanding least-squares fit."""
    p = panel.dropna(subset=["error"])
    x = np.vander(p["call_delta"], 3, increasing=True) * (p["vega_rt"] * p["ret"]).to_numpy()[:, None]
    day, ends = pd.factorize(p["end"], sort=True)
    A, y = np.zeros((len(ends), 3, 3)), np.zeros((len(ends), 3))
    np.add.at(A, day, x[:, :, None] * x[:, None, :])
    np.add.at(y, day, x * p["error"].to_numpy()[:, None])
    A, y = A.cumsum(axis=0)[burn_in - 1:], y.cumsum(axis=0)[burn_in - 1:]
    return pd.DataFrame(np.linalg.solve(A, y[:, :, None])[:, :, 0], index=ends[burn_in - 1:],
                        columns=["a", "b", "c"])


def hull_white(fits: pd.DataFrame, times: np.ndarray, call_delta: np.ndarray,
               vega_rt: np.ndarray) -> np.ndarray:
    """Coins to add to the Black hedge, from the latest fit that ended strictly before each time."""
    last = np.searchsorted(fits.index.to_numpy(), times, side="left") - 1
    fit = np.where((last >= 0)[..., None], fits.to_numpy()[last], np.nan)
    return vega_rt * (fit[..., 0] + fit[..., 1] * call_delta + fit[..., 2] * call_delta**2)


def book_times(book: hd.Book) -> np.ndarray:
    """Clock time of every column, frozen at expiry like the rest of the book."""
    p = book.positions
    times = p["ts"].to_numpy()[:, None] + np.arange(book.tau.shape[1]) * hd.HOUR.to_timedelta64()
    return np.minimum(times, p["expiry"].to_numpy()[:, None])


def book_ratios(book: hd.Book, fits: pd.DataFrame, smiles: pd.DataFrame) -> dict[str, np.ndarray]:
    """Hourly coins under each delta. Hull-White is NaN before its first fit; a missing smile adds nothing."""
    p, times = book.positions, book_times(book)
    alive = book.tau > 0
    strike, tau = p["strike"].to_numpy()[:, None], np.where(alive, book.tau, np.nan)
    g = greeks(book.forward, strike, tau, book.smile_vol, True)
    hours = pd.date_range(times.min(), times.max(), freq="h")
    row = ((times - times.min()) / hd.HOUR.to_timedelta64()).astype(int)
    wide = smiles.pivot(index="ts", columns="expiry").reindex(hours.union(smiles["ts"].unique())).ffill()
    c1, c2 = (wide.loc[hours, c].reindex(columns=p["expiry"].unique()) for c in ("c1", "c2"))
    col = c1.columns.get_indexer(p["expiry"])[:, None]
    slope = smile_slope(np.log(strike / book.forward), book.atm_vol, tau,
                        c1.to_numpy()[row, col], c2.to_numpy()[row, col])
    black = hd.hedge_ratio(book)
    extra = {"hull_white": hull_white(fits, times, g["delta"], g["vega"] / (book.spot * np.sqrt(tau))),
             "sticky_moneyness": np.nan_to_num(-g["vega"] * slope / book.spot)}
    return {"black": black, **{k: np.where(alive, black + v, 0.0) for k, v in extra.items()}}


def panel_gain(panel: pd.DataFrame, extra: pd.DataFrame) -> dict:
    """Hull-White's Gain = 1 - SSE(method) / SSE(Black), with intervals from blocks of days."""
    errors = panel[["error"]].to_numpy() - extra.to_numpy() * panel[["ret"]].to_numpy()
    member, draw = hd.block_draws(panel["ts"], block=DAY_BLOCK)
    sse = member @ np.column_stack([panel["error"], errors]) ** 2
    boot = sse[draw].sum(axis=1)
    return {name: {"gain": 1 - sse[:, k].sum() / sse[:, 0].sum(),
                   "ci": hd._interval(1 - boot[:, k] / boot[:, 0]),
                   "rmse": np.sqrt(np.mean(errors[:, k - 1] ** 2)) * 100}
            for k, name in enumerate(extra, start=1)}


def min_variance_results(options: pd.DataFrame, vols: pd.DataFrame, close: pd.Series, book: hd.Book) -> dict:
    """Black, Hull-White and sticky-moneyness deltas on the daily panel and on the book, same rows for all."""
    everything = daily_panel(options, vols, close)
    panel = everything.dropna(subset=["error"]).reset_index(drop=True)
    fits, smiles = fit_walk_forward(panel), fit_smiles(vols)
    panel["hull_white"] = hull_white(fits, panel["ts"].to_numpy(), panel["call_delta"], panel["vega_rt"])
    test = panel.dropna(subset=["hull_white"])
    methods = ["hull_white", "sticky_moneyness"]
    below = test["call_delta"] < 0.5

    ratios = book_ratios(book, fits, smiles)
    keep = np.isfinite(ratios["hull_white"]).all(axis=1)
    p = book.positions[keep]
    holds = {f"{name}_{step}h": hd._closed(book, hd.rebalance_every(ratio, step))
             for step in (1, 4, 24) for name, ratio in ratios.items()}
    result = {k: v[keep] for k, v in hd.backtest(book, holds).items()}
    gross, turnover = result["gross"], result["turnover"]
    boot_std = hd.block_bootstrap(gross.to_numpy(), p["expiry"])[1]
    grid = {m: {"mean": gross[m].mean(), "std": gross[m].std(ddof=0), "std_ci": hd._interval(boot_std[:, i]),
                "turnover": turnover[m].mean(), "cost_at_5bps": turnover[m].mean() * 5 / 1e4,
                "std_after_5bps": (gross[m] - turnover[m] * 5 / 1e4).std(ddof=0)}
            for i, m in enumerate(gross)}
    return {
        "design": {"burn_in_days": BURN_IN_DAYS, "panel_days_to_expiry": PANEL_DAYS,
                   "panel_call_delta": PANEL_DELTAS, "max_spread_over_mid": hd.MAX_SPREAD,
                   "bootstrap_block_days": DAY_BLOCK, "sticky_strike": "identical to the Black smile delta"},
        "panel": {
            "n_options": len(test), "n_days": int(test["ts"].nunique()),
            "first_day": str(test["ts"].min()), "last_day": str(test["ts"].max()),
            "pct_dropped_without_a_quote_one_day_later": 100 * everything["error"].isna().mean(),
            "black_rmse_pct_of_spot": 100 * np.sqrt(np.mean(test["error"] ** 2)),
            "all": panel_gain(test, test[methods]),
            "call_delta_below_half": panel_gain(test[below], test.loc[below, methods]),
            "call_delta_above_half": panel_gain(test[~below], test.loc[~below, methods]),
        },
        "coefficients": {"end": [str(t) for t in fits.index], **fits.to_dict("list")},
        "book": {
            "n_positions": len(p), "n_expiries": int(p["expiry"].nunique()),
            "first_entry": str(p["ts"].min()),
            "units": "percent of spot at entry", "grid": grid,
            "std_differences_at_zero_cost": hd.std_differences(p, gross, [
                (f"{m}_{step}h", f"black_{step}h") for step in (1, 4, 24) for m in methods]),
        },
    }
