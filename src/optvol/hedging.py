"""Delta hedging a short option: first in a simulated world with known answers, then on real quotes.

Both use the same ledger (`hedge_ledger`), so the simulation checks the code that produces the real results.
The profit of selling one option at ``premium`` and holding ``hold`` coins of spot against it is

    premium - payoff + sum(hold[j] * (spot[j+1] - spot[j])) - cost_rate * sum(|trade[j]| * spot[j])

Backtest assumptions:
* Settlement uses the 08:00 UTC spot price as a proxy for the exchange's settlement index.
* The hedge is spot, but Black-76 delta is per unit of forward, so coins held = delta * F / S.
* Interest and funding on the hedge are ignored in P&L; `carry` reports what they would cost at the
  parity-implied rate. Exchange fees on the option and margin are ignored too.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from optvol.black import greeks, implied_vol, price
from optvol.data import load_options, load_spot
from optvol.surface import implied_forwards

HOUR = pd.Timedelta(hours=1)
HOURS_PER_YEAR = 365.25 * 24

ENTRY_HOUR = 8  # UTC; also the expiry hour, so daily hedges line up with settlement
MIN_DAYS, MAX_DAYS = 5, 35
TARGET_DELTAS = {"atm": 0.50, "wing": 0.25}
DELTA_TOLERANCE = 0.10
MAX_SPREAD = 0.10  # (ask - bid) / mid at entry

COSTS_BPS = [0, 2, 5, 10]


# ---------------------------------------------------------------- the ledger

def hedge_ledger(spot: np.ndarray, hold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trading gain and traded notional per row. ``hold[:, j]`` coins are held from time j to j+1.

    The last column of ``hold`` must be 0: the hedge is sold at the end, and that trade is counted as well.
    """
    if np.any(hold[:, -1] != 0):
        raise ValueError("the hedge must be closed in the last column")
    gain = np.sum(hold[:, :-1] * np.diff(spot, axis=1), axis=1)
    trades = np.diff(hold, axis=1, prepend=0.0)
    return gain, np.sum(np.abs(trades) * spot, axis=1)


def rebalance_every(target: np.ndarray, step: int | None) -> np.ndarray:
    """Hold the target ratio of the latest rebalance: every ``step`` columns, or only at entry if None."""
    last = np.arange(target.shape[1])
    last = last * 0 if step is None else last - last % step
    return target[:, last]


def rebalance_band(target: np.ndarray, width: float) -> np.ndarray:
    """Trade back to the target only when it is more than ``width`` away from the current holding."""
    hold = np.empty_like(target)
    current = hold[:, 0] = target[:, 0]
    for j in range(1, target.shape[1]):
        current = np.where(np.abs(target[:, j] - current) > width, target[:, j], current)
        hold[:, j] = current
    return hold


# ---------------------------------------------------------------- simulation with known volatility

def simulate_gbm_hedge(n_steps: int, n_paths: int = 20_000, spot: float = 100.0, strike: float = 100.0,
                       tau: float = 30 / 365.25, sigma: float = 0.5, drift: float = 0.0,
                       seed: int = 0) -> np.ndarray:
    """P&L per path of selling a call at the true volatility and hedging ``n_steps`` times (zero rates)."""
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    steps = (drift - sigma**2 / 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    paths = spot * np.exp(np.cumsum(np.column_stack([np.zeros(n_paths), steps]), axis=1))
    time_left = tau - dt * np.arange(n_steps)
    hold = np.zeros_like(paths)
    hold[:, :-1] = greeks(paths[:, :-1], strike, time_left, sigma, True)["delta"]
    gain, _ = hedge_ledger(paths, hold)
    return price(spot, strike, tau, sigma, True) - np.maximum(paths[:, -1] - strike, 0) + gain


def discrete_hedge_std(vega: np.ndarray, sigma: np.ndarray, n_steps: np.ndarray) -> np.ndarray:
    """Standard approximation for the hedging error of an at-the-money option hedged n_steps times."""
    return np.sqrt(np.pi / 4) * vega * sigma / np.sqrt(n_steps)


# ---------------------------------------------------------------- vols and positions from real quotes

def quoted_vols(options: pd.DataFrame, forwards: pd.DataFrame) -> pd.DataFrame:
    """One implied vol per (ts, expiry, strike), from the mid of the out-of-the-money side.

    A call and a put at the same strike share one vol, and the out-of-the-money quote is the tighter one.
    """
    q = options.merge(forwards[["ts", "expiry", "forward"]], on=["ts", "expiry"])
    q = q[(q["is_call"] == (q["strike"] >= q["forward"])) & q["mid"].notna()]
    iv = implied_vol(*(q[c].to_numpy() for c in ("mid", "forward", "strike", "tau", "is_call")))
    return q.assign(iv=iv).loc[np.isfinite(iv), ["ts", "expiry", "strike", "tau", "forward", "iv"]]


def atm_vols(vols: pd.DataFrame) -> pd.DataFrame:
    """The vol at the strike nearest the forward, per (ts, expiry)."""
    distance = np.log(vols["strike"] / vols["forward"]).abs()
    nearest = distance.groupby([vols["ts"], vols["expiry"]]).idxmin()
    return vols.loc[nearest].reset_index(drop=True)


def select_positions(options: pd.DataFrame, vols: pd.DataFrame) -> pd.DataFrame:
    """Options sold each day at ENTRY_HOUR, using only that hour's quotes.

    For every expiry MIN_DAYS to MAX_DAYS away, for calls and for puts, and for each target |delta|: the
    option with the closest |delta| among those with a two-sided quote no wider than MAX_SPREAD of mid.
    Expiries after the last snapshot are left out, since they cannot be hedged to settlement.
    """
    days = options["tau"] * 365.25
    q = options[(options["ts"].dt.hour == ENTRY_HOUR) & days.between(MIN_DAYS, MAX_DAYS)
                & (options["expiry"] <= options["ts"].max())
                & ((options["ask"] - options["bid"]) <= MAX_SPREAD * options["mid"])]
    q = q.merge(vols[["ts", "expiry", "strike", "forward", "iv"]], on=["ts", "expiry", "strike"])
    g = greeks(q["forward"], q["strike"], q["tau"], q["iv"], q["is_call"])
    q = q.assign(delta=g["delta"], vega=g["vega"])
    picks = []
    for bucket, target in TARGET_DELTAS.items():
        miss = (q["delta"].abs() - target).abs()
        near = q.assign(bucket=bucket, miss=miss)[miss <= DELTA_TOLERANCE]
        picks.append(near.sort_values("miss").drop_duplicates(["ts", "expiry", "is_call"]))
    keep = ["ts", "expiry", "strike", "is_call", "bucket", "tau",
            "bid", "mid", "forward", "iv", "delta", "vega"]
    return pd.concat(picks)[keep].sort_values(["ts", "expiry", "is_call", "bucket"], ignore_index=True)


@dataclass
class Book:
    """Positions and their hourly history. Arrays are (position, hours since entry), frozen at expiry."""

    positions: pd.DataFrame
    spot: np.ndarray
    forward: np.ndarray
    tau: np.ndarray  # 0 from expiry onwards
    smile_vol: np.ndarray  # vol at the option's own strike, last known value
    atm_vol: np.ndarray  # vol at the forward for the same expiry, last known value
    stale: np.ndarray  # True while alive but with no vol quoted at that hour for this strike
    gap: np.ndarray  # True while alive but with no snapshot of any option at that hour


def build_book(options: pd.DataFrame, close: pd.Series, vols: pd.DataFrame | None = None) -> Book:
    """Choose positions and line up spot, forward and vols by hour. Missing vols keep the last known value."""
    options = options[options["tau"] * 365.25 <= MAX_DAYS + 1]
    vols = quoted_vols(options, implied_forwards(options)) if vols is None else vols
    pos = select_positions(options, vols)
    hours = pd.date_range(options["ts"].min(), options["ts"].max(), freq="h")
    spot = close.reindex(hours).ffill().to_numpy()

    def wide(frame: pd.DataFrame, columns: str | list[str], value: str) -> pd.DataFrame:
        return frame.pivot(index="ts", columns=columns, values=value).reindex(hours)

    atm = atm_vols(vols)
    atm["rate"] = np.log(atm["forward"] / close.reindex(atm["ts"]).to_numpy()) / atm["tau"]
    own_vol = wide(vols, ["expiry", "strike"], "iv")
    atm_vol, rate = wide(atm, "expiry", "iv"), wide(atm, "expiry", "rate")

    pos["spot"] = close.reindex(pos["ts"]).to_numpy()
    start = hours.get_indexer(pos["ts"])
    end = hours.get_indexer(pos["expiry"])
    longest = int((end - start).max())
    row = np.minimum(start[:, None] + np.arange(longest + 1), end[:, None])  # then stays on the expiry row
    alive = row < end[:, None]
    strike_col = own_vol.columns.get_indexer(pd.MultiIndex.from_frame(pos[["expiry", "strike"]]))[:, None]
    expiry_col = atm_vol.columns.get_indexer(pos["expiry"])[:, None]
    tau = (end[:, None] - row) / HOURS_PER_YEAR
    carry_rate = rate.ffill().to_numpy()[row, expiry_col]  # a rate, so the basis shrinks to 0 at expiry
    return Book(
        positions=pos,
        spot=spot[row],
        forward=spot[row] * np.exp(carry_rate * tau),
        tau=tau,
        smile_vol=own_vol.ffill().to_numpy()[row, strike_col],
        atm_vol=atm_vol.ffill().to_numpy()[row, expiry_col],
        stale=own_vol.isna().to_numpy()[row, strike_col] & alive,
        gap=~hours.isin(options["ts"].unique())[row] & alive,
    )


def hedge_ratio(book: Book, vol: str = "smile") -> np.ndarray:
    """Coins of spot that offset one short option at every hour: Black-76 delta * F / S, 0 once expired."""
    sigma = book.smile_vol if vol == "smile" else book.atm_vol
    p = book.positions
    with np.errstate(invalid="ignore"):
        delta = greeks(book.forward, p["strike"].to_numpy()[:, None], book.tau, sigma,
                       p["is_call"].to_numpy()[:, None])["delta"]
    return np.where(book.tau > 0, delta * book.forward / book.spot, 0.0)


def _closed(book: Book, hold: np.ndarray) -> np.ndarray:
    """The hedge is sold at expiry."""
    return np.where(book.tau > 0, hold, 0.0)


def rules(book: Book) -> dict[str, np.ndarray]:
    """Holdings under every hedging rule."""
    smile, flat = hedge_ratio(book, "smile"), hedge_ratio(book, "atm")
    return {
        "unhedged": np.zeros_like(smile),
        "entry_only": _closed(book, rebalance_every(smile, None)),
        "24h": _closed(book, rebalance_every(smile, 24)),
        "8h": _closed(book, rebalance_every(smile, 8)),
        "4h": _closed(book, rebalance_every(smile, 4)),
        "1h": smile,
        "band_0.05": _closed(book, rebalance_band(smile, 0.05)),
        "band_0.10": _closed(book, rebalance_band(smile, 0.10)),
        "24h_flat_atm_vol": _closed(book, rebalance_every(flat, 24)),
        "1h_flat_atm_vol": flat,
    }


def backtest(book: Book, holdings: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    """Per position and rule, in % of spot at entry: ``gross`` P&L at mid, ``turnover`` and ``carry``."""
    p = book.positions
    s0, settle = p["spot"].to_numpy(), book.spot[:, -1]
    sign = np.where(p["is_call"], 1.0, -1.0)
    payoff = np.maximum(sign * (settle - p["strike"]), 0.0)
    basis_per_hour = np.log(book.forward / book.spot) / np.maximum(book.tau * HOURS_PER_YEAR, 1.0)
    out = {"gross": {}, "turnover": {}, "carry": {}}
    for name, hold in holdings.items():
        gain, turnover = hedge_ledger(book.spot, hold)
        out["gross"][name] = 100 * (p["mid"] - payoff + gain) / s0
        out["turnover"][name] = 100 * turnover / s0
        out["carry"][name] = 100 * np.sum(hold * book.spot * basis_per_hour, axis=1) / s0
    return {k: pd.DataFrame(v) for k, v in out.items()}


# ---------------------------------------------------------------- statistics

def block_draws(group: pd.Series, block: int = 3, n_boot: int = 5000,
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Membership (n_groups, n_rows) as 0/1, and the groups drawn in each resample (n_boot, n_groups).

    Groups (expiries or days) are drawn as circular blocks of consecutive ones.
    """
    codes, uniques = pd.factorize(group, sort=True)
    n = len(uniques)
    member = (codes[:, None] == np.arange(n)).astype(float).T
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (n_boot, int(np.ceil(n / block))))
    return member, ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]


def block_bootstrap(pnl: np.ndarray, expiry: pd.Series, block: int = 3, n_boot: int = 5000,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Resampled means and stds, each (n_boot, n_columns), from circular blocks of consecutive expiries.

    Positions sharing an expiry settle on the same price, and neighbouring expiries overlap in time, so whole
    runs of expiries are drawn together. All columns use the same draws, which makes differences paired.
    """
    member, draw = block_draws(expiry, block, n_boot, seed)
    count, total, squares = member.sum(axis=1), member @ pnl, member @ pnl**2
    size = count[draw].sum(axis=1)[:, None]
    mean = total[draw].sum(axis=1) / size
    var = squares[draw].sum(axis=1) / size - mean**2
    return mean, np.sqrt(np.maximum(var, 0))


def _interval(samples: np.ndarray) -> list[float]:
    return np.percentile(samples, [2.5, 97.5]).tolist()


def summarise(positions: pd.DataFrame, result: dict[str, pd.DataFrame], costs_bps: list[float]) -> dict:
    """The rule x cost grid: mean, std and variance reduction against unhedged, with 95% intervals."""
    gross, turnover = result["gross"], result["turnover"]
    half_spread = (100 * (positions["mid"] - positions["bid"]) / positions["spot"]).mean()
    grid = {}
    for bps in costs_bps:
        net = gross - turnover * bps / 1e4
        mean, std = net.mean(), net.std(ddof=0)
        boot_mean, boot_std = block_bootstrap(net.to_numpy(), positions["expiry"])
        boot_reduction = 100 * (1 - (boot_std / boot_std[:, [net.columns.get_loc("unhedged")]]) ** 2)
        for i, rule in enumerate(net):
            grid.setdefault(rule, {})[f"{bps}bps"] = {
                "mean": mean[rule], "mean_ci": _interval(boot_mean[:, i]),
                "mean_if_sold_at_bid": mean[rule] - half_spread,
                "mean_cost": turnover[rule].mean() * bps / 1e4,
                "std": std[rule], "std_ci": _interval(boot_std[:, i]),
                "variance_reduction_pct": 100 * (1 - (std[rule] / std["unhedged"]) ** 2),
                "variance_reduction_pct_ci": _interval(boot_reduction[:, i]),
            }
    return grid


def std_differences(positions: pd.DataFrame, gross: pd.DataFrame, pairs: list[tuple[str, str]]) -> dict:
    """std(first) - std(second) at zero cost, with paired bootstrap intervals."""
    _, boot = block_bootstrap(gross.to_numpy(), positions["expiry"])
    col = gross.columns.get_loc
    std = gross.std(ddof=0)
    return {f"{a} minus {b}": {"difference": std[a] - std[b],
                               "ci": _interval(boot[:, col(a)] - boot[:, col(b)])}
            for a, b in pairs}


# ---------------------------------------------------------------- results

def simulation_results(steps: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)) -> dict:
    """Hedging error against the number of hedges, next to theory, for a 30-day at-the-money call."""
    sigma, tau = 0.5, 30 / 365.25
    vega = greeks(100.0, 100.0, tau, sigma, True)["vega"]
    curve = []
    for n in steps:
        pnl = simulate_gbm_hedge(n, sigma=sigma, tau=tau)
        curve.append({"n_hedges": n, "std": pnl.std(), "theory": discrete_hedge_std(vega, sigma, n),
                      "mean": pnl.mean(), "mean_stderr": pnl.std() / np.sqrt(len(pnl))})
    slope = np.polyfit(np.log([c["n_hedges"] for c in curve]), np.log([c["std"] for c in curve]), 1)[0]
    return {"spot": 100, "sigma": sigma, "tau_days": 30, "n_paths": 20_000,
            "log_log_slope": slope, "curve": curve}


def run(out_dir: str | Path) -> dict:
    """Simulation check and backtest; writes ``hedging.json`` (aggregates only, no quotes)."""
    options, close = load_options(), load_spot()["close"]
    options = options[options["tau"] * 365.25 <= MAX_DAYS + 1]
    vols = quoted_vols(options, implied_forwards(options))
    book = build_book(options, close, vols)
    p = book.positions
    result = backtest(book, rules(book))

    def subset(keep: np.ndarray, costs: list[float]) -> dict:
        return {"n_positions": int(keep.sum()), "n_expiries": int(p.loc[keep, "expiry"].nunique()),
                "grid": summarise(p[keep], {k: v[keep] for k, v in result.items()}, costs)}

    alive = book.tau > 0
    gap_hours = book.gap.sum(axis=1)
    atm = (p["bucket"] == "atm").to_numpy()
    life = alive.sum(axis=1)[atm]
    scale = 100 / p["spot"][atm]
    theory = {}
    for h in (24, 8, 4, 1):
        each = scale * discrete_hedge_std(p["vega"][atm], p["iv"][atm], life / h)
        theory[f"{h}h"] = np.sqrt(np.mean(each**2))
    from optvol import attribution  # here because attribution itself builds on this module

    atm_std = result["gross"][atm].std(ddof=0)
    out = {
        "simulation": simulation_results(),
        "backtest": {
            "units": "percent of spot at entry, per option on 1 BTC",
            "rule": {"entry_hour_utc": ENTRY_HOUR, "days_to_expiry": [MIN_DAYS, MAX_DAYS],
                     "target_abs_delta": TARGET_DELTAS, "delta_tolerance": DELTA_TOLERANCE,
                     "max_spread_over_mid": MAX_SPREAD, "expiries_after_last_snapshot": "excluded"},
            "n_positions": len(p),
            "n_expiries": int(p["expiry"].nunique()),
            "n_entry_days": int(p["ts"].nunique()),
            "first_entry": str(p["ts"].min()), "last_expiry": str(p["expiry"].max()),
            "n_by_bucket": p["bucket"].value_counts().to_dict(),
            "mean_premium": (100 * p["mid"] / p["spot"]).mean(),
            "mean_half_spread": (100 * (p["mid"] - p["bid"]) / p["spot"]).mean(),
            "missing_data": {
                "positions_with_any_missing_snapshot": int((gap_hours > 0).sum()),
                "positions_with_over_24_missing_hours": int((gap_hours > 24).sum()),
                "pct_hours_without_snapshot": 100 * book.gap.sum() / alive.sum(),
                "pct_hours_on_last_known_vol": 100 * book.stale.sum() / alive.sum(),
            },
            "all": subset(np.ones(len(p), dtype=bool), COSTS_BPS),
            "atm": subset(atm, [0, 5]),
            "wing": subset(~atm, [0, 5]),
            "without_long_gaps": subset(gap_hours <= 24, [0, 5]),
            "std_differences_at_zero_cost": std_differences(p, result["gross"], [
                ("8h", "24h"), ("4h", "8h"), ("1h", "4h"), ("band_0.05", "4h"),
                ("24h_flat_atm_vol", "24h"), ("1h_flat_atm_vol", "1h")]),
            "atm_std_if_only_discrete_hedging_mattered": theory,
            "atm_variance_share_of_discrete_hedging": {h: (theory[h] / atm_std[h]) ** 2 for h in theory},
            "ignored_carry_1h": {side: result["carry"]["1h"][p["is_call"] == flag].mean()
                                 for side, flag in (("calls", True), ("puts", False))},
        },
        "attribution": attribution.attribution_results(book),
        "min_variance_delta": attribution.min_variance_results(options, vols, close, book),
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "hedging.json").write_text(json.dumps(out, indent=1))
    return out
