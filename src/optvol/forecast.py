"""Forecast Bitcoin's realised variance and compare every model with "same as yesterday".

Daily realised variance (RV) is the sum of squared hourly log returns over a UTC day. A forecast made at the
end of day t uses data up to and including day t; its target is the average daily RV over days t+1 .. t+h.

Missing hours: RV is scaled up by 24 / (hours observed) so models always have an input, but a target window
containing any incomplete day is dropped from both training and scoring.

Development period: up to 2020-12-31 (used to choose the EWMA decay). Test period: 2021-01-01 onwards.
GARCH and HAR are refitted at the start of every month on all earlier data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import norm

from optvol.data import load_options, load_spot
from optvol.hedging import atm_vols, quoted_vols
from optvol.surface import implied_forwards

DAYS = 365.25
TEST_START = pd.Timestamp("2021-01-01")
MODELS = ["yesterday", "mean7", "ewma", "garch", "har"]
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)


# ---------------------------------------------------------------- data and targets

def daily_variance(close: pd.Series) -> pd.DataFrame:
    """Per UTC day: ``rv``, close-to-close log return ``ret`` and ``complete`` (all 24 hourly returns seen).

    ``close`` is indexed by bar end time, so the bar stamped 00:00 belongs to the day that has just ended.
    """
    log_close = np.log(close)
    r = log_close.diff()
    r = r[close.index.to_series().diff() == HOUR]  # a return spanning a gap is not an hourly return
    r2 = (r**2).groupby((r.index - HOUR).normalize()).agg(["sum", "count"])
    last = log_close.groupby((close.index - HOUR).normalize()).last()
    days = pd.date_range(last.index[0], last.index[-1])
    r2, last = r2.reindex(days), last.reindex(days).ffill()
    rv = (r2["sum"] * 24 / r2["count"]).where(r2["count"] >= 12).ffill()
    out = pd.DataFrame({"rv": rv, "ret": last.diff(), "complete": r2["count"].eq(24)})
    return out.iloc[1:]  # the first listed day is partial


def make_target(daily: pd.DataFrame, horizon: int) -> pd.Series:
    """Average RV over the next ``horizon`` days, by forecast day; NaN if any day is incomplete."""
    return daily["rv"].where(daily["complete"]).rolling(horizon).mean().shift(-horizon)


# ---------------------------------------------------------------- models

def garch_filter(ret: np.ndarray, omega: float, alpha: float, beta: float, h0: float) -> np.ndarray:
    """One-step variances h[0..n], where h[t+1] = omega + alpha ret[t]^2 + beta h[t] and h[0] = h0."""
    shocks = np.concatenate([[h0], omega + alpha * ret**2])
    return lfilter([1.0], [1.0, -beta], shocks)


def _garch_params(x: np.ndarray) -> tuple[float, float, float]:
    """Unconstrained x -> (omega, alpha, beta) with omega > 0 and alpha + beta < 1.

    x = log long-run variance, logit of the persistence alpha + beta, logit of alpha's share of it.
    """
    persistence, share = 1 / (1 + np.exp(-np.clip(x[1:], -30, 12)))
    return np.exp(x[0]) * (1 - persistence), persistence * share, persistence * (1 - share)


def fit_garch(ret: np.ndarray) -> tuple[float, float, float]:
    """Gaussian quasi-maximum-likelihood GARCH(1,1) with zero mean. Returns (omega, alpha, beta)."""
    h0 = float(np.mean(ret**2))

    def neg_loglik(x: np.ndarray) -> float:
        h = garch_filter(ret, *_garch_params(x), h0)[:-1]
        return 0.5 * float(np.mean(np.log(h) + ret**2 / h))

    start = np.array([np.log(h0), 3.0, -2.0])  # persistence 0.95, about 12% of it from alpha
    best = minimize(neg_loglik, start, method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 2000})
    return _garch_params(best.x)


def garch_forecast(ret: np.ndarray, params: tuple[float, float, float], h0: float,
                   horizon: int) -> np.ndarray:
    """Average expected daily variance over the next ``horizon`` days, made at the end of each day."""
    omega, alpha, beta = params
    persistence = alpha + beta
    long_run = omega / (1 - persistence)
    next_day = garch_filter(ret, omega, alpha, beta, h0)[1:]
    weight = np.mean(persistence ** np.arange(horizon))  # deviations from the long-run level decay
    return long_run + weight * (next_day - long_run)


def har_features(rv: pd.Series) -> np.ndarray:
    """Columns: 1, log RV of the last day, log mean RV over 7 days and over 30 days."""
    logs = [np.log(rv.rolling(k).mean()) for k in (1, 7, 30)]
    return np.column_stack([np.ones(len(rv)), *logs])


def walk_forward(daily: pd.DataFrame, horizon: int, decay: float,
                 start: pd.Timestamp = TEST_START) -> pd.DataFrame:
    """Forecasts of every model, indexed by the day at whose end they are made.

    A refit at month start m sees data up to day m-1. A HAR training row made on day s is used only when its
    target window has ended by then, that is s + horizon <= m-1.
    """
    rv, ret = daily["rv"], daily["ret"].to_numpy()
    out = pd.DataFrame(index=daily.index, columns=MODELS, dtype=float)
    out["yesterday"] = rv
    out["mean7"] = rv.rolling(7).mean()
    out["ewma"] = rv.ewm(alpha=1 - decay, adjust=False).mean()

    x = har_features(rv)
    y = np.log(make_target(daily, horizon).to_numpy())
    usable = np.isfinite(x).all(axis=1) & np.isfinite(y)
    first = daily.index.get_loc(start - DAY)
    months = (daily.index + DAY).to_period("M")  # month of the first day being forecast
    for month in months[first:].unique():
        rows = np.flatnonzero(months == month)
        n_known = rows[0] + 1  # days observed when the month's first forecast is made
        params = fit_garch(ret[:n_known])
        h0 = float(np.mean(ret[:n_known] ** 2))
        out.iloc[rows, 3] = garch_forecast(ret[: rows[-1] + 1], params, h0, horizon)[rows]

        train = np.flatnonzero(usable[: max(n_known - horizon, 0)])
        coef, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
        resid_var = np.sum((y[train] - x[train] @ coef) ** 2) / (len(train) - x.shape[1])
        # E[exp(Z)] = exp(mean + var/2) for normal Z; without the second term the forecast is the median
        out.iloc[rows, 4] = np.exp(x[rows] @ coef + resid_var / 2)
    return out.loc[start - DAY:]


# ---------------------------------------------------------------- scoring

def qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """QLIKE loss on variances: zero when exact, and its expectation is smallest at the true mean variance."""
    ratio = actual / forecast
    return ratio - np.log(ratio) - 1


def vol_points(daily_var: np.ndarray) -> np.ndarray:
    """Daily variance -> annualised volatility in percentage points."""
    return 100 * np.sqrt(DAYS * daily_var)


def choose_decay(daily: pd.DataFrame, horizon: int, end: pd.Timestamp = TEST_START) -> float:
    """EWMA decay with the lowest QLIKE when every target ends before ``end``."""
    dev = daily.loc[: end - DAY]
    target = make_target(dev, horizon).iloc[30:]
    grid = np.round(np.arange(0.50, 0.99, 0.02), 2)
    losses = [qlike(target, dev["rv"].ewm(alpha=1 - g, adjust=False).mean().iloc[30:]).mean() for g in grid]
    return float(grid[int(np.argmin(losses))])


def diebold_mariano(base_loss: np.ndarray, model_loss: np.ndarray, horizon: int) -> dict[str, float]:
    """Test of equal expected loss. A positive statistic means the model beats the baseline.

    Newey-West variance; at least 2 x horizon lags because overlapping targets make losses autocorrelated.
    """
    d = np.asarray(base_loss) - np.asarray(model_loss)
    n = len(d)
    lags = max(int(4 * (n / 100) ** (2 / 9)), 2 * horizon)
    e = d - d.mean()
    long_run = e @ e / n
    for k in range(1, lags + 1):
        long_run += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    t = d.mean() / np.sqrt(long_run / n)
    return {"t": float(t), "p": float(2 * norm.sf(abs(t))), "lags": lags}


def score(actual: pd.Series, forecasts: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Average losses of each column of ``forecasts``."""
    table = {}
    for name, f in forecasts.items():
        vol_err = vol_points(f) - vol_points(actual)
        table[name] = {
            "qlike": float(qlike(actual, f).mean()),
            "rmse_vol_points": float(np.sqrt((vol_err**2).mean())),
            "bias_vol_points": float(vol_err.mean()),
            "mse_variance_x1e6": float(((f - actual) ** 2).mean() * 1e6),
        }
    return table


def evaluate(daily: pd.DataFrame, horizon: int) -> tuple[dict, pd.DataFrame]:
    """Walk forward over the test period; returns the summary and the forecasts with their target."""
    decay = choose_decay(daily, horizon)
    f = walk_forward(daily, horizon, decay)
    f["actual"] = make_target(daily, horizon)
    scored = f.dropna()
    actual, preds = scored["actual"], scored[MODELS]
    loss = preds.apply(lambda col: qlike(actual, col))
    sq_err = preds.apply(lambda col: (vol_points(col) - vol_points(actual)) ** 2)
    table = score(actual, preds)
    for m in MODELS:
        reduction = 1 - loss[m].mean() / loss["yesterday"].mean()
        table[m]["qlike_reduction_vs_yesterday_pct"] = float(100 * reduction)
        if m != "yesterday":
            table[m]["dm_qlike_vs_yesterday"] = diebold_mariano(loss["yesterday"], loss[m], horizon)
            table[m]["dm_vol_sq_error_vs_yesterday"] = diebold_mariano(
                sq_err["yesterday"], sq_err[m], horizon)
        if m != "har":
            table[m]["dm_qlike_har_vs_this"] = diebold_mariano(loss[m], loss["har"], horizon)
    first_target_day = scored.index + DAY
    summary = {
        "n_forecasts": len(scored),
        "n_non_overlapping": len(scored) // horizon,
        "n_dropped_incomplete": int(f["actual"].iloc[:-horizon].isna().sum()),
        "first_target_day": str(first_target_day[0].date()),
        "last_target_day": str((scored.index[-1] + horizon * DAY).date()),
        "ewma_decay_chosen_on_development": decay,
        "models": table,
        "by_year": {str(y): {"n": len(g), "models": score(g["actual"], g[MODELS])}
                    for y, g in scored.groupby(first_target_day.year)},
    }
    return summary, f


def implied_variance(options: pd.DataFrame, horizon: int) -> pd.Series:
    """At-the-money implied daily variance over the next ``horizon`` days, indexed by the day just ended.

    Total variance is interpolated linearly between the two expiries either side of the horizon at 00:00 UTC.
    """
    q = options[(options["ts"].dt.hour == 0) & (options["tau"] * DAYS < 60)]
    atm = atm_vols(quoted_vols(q, implied_forwards(q)))
    out = {}
    for ts, g in atm.groupby("ts"):
        days = g["tau"].to_numpy() * DAYS
        if days.min() <= horizon <= days.max():
            order = np.argsort(days)
            total = (g["iv"] ** 2 * g["tau"]).to_numpy()
            out[ts - DAY] = np.interp(horizon, days[order], total[order]) / horizon
    return pd.Series(out, dtype=float)


def compare_with_implied(forecasts: pd.DataFrame, implied: pd.Series, horizon: int) -> dict:
    """Score the models and implied vol on the days when both exist."""
    both = forecasts.assign(implied=implied).dropna()
    return {"n_forecasts": len(both), "n_non_overlapping": len(both) // horizon,
            "first_day": str(both.index[0].date()), "last_day": str(both.index[-1].date()),
            "models": score(both["actual"], both.drop(columns="actual"))}


def run(out_dir: str | Path) -> dict:
    """Evaluate both horizons and write ``forecast.json``."""
    daily = daily_variance(load_spot()["close"])
    out = {"n_days": len(daily), "n_incomplete_days": int((~daily["complete"]).sum()),
           "test_start": str(TEST_START.date())}
    for horizon in (1, 7):
        summary, f = evaluate(daily, horizon)
        out[f"horizon_{horizon}d"] = summary
        if horizon == 7:
            out["implied_vol_comparison_7d"] = compare_with_implied(f, implied_variance(load_options(), 7), 7)
        else:
            scored = f.dropna()
            monthly = scored.groupby((scored.index + DAY).to_period("M"))[["actual", "har"]].mean()
            out["monthly_vol_points_1d"] = {
                "month": [str(m) for m in monthly.index],
                "realised": vol_points(monthly["actual"]).round(3).tolist(),
                "har": vol_points(monthly["har"]).round(3).tolist(),
            }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "forecast.json").write_text(json.dumps(out, indent=1))
    return out
