"""README figures, drawn only from the files in ``results/`` (no market data needed)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from optvol.surface import SVISlice

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
CREDIT = "Data: Binance Vision (CC BY-NC-SA 4.0). Figure under the same licence."

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, path: Path) -> None:
    fig.text(0.01, 0.005, CREDIT, fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def smile_figure(surface: dict, path: Path) -> None:
    """Fitted smiles of one snapshot, each drawn over the strikes that were quoted."""
    example = surface["example"]
    slices = [s for s in example["svi"] if s["tau"] * 365.25 > 5]
    picks = [slices[i] for i in np.linspace(0, len(slices) - 1, 4).round().astype(int)]
    ramp = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # light to dark = near to far expiry
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for s, colour in zip(picks, ramp):
        fit = SVISlice(*(s[p] for p in ("a", "b", "rho", "m", "sigma", "tau")))
        k = np.linspace(s["k_min"], s["k_max"], 200)
        ax.plot(100 * np.exp(k), 100 * fit.vol(k), color=colour, label=f"{s['tau'] * 365.25:.0f} days")
    ax.set(xlabel="Strike, % of forward", ylabel="Implied volatility, %",
           title=f"Volatility changes with strike: fitted smiles, {example['ts'][:10]}")
    ax.legend(title="Time to expiry")
    _save(fig, path)


def heldout_figure(surface: dict, path: Path) -> None:
    names = {"flat_expiry": "One flat vol per expiry", "quadratic": "Quadratic smile", "linear": "Linear interpolation",
             "ssvi": "SSVI (one surface)", "spline": "Cubic spline", "svi": "SVI, each expiry alone",
             "svi_joint": "Arbitrage-free SVI"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), sharey=True)
    for ax, key, title in ((axes[0], "heldout_interpolation", "Hidden strikes inside the range"),
                           (axes[1], "heldout_extrapolation", "Hidden outermost strikes")):
        rows = [surface[key]["methods"][m] for m in names]
        value = np.array([r["iv_rmse"] for r in rows])
        ci = np.array([r["iv_rmse_ci95"] for r in rows]).T
        ax.barh(list(names.values()), value, height=0.62, color=[BLUE if m == "svi_joint" else GREY for m in names],
                xerr=[value - ci[0], ci[1] - value], ecolor=MUTED, error_kw={"lw": 1})
        for y, v in enumerate(value):
            ax.text(max(v, ci[1][y]) + value.max() * 0.02, y, f"{v:.1f}", va="center", color=INK)
        ax.set(title=title, xlabel="Error, vol points (RMSE; line = 95% interval)", xlim=(0, value.max() * 1.15))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    _save(fig, path)


def forecast_figure(forecast: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9), width_ratios=[1.7, 1])
    m = forecast["monthly_vol_points_1d"]
    x = np.array(m["month"], dtype="datetime64[M]")
    left.plot(x, m["realised"], color=GREY, label="Realised")
    left.plot(x, m["chosen"], color=BLUE, label="Best model, forecast the day before")
    left.set(title="Bitcoin volatility, monthly average", ylabel="Annualised volatility, %", ylim=(0, None))
    left.legend()
    names = {"yesterday": "Yesterday's value", "garch": "GARCH(1,1)", "mean7": "7-day mean", "ewma": "EWMA", "har": "HAR",
             "chosen": "HAR + 5-minute\n+ weekday"}
    value = [forecast["horizon_1d"]["models"][k]["qlike"] for k in names]
    right.barh(list(names.values()), value, height=0.62, color=[BLUE if k == "chosen" else GREY for k in names])
    for y, v in enumerate(value):
        right.text(v + 0.01, y, f"{v:.2f}", va="center")
    right.set(title="Next-day forecast error", xlabel="QLIKE loss (lower is better)", xlim=(0, max(value) * 1.15))
    right.grid(axis="y", visible=False)
    right.tick_params(axis="y", length=0)
    _save(fig, path)


def hedging_figure(hedging: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    curve = hedging["simulation"]["curve"]
    n = [c["n_hedges"] for c in curve]
    left.loglog(n, [c["theory"] for c in curve], color=GREY, label="Theory")
    left.loglog(n, [c["std"] for c in curve], "o", ms=8, color=BLUE, label="Simulated")
    left.set(title="Known volatility: error falls as 1/√N", xlabel="Number of hedges, N",
             ylabel="Hedging error, % of spot (std)")
    left.set_xticks(n, [str(v) for v in n])
    left.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    left.minorticks_off()
    left.legend()
    grid = hedging["backtest"]["all"]["grid"]
    offsets = {"24h": (8, 4), "8h": (8, 4), "4h": (8, 4), "1h": (-10, 10), "band_0.05": (-34, -17)}
    for rule, offset in offsets.items():
        p = grid[rule]["5bps"]
        band = rule.startswith("band")
        right.plot(p["mean_cost"], p["std"], "D" if band else "o", ms=8, color=ORANGE if band else BLUE)
        label = "when delta moves 0.05" if band else f"every {rule}"
        right.annotate(label, (p["mean_cost"], p["std"]), offset, textcoords="offset points")
    right.set(title="Real quotes: smaller error costs more", xlabel="Trading cost at 5 bps, % of spot",
              ylabel="P&L after costs, % of spot (std)", ylim=(0, 1.4), xlim=(0.05, 0.26))
    _save(fig, path)


def attribution_figure(hedging: dict, path: Path) -> None:
    """Shares of hedged P&L variance, hourly and daily hedging, with 95% intervals."""
    terms = hedging["attribution"]["marked_at_current_vol"]
    names = {"stale_delta": "Hedge out of date", "jump": "Hours when the price jumps", "vega": "Implied volatility changes",
             "gamma_theta": "Realised vs implied volatility"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True, sharex=True)
    for ax, rule, title in ((axes[0], "1h", "Hedged every hour"), (axes[1], "24h", "Hedged once a day")):
        rows = [terms[rule]["all"]["terms"][t] for t in names]
        share = 100 * np.array([r["share"] for r in rows])
        ci = 100 * np.array([r["ci"] for r in rows]).T
        ax.barh(list(names.values()), share, height=0.62, color=BLUE,
                xerr=[share - ci[0], ci[1] - share], ecolor=MUTED, error_kw={"lw": 1})
        for y, v in enumerate(share):
            ax.text(max(v, ci[1][y]) + 2, y, f"{v:.0f}%", va="center")
        ax.set(title=title, xlabel="Share of P&L variance, % (line = 95% interval)", xlim=(0, 95))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    _save(fig, path)


def make_all(results_dir, figures_dir) -> None:
    results, figures = Path(results_dir), Path(figures_dir)
    figures.mkdir(parents=True, exist_ok=True)
    surface, forecast, hedging = (json.loads((results / f"{n}.json").read_text())
                                  for n in ("surface", "forecast", "hedging"))
    smile_figure(surface, figures / "smile.png")
    heldout_figure(surface, figures / "heldout.png")
    forecast_figure(forecast, figures / "forecast.png")
    hedging_figure(hedging, figures / "hedging.png")
    attribution_figure(hedging, figures / "attribution.png")
