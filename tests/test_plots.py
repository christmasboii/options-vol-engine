import json
from pathlib import Path

import pytest

from optvol import plots

RESULTS = Path(__file__).parents[1] / "results"


@pytest.fixture
def drawn(monkeypatch):
    """Figures are kept instead of being saved."""
    figures = []
    monkeypatch.setattr(plots, "_save", lambda fig, path: figures.append(fig))
    yield figures
    for fig in figures:
        plots.plt.close(fig)


def bars(ax) -> dict[str, float]:
    names = ax.yaxis.units._mapping  # category -> position, shared by both panels
    return {name: ax.patches[i].get_width() for name, i in names.items()}


def test_attribution_panels_show_the_right_hedge(drawn):
    hedging = json.loads((RESULTS / "hedging.json").read_text())
    plots.attribution_figure(hedging, None)
    for ax, rule, word in zip(drawn[0].axes, ("1h", "24h"), ("hour", "day")):
        terms = hedging["attribution"]["marked_at_current_vol"][rule]["all"]["terms"]
        assert word in ax.get_title(loc="left")
        assert bars(ax)["Hours when the price jumps"] == pytest.approx(100 * terms["jump"]["share"])
        assert bars(ax)["Implied volatility changes"] == pytest.approx(100 * terms["vega"]["share"])


def test_heldout_panels_show_the_right_test(drawn):
    surface = json.loads((RESULTS / "surface.json").read_text())
    plots.heldout_figure(surface, None)
    for ax, key in zip(drawn[0].axes, ("heldout_interpolation", "heldout_extrapolation")):
        assert bars(ax)["Arbitrage-free SVI"] == pytest.approx(
            surface[key]["methods"]["svi_joint"]["iv_rmse"])
        assert bars(ax)["One flat vol per expiry"] == pytest.approx(
            surface[key]["methods"]["flat_expiry"]["iv_rmse"])
    assert "outermost" in drawn[0].axes[1].get_title(loc="left")


def test_forecast_bars(drawn):
    forecast = json.loads((RESULTS / "forecast.json").read_text())
    plots.forecast_figure(forecast, None)
    shown = bars(drawn[0].axes[1])
    assert shown["HAR"] == pytest.approx(forecast["horizon_1d"]["models"]["har"]["qlike"])
    assert min(shown, key=shown.get).startswith("HAR + 5-minute")
