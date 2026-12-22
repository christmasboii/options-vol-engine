import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from optvol import black
from optvol.cli import main

HULL = ["--spot", "42", "--strike", "40", "--tau", "0.5", "--rate", "0.1", "--type", "call"]


def _table(text):
    return {name: float(x) for name, x in (line.split() for line in text.splitlines())}


@pytest.mark.parametrize("model", ["bs", "tree", "mc"])
def test_price_models_agree(model, capsys):
    assert main(["price", *HULL, "--vol", "0.2", "--model", model]) == 0
    out = _table(capsys.readouterr().out)
    assert out["price"] == pytest.approx(4.76, abs=0.01)
    assert ("stderr" in out) if model == "mc" else out["delta"] == pytest.approx(0.7791, abs=1e-3)


@pytest.mark.parametrize("model", ["black", "bs", "tree", "mc"])
def test_forward_is_priced_the_same_by_every_model(model, capsys):
    args = ["--forward", "27000", "--strike", "30000", "--days", "30",
            "--vol", "0.5", "--type", "put", "--rate", "0.05"]
    assert main(["price", *args, "--model", model]) == 0
    tau = 30 / 365.25
    exact = black.bs_price(27000, 30000, tau, 0.5, False, 0.05, 0.05)
    assert _table(capsys.readouterr().out)["price"] == pytest.approx(exact, rel=1e-3)


def test_iv(capsys):
    assert main(["iv", *HULL, "--price", "4.759422"]) == 0
    assert float(capsys.readouterr().out) == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize("argv, message", [
    (["iv", *HULL, "--price", "1"], "no-arbitrage"),
    (["price", *HULL, "--vol", "0.2", "--american"], "--model tree"),
    (["price", *HULL, "--vol", "0.2", "--model", "black"], "--forward"),
    (["price", *HULL, "--vol", "0.001", "--model", "tree", "--steps", "5"], "steps"),
    (["price", *HULL, "--vol", "0.2", "--model", "mc", "--paths", "7"], "even"),
])
def test_bad_requests_exit_1_with_a_message(argv, message, capsys):
    assert main(argv) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    [], ["price"], ["run", "nonsense"], ["price", *HULL, "--vol", "-0.2"], ["price", *HULL, "--vol", "nan"],
    ["price", *HULL, "--vol", "abc"], ["price", *HULL, "--vol", "0.2", "--forward", "42"]])
def test_usage_errors_exit_2(argv):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2


def test_run_all_calls_every_stage_in_order(monkeypatch):
    calls = []
    for name in ("validate", "surface", "forecast", "hedging"):
        stage = SimpleNamespace(run=lambda out, name=name: calls.append((name, out)))
        monkeypatch.setitem(sys.modules, f"optvol.{name}", stage)
    assert main(["run"]) == 0
    assert calls == [(name, Path("results")) for name in ("validate", "surface", "forecast", "hedging")]


def test_missing_dataset_is_a_message_not_a_traceback(monkeypatch, capsys):
    def run(out):
        raise FileNotFoundError("dataset not found; run `optvol download` first")

    monkeypatch.setitem(sys.modules, "optvol.surface", SimpleNamespace(run=run))
    assert main(["run", "surface"]) == 1
    assert "optvol download" in capsys.readouterr().err


@pytest.mark.parametrize("model", ["bs", "tree", "mc"])
def test_overflowing_inputs_are_an_error_not_a_price(model, capsys):
    args = "price --spot 100 --strike 100 --days 365 --vol 0.5 --type call --rate 1e5 --model".split()
    assert main([*args, model]) == 1
    assert "price  " not in capsys.readouterr().out
