import numpy as np
import pytest

from optvol import black, mc
from optvol.validate import asian_two_fixings

MARKET = dict(tau=1.0, sigma=0.4, r=0.05, q=0.02)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("K", [80, 100, 130])
@pytest.mark.parametrize("antithetic, control", [(False, False), (True, False), (False, True), (True, True)])
def test_european_within_four_standard_errors(is_call, K, antithetic, control):
    result = mc.mc_european(100, K, is_call=is_call, **MARKET, antithetic=antithetic, control=control)
    exact = black.bs_price(100, K, is_call=is_call, **MARKET)
    assert abs(result.price - exact) < 4 * result.stderr
    assert result.stderr < 0.02 * exact


@pytest.mark.parametrize("fn, true", [
    (mc.mc_european, black.bs_price(100, 105, 1.0, 0.3, True, 0.05)),
    (lambda *a, **k: mc.mc_asian(*a, n_fixings=2, **k), asian_two_fixings(100, 105, 1.0, 0.3, 0.05))])
def test_reported_stderr_is_the_real_spread_across_seeds(fn, true):
    runs = np.array([fn(100, 105, 1.0, 0.3, True, 0.05, n_paths=4000, seed=s)[:2] for s in range(400)])
    z = (runs[:, 0] - true) / runs[:, 1]
    assert abs(z.mean()) < 0.2 and 0.88 < z.std() < 1.12  # 4 and 3.4 standard errors of these statistics


def test_seed_reproduces_and_path_count():
    a, b, c = (mc.mc_asian(100, 100, 1.0, 0.3, True, n_paths=2000, seed=s) for s in (7, 7, 8))
    assert a == b and a.price != c.price and a.n_paths == 2000


def test_variance_reduction_helps():
    def stderr(fn, **kw):
        return fn(100, 100, 1.0, 0.3, True, 0.05, n_paths=50_000, **kw).stderr

    for fn in (mc.mc_european, mc.mc_asian):
        assert stderr(fn) < stderr(fn, control=False) < stderr(fn, control=False, antithetic=False)
    assert stderr(mc.mc_asian) < 0.1 * stderr(mc.mc_asian, control=False, antithetic=False)


def test_asian_limits():
    args = (100, 95, 1.0, 0.3, True, 0.05)
    # one fixing at expiry is a European option
    assert mc.geometric_asian_price(*args, n_fixings=1) == pytest.approx(black.bs_price(*args), rel=1e-12)
    # arithmetic mean >= geometric mean, and averaging removes volatility
    asian = mc.mc_asian(*args)
    assert mc.geometric_asian_price(*args) < asian.price < black.bs_price(*args)


def test_geometric_closed_form_matches_simulation():
    rng = np.random.default_rng(1)
    dt, n = 0.25, 4
    z = rng.standard_normal((200_000, n))
    path = 100 * np.exp(np.cumsum((0.03 - 0.045) * dt + 0.3 * np.sqrt(dt) * z, axis=1))
    payoff = np.exp(-0.05) * np.maximum(105 - path.prod(axis=1) ** (1 / n), 0)
    exact = mc.geometric_asian_price(100, 105, 1.0, 0.3, False, 0.05, 0.02, n_fixings=n)
    assert abs(payoff.mean() - exact) < 4 * payoff.std() / np.sqrt(payoff.size)


def test_zero_vol_is_exact_and_bad_inputs_raise():
    result = mc.mc_european(100, 90, 1.0, 0.0, True, 0.05, n_paths=100)
    assert result.price == pytest.approx(100 - 90 * np.exp(-0.05))
    assert result.stderr == pytest.approx(0, abs=1e-12)
    for bad in (dict(n_paths=101), dict(n_paths=2)):
        with pytest.raises(ValueError):
            mc.mc_european(100, 90, 1.0, 0.2, True, **bad)
    with pytest.raises(ValueError):
        mc.mc_asian(-100, 90, 1.0, 0.2, True)
