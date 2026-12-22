import numpy as np
import pytest

from optvol import black, tree

K = np.linspace(70, 140, 15)


@pytest.mark.parametrize("is_call", [True, False])
def test_converges_to_black_scholes_at_first_order(is_call):
    exact = black.bs_price(100, K, 0.75, 0.35, is_call, 0.05, 0.03)
    prices = [tree.binomial_price(100, K, 0.75, 0.35, is_call, 0.05, 0.03, n) for n in (100, 1600)]
    error = [np.abs(p - exact).max() for p in prices]
    assert error[1] < 3e-3
    assert 8 < error[0] / error[1] < 32  # 16 times the steps, about 16 times less error


def test_american_put_published_value():
    # Hull, binomial trees chapter: 5 steps give 4.49, 500 steps give 4.283
    price = [tree.binomial_price(50, 50, 5 / 12, 0.4, False, 0.1, steps=n, american=True) for n in (5, 500)]
    assert price == pytest.approx([4.49, 4.283], abs=0.005)


def test_american_premium():
    args = (100, K, 1.0, 0.3)
    eu, am = (tree.binomial_price(*args, False, 0.06, american=a) for a in (False, True))
    assert np.all(am >= eu) and am[-1] > eu[-1] + 0.5  # early exercise matters for in-the-money puts
    assert np.all(am >= np.maximum(K - 100, 0))
    eu, am = (tree.binomial_price(*args, True, 0.06, american=a) for a in (False, True))
    np.testing.assert_allclose(am, eu, rtol=1e-12)  # no dividends: never exercise a call early
    eu, am = (tree.binomial_price(*args, True, 0.02, 0.10, american=a) for a in (False, True))
    assert am[0] > eu[0] + 0.5  # with a high dividend yield it is worth exercising


def test_bermudan_lies_between_european_and_american():
    kw = dict(S=100, K=110, tau=1.0, sigma=0.3, is_call=False, r=0.06, steps=400)
    european, american = (tree.binomial_price(**kw, american=a) for a in (False, True))
    assert european < tree.binomial_price(**kw, american=True, exercise_every=40) < american


def test_arbitrage_in_the_tree_gives_nan():
    # drift 0.5 * dt is larger than one up move when vol is 1% and there are few steps
    p = tree.binomial_price(100, 100, 1.0, [0.01, 0.3], True, 0.5, steps=10)
    assert np.isnan(p[0]) and np.isfinite(p[1])
    assert np.isfinite(tree.binomial_price(100, 100, 1.0, 0.01, True, 0.5, steps=5000))


def test_edge_cases_and_shapes():
    assert tree.binomial_price(100, [90, 110], 0.0, 0.3, True) == pytest.approx([10, 0])
    assert np.isnan(tree.binomial_price(-100, 100, 1.0, 0.3, True))
    assert np.isscalar(tree.binomial_price(100, 100, 1.0, 0.3, True))
    assert tree.binomial_price(100, K, np.array([[0.5], [1.0]]), 0.3, True).shape == (2, K.size)
    with pytest.raises(ValueError):
        tree.binomial_price(100, 100, 1.0, 0.3, True, steps=1)


def test_european_tree_greeks_close_to_black_scholes():
    args = (100, K, 1.0, 0.3, False, 0.05, 0.02)
    exact, ours = black.bs_greeks(*args), tree.binomial_greeks(*args, steps=1000)
    for name, tol in {"delta": 1e-3, "gamma": 1e-4, "theta": 0.02, "vega": 0.3, "rho": 0.3}.items():
        np.testing.assert_allclose(ours[name], exact[name], atol=tol, err_msg=name)
