# Module contracts

Quotes are USDT prices of European, cash-settled BTC options. All pricing is on the forward F (Black-76);
`df` is the discount factor. Options are quoted in USDT and treated as undiscounted (df = 1) on market data,
with carry captured by the parity-implied forward. Times are in years (365.25 days). Vols are annualised decimals.
All functions are vectorised with NumPy broadcasting; invalid inputs give NaN rather than a wrong number.

## black.py
- `price(F, K, tau, sigma, is_call, df=1.0)`; `bs_price(S, K, tau, sigma, is_call, r=0, q=0)`
- `greeks(F, K, tau, sigma, is_call, df=1.0) -> dict` with delta (dV/dF), gamma, vega (per 1.00 vol), theta (per year, F and df held), vanna, volga
- `bs_greeks(S, K, tau, sigma, is_call, r=0, q=0) -> dict` with spot delta, gamma, vega, theta (full, per year), rho
- `implied_vol(price, F, K, tau, is_call, df=1.0)`: bracketed and vectorised; NaN outside no-arbitrage bounds

## tree.py
- `binomial_price(S, K, tau, sigma, is_call, r=0, q=0, steps=500, american=False)`, `binomial_greeks(...)`

## mc.py
- `mc_european(...)`, `mc_asian(...) -> MCResult(price, stderr, n_paths)`; seeded, antithetic, control variates

## surface.py
- `implied_forwards(quotes)`: per (ts, expiry) forward from put-call parity at the tightest near-money strikes
- `otm_vols(quotes, forwards)`: out-of-the-money mid/bid/ask implied vols, with k = ln(K/F), w = iv^2 tau, vega
- `SVISlice` (raw SVI: a, b, rho, m, sigma) with `.fit`, `.total_variance(k)`, `.vol(k)`, `.butterfly_g(k)`
- `SSVISurface`: one arbitrage-aware surface across expiries
- `repair(...)` / `svi_joint`: refits crossing SVI slices together until butterfly and calendar arbitrage are gone
- `heldout_test(...)`: strikes left out of the fit, against flat vol AND against interpolation
- `run(out_dir)`: writes `results/surface.json`

## forecast.py
- daily realised variance from hourly spot; models: yesterday's value, trailing mean, EWMA, GARCH(1,1), HAR,
  and one extended HAR per horizon chosen on 2019-2020 only (`chosen`)
- walk-forward only; `run(out_dir)`: writes `results/forecast.json`

## hedging.py
- `simulate_gbm_hedge(...)`: hedging error under known vol, checked against theory
- `backtest(...)`: delta hedge on real quotes with trading costs; `run(out_dir)`: writes `results/hedging.json`

## attribution.py
- `attribute(book, hold, ...)`: hedged P&L split into gamma/theta, stale delta, vega, vanna, volga, jump, carry, residual;
  rows add up to the ledger P&L
- minimum-variance deltas (Hull-White regression, sticky moneyness), fitted walk-forward; results go into `hedging.json`

## cli.py / plots.py
- `optvol download | price | iv | run | figures`
