# Options and volatility engine

Read this before starting work. `DESIGN.md` has the module contracts.

- Never commit raw or derived per-contract market data. `data/` is git-ignored.
- Every number in README.md must come from a file in `results/`, produced by `optvol run`.
- Fast tests: `pytest -q -n 4`. Tests marked `data` skip themselves when the dataset is absent.

## Lessons

- **The hour label is the start of the hour, but the snapshot is taken at the end.** Matching the parity-implied forward to spot closes gave 3 bps at the end of the hour and 14 bps an hour either side. `data.py` sets `ts = date + hour + 1h`; using the label directly would leak an hour of future prices.
- **`best_buy_iv` is empty in the whole archive, `best_ask_price` uses 1e8 for "no ask", and rows continue past expiry.** Bid and ask vols are computed from prices instead, and `clean_options` drops the rest.
- **Spot is not the forward.** The parity-implied forward runs about 5% a year above spot, so vols computed off spot make calls and puts at the same strike disagree. Always use the implied forward.
- **Unfiltered put-call pairs gave forwards up to 60% away from spot**, because deep in-the-money quotes are very wide. `implied_forwards` drops pairs wider than 5% of strike.
- **A butterfly check on a coarse grid missed violations for short expiries** (3.7% of slices were left). The grid is now spaced geometrically around the quoted strikes.
- **American puts looked 0.009 off the Longstaff-Schwartz table** until the tree was given the same 50 exercise dates a year. Match the contract before blaming the code.
- **A Newton step landing exactly on the bracket edge was rejected**, so converged implied vols fell back to slow bisection. The bracket test is inclusive.
- **A synthetic hedging test silently dropped its last expiry**, which had no snapshot at settlement. Assert the number of positions, not only the P&L.
- **The first look-ahead test cut the data mid-month, so it missed leaks at the monthly refit.** Cut on the refit day itself.
- **Nine of 20 deliberately planted bugs passed the first test suite** (dropped costs, an hour's time shift, a weakened baseline). Check that tests fail when the code is broken, not only that they pass.
- **The first README left out a result that went against HAR** (implied vol and EWMA beat it on the option sample). Report every comparison that is in `results/`.
- **A second set of 32 planted bugs still found untested statistics code** (Diebold-Mariano lags, day bootstrap, stability and calendar checks). Code that produces a reported p-value or interval needs a hand-checked test as much as the pricing does.
- **The README once said the leftover hedging risk came "from volatility changing and prices jumping" without measuring it.** Attribution showed realised against implied volatility matters just as much. Do not state a cause that has not been measured.
- **A jump bucket can hide a quote overshoot whose reversal lands in another bucket.** On 17 August 2023 the implied forward printed 2% below spot and rebounded; the rebound is booked under carry.
- **Removing "week" from the forecast features also removed "weekday"**, through a prefix match. Match feature names exactly.
- **NumPy's BLAS threads slow parallel tests down**; set `OPENBLAS_NUM_THREADS=1` when running `pytest -n`.
- **Parallel tests could read a half-written parquet cache** on the first run after a download. Caches are written under a private name and renamed.
- **Penalty grids that are too coarse hide arbitrage between their points.** 60 points a side sent 14 to 21% of snapshots to the fallback; 130 sent almost none. Always check on a different, finer grid than the one used to fit.
