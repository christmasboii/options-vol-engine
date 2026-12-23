# Options pricing and volatility engine

Prices options three ways, fits a volatility surface to real Bitcoin option quotes, forecasts volatility, and
tests how well delta hedging works once trading costs are included. Written in Python with NumPy and SciPy; the
models are implemented here, not imported.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/christmasboii/options-vol-engine/blob/main/demo.ipynb)
Try it in the browser: the notebook prices an option, fits a smile to one real day of quotes and simulates a hedge, in about a minute.

| Question | Result |
|---|---|
| Are the prices right? | Matches 12 textbook values (Hull, Haug); put-call parity holds to rounding error; Greeks match finite differences to 1 part in 10 million |
| Does the surface predict strikes it never saw? | Yes: error of **1.1 vol points** against 7.4 for a flat volatility per expiry, on strikes hidden inside the quoted range; 3.1 against 19.1 on the outermost strikes (147 days) |
| Does the forecast beat simple methods? | For the next day, yes: QLIKE error is **56% lower** than reusing yesterday's value and 22% lower than a moving average (EWMA), over 2021 to 2026. For the next week, it does not beat the moving average reliably |
| What does hedging achieve? | Hedging every 4 hours removes **97%** of P&L variance; hedging hourly costs 67% more for a gain too small to measure here |
| What risk is left after hedging? | Roughly a third each, with wide uncertainty: realised volatility differing from implied, implied volatility changing, and hours when the price jumps |

## Volatility changes with strike

Black-Scholes assumes one volatility for every strike. Real quotes disagree: options far from the current price
trade at higher implied volatility, most strongly when expiry is near.

![Fitted smiles](figures/smile.png)

The engine fits this shape with **SVI**, five parameters per expiry. Fitting each expiry on its own leaves two kinds of
arbitrage: negative implied probabilities (butterfly), and neighbouring expiries that contradict each other (calendar).
The **arbitrage-free SVI** here refits the offending expiries together until both are gone.

| Method | Butterfly arbitrage, share of expiries | Calendar arbitrage, share of neighbouring pairs |
|---|---|---|
| SVI, each expiry on its own | 0.6% | 38% (0.2% within the quoted strikes) |
| SSVI, one formula for all expiries | none | none |
| **Arbitrage-free SVI** | none | none |

The table covers one snapshot a day for 146 days, checked on a dense grid far beyond the quoted strikes. If a refit fails, that
snapshot falls back to SSVI: never in these 146, and twice in the 438 snapshots of the test below.

**The test:** hide 30% of the strikes, fit on the rest, predict the hidden ones. Only two-sided quotes with a usable
spread are used, so the figures describe the liquid part of the market.

![Held-out strikes](figures/heldout.png)

- Removing the arbitrage costs no accuracy. On the outermost strikes it lowers the error by 0.25 vol points (95% interval 0.20 to
  0.30). Inside the range the gain is small and changes with which strikes are hidden, so treat the two as equal there.
- Beyond the quoted range it is far better than a cubic spline, 3.1 vol points against 9.8. Measured in USDT, though, SSVI has the
  lowest RMSE there (44 against 62).
- Yesterday's SVI smile predicts today's quotes with an error of 2.7 vol points, against 10.4 for yesterday's flat volatility.

## Forecasting volatility

Every model is run forward from January 2021 to November 2026 using only past data. The regressions and GARCH are
refitted monthly; the EWMA decay is fixed on data before 2021.

![Volatility forecast](figures/forecast.png)

| Model | Next day: QLIKE | Next day: RMSE, vol points | Next 7 days: QLIKE | Next 7 days: RMSE |
|---|---|---|---|---|
| Yesterday's value | 0.81 | 28.2 | 1.07 | 25.6 |
| GARCH(1,1) | 0.51 | 28.8 | 0.28 | 22.7 |
| 7-day mean | 0.48 | 25.4 | 0.29 | 20.0 |
| EWMA | 0.45 | 24.9 | 0.22 | 18.9 |
| HAR | 0.41 | 24.4 | **0.20** | **18.7** |
| **HAR + 5-minute data + weekday** | **0.35** | **24.0** | 0.21 | 19.5 |

HAR regresses tomorrow's volatility on the last day, week and month. The last row measures past volatility from
5-minute prices, which is less noisy, and allows for quieter weekends (the 7-day version also adds the EWMA). It was picked from
25 candidates using 2019 and 2020 only, then run on the test period once.

- **Next day:** it has the lowest QLIKE in every year. In vol points the gain over HAR is not significant (p = 0.21), and
  on squared variance error, which a few extreme days dominate, HAR and EWMA score better (1.65 and 1.71 against 1.88, in 10⁻⁶).
- **Next 7 days:** the extra data did not help. It is no better than plain HAR on QLIKE and worse in vol points, so
  plain HAR is the one to use.
- **All the regressions forecast too high in vol points:** by 6 to 9 on average, and GARCH by 14.

QLIKE is the standard loss for variance forecasts. It punishes under-forecasting hard, which is why it separates the
models more than RMSE does.

**Option prices may know more.** On the 141 days that also have option quotes, the market's implied volatility gave the best
seven-day forecast (QLIKE 0.23), then EWMA (0.25), HAR (0.30) and the new model (0.36). That is only about 20 separate weeks, so it is a hint,
not a finding.

## Hedging with trading costs

Sell an option at mid, hold spot Bitcoin against its delta, and settle at expiry: 993 positions, May to October 2023.

![Hedging](figures/hedging.png)

| Hedge | P&L std, % of spot | Variance removed (95% interval) | Cost at 5 bps, % of spot |
|---|---|---|---|
| None | 3.93 | | |
| Every 24 hours | 1.21 | 91% (84 to 94) | 0.08 |
| Every 8 hours | 0.82 | 96% (89 to 98) | 0.11 |
| Every 4 hours | 0.68 | 97% (92 to 98) | 0.14 |
| Every hour | 0.63 | 97% (93 to 99) | 0.23 |
| When delta moves 0.05 | 0.69 | 97% (92 to 98) | 0.12 |

Standard deviations and variance removed are before costs; the chart shows them after 5 bps. On simulated prices with known volatility, the same code reproduces
the theoretical error to about 1% at 256 hedges.

### Where the remaining risk comes from

On real quotes, the at-the-money error with hourly hedging is about five times what the gaps between hedges alone would
cause. Every hour of every position is repriced step by step to see what the rest is, as a trading desk's "P&L explain" does.

![Risk attribution](figures/attribution.png)

- **Hedging hourly**, the risk left splits roughly into thirds: 37%, 37% and 33%, less 7% from small offsetting terms. The
  intervals are wide.
- **"Price jumps" means everything that happened in 26 extreme hours**, including the jump in implied volatility. Without that
  category, realised against implied volatility takes 53% and implied-volatility changes 46%.
- **Hedging daily**, the largest part is simply that the hedge is out of date.
- **The split depends on how options are marked.** With volatility held at its entry level, there is no implied-volatility term and
  realised against implied volatility rises to 63%.

### Smarter hedges did not help

Implied volatility tends to move with the price, so the textbook delta is not the lowest-risk hedge in theory. Two corrections were
fixed in advance and tested on one-day hedges over 106 days (1,747 option-days):

| Correction | Change in squared error | 95% interval |
|---|---|---|
| Hull-White (2017) regression | 2% better | 21% worse to 18% better |
| Moving the smile with the price | 4% worse | 10% worse to 6% better |

Neither differs measurably from no change, and nor do they on positions held to expiry. For strikes above the forward, moving the
smile was worse by 17% (1% to 23%).

Using one at-the-money volatility for every delta hedges as well as using the full smile (0.61 against 0.63, a
difference too small to measure). A better surface gives better prices here, not better hedges.

**This is not a trading result.** After costs of 5 bps, average P&L cannot be told apart from zero, and the 993
positions share only 21 expiry dates.

## Run it

```bash
pip install -e ".[dev]"
pytest -q -n 4                       # no download needed; data tests skip themselves

optvol price --help                  # Black-Scholes, binomial tree or Monte Carlo, with Greeks
optvol iv --help                     # implied volatility from a price

optvol download                      # about 110 MB from Binance's public archive, checksums verified
optvol run all                       # rewrites results/, about 2 minutes on 4 cores
optvol figures                       # redraws figures/ from results/
```

| File | What it does |
|---|---|
| `black.py` | Black-Scholes and Black-76 prices, Greeks, implied volatility |
| `tree.py`, `mc.py` | Binomial tree (American exercise); Monte Carlo with antithetic paths and control variates |
| `surface.py` | Implied forwards, SVI, SSVI, hidden-strike test, arbitrage checks |
| `forecast.py` | Realised variance, EWMA, GARCH, HAR, walk-forward test |
| `hedging.py` | Hedging simulation and the test on real quotes |
| `attribution.py` | Splits hedged P&L by cause; tests the smarter hedges |
| `data.py` | Download, checksum and cleaning |

## Limits

- **One market, five months of options.** Quotes run from 18 May to 23 October 2023, with nothing between 7 and 19 September or on
  25 September. With only 21 expiry dates, small differences between hedging rules cannot be detected.
- **Missing hours in the hedging test.** 13.6% of hedge hours reuse the last known implied volatility.
- **Settlement is approximate.** The 08:00 UTC spot price stands in for the exchange's settlement index.
- **Ignored in hedging P&L:** interest on the hedge, margin and the exchange's option fees.
- **One filter saw all the data.** The limit on how wide a quote may be when estimating the forward was set on the whole sample; the
  other surface settings used only data before July 2023 or were fixed in advance.

## Data and licence

Market data comes from [Binance Vision](https://data.binance.vision/) under its
[dataset terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf) (CC BY-NC-SA 4.0, non-commercial). No
raw data is in this repository. The code is MIT licensed; `results/`, `figures/` and the market-data chart in
`demo.ipynb` are CC BY-NC-SA 4.0. This is a
student project with no connection to Binance, and nothing here is financial advice.
