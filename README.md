# Fat Tails and VaR: Why the Gaussian Underestimates Risk

The Gaussian VaR assumes daily returns follow a bell curve. This project measures how far that assumption is from reality, using 20 years of daily returns for 17 equity indices on five continents (December 2006 to December 2026, 84,872 index-days).

Two pieces:
- **The Hill estimator** measures how fat each index's left tail is.
- **Five rolling one-day VaR models** are backtested out of sample on the same days: the Gaussian, the Gaussian with RiskMetrics volatility, historical simulation, and two extreme-value (Hill) models. The backtests count violations at 95% to 99.9% and apply the Kupiec, Christoffersen and Basel traffic-light tests.

All numbers come from `outputs/metrics.json`.

![Python](https://img.shields.io/badge/python-3670A0?style=flat-square&logo=python&logoColor=ffdd54)
![JavaScript](https://img.shields.io/badge/javascript-%23323330.svg?style=flat-square&logo=javascript&logoColor=%23F7DF1E)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=flat-square&logo=plotly&logoColor=white)

![Violations by level](outputs/05_violations_by_level.png)

**What the numbers show:**
- **Every tail is fat.** The Hill tail index of daily losses runs from 2.39 (S&P/TSX) to 3.26 (Nasdaq), with a median of 2.89. A Gaussian's tail index is infinite.
  - All 17 indices have an index below 4, with the whole 95% interval below 4. Below 4, the fourth moment does not exist, so kurtosis is not a stable quantity.
  - The Student-t fitted by maximum likelihood tells the same story: 2.4 to 3.7 degrees of freedom.
- **"Impossible" days happen.** Pooling all indices:
  - 159 days fell more than 5 standard deviations; a Gaussian expects 0.02.
  - 48 days fell more than 7; a Gaussian expects about one ten-millionth of one.
- **The Gaussian VaR breaks exactly where it matters.** Out of sample, on 67,362 index-days from 2011 to 2026:
  - At 95% it is roughly right: 1.01 times the expected violations.
  - At 99% it has 2.13 times the expected violations: 1,436 against 674, and Kupiec rejects it on all 17 indices.
  - At 99.9% it has 9.2 times: 620 against 67.
  - On the S&P 500 alone, the 1-in-1,000-day Gaussian VaR was breached 49 times in 16 years.
- **Updating volatility does not fix the tail.** The RiskMetrics EWMA Gaussian reacts faster, but at 99.9% it still has 8.6 times the expected violations.
- **Modelling the tail does fix it.** Pooled across indices, the Hill (EVT) VaR has 0.98 times the expected violations at 99% and 0.92 at 99.9%.
- **Filtering fixes the clustering.**
  - The plain Hill model gets the count right but its violations cluster in crises: Christoffersen rejects 15 of 17 indices at 99%, and it has 15 red Basel blocks.
  - Filtering by EWMA volatility first ("filtered Hill") cuts that to 8 rejections and no red blocks out of 263.

![Dashboard](outputs/dashboard_screenshot.png)

**Open `dashboard.html` in any browser.** It recomputes everything for any index and confidence level.

---

## Why this project

Value at Risk is still the number banks report and regulators read, and the quickest way to compute it is to assume returns are Gaussian. The trouble with that shortcut:
- it fits the middle of the distribution well;
- VaR is about the tail, where it fails badly.

This project shows the failure with three things:
- **a tail index:** how fat the tail is;
- **violation counts:** how often each VaR is breached;
- **formal backtests:** whether each model passes.

It also shows the fix: extreme value theory, with the Hill estimator at its core.

It builds on my earlier risk work:
- [quant-finance-toolkit](https://github.com/tomasalarcon10/quant-finance-toolkit) has the textbook VaR methods;
- [backtest-overfitting-detector](https://github.com/tomasalarcon10/backtest-overfitting-detector) tests whether a strategy's Sharpe ratio is real.

## Tail index by index

| Index | Days | Hill alpha, losses (95% interval) | Hill alpha, gains | Student-t nu | Excess kurtosis | Worst day |
|---|---|---|---|---|---|---|
| S&P/TSX Composite | 5,022 | 2.39 (1.97 to 2.80) | 2.52 | 2.64 | 19.7 | -13.2%, 2020-03-12 |
| KOSPI | 4,926 | 2.41 (1.99 to 2.84) | 2.52 | 2.50 | 12.9 | -12.8%, 2026-03-04 |
| BSE Sensex | 4,914 | 2.55 (2.10 to 3.00) | 2.66 | 2.85 | 13.5 | -14.1%, 2020-03-23 |
| IPC Mexico | 5,015 | 2.67 (2.20 to 3.14) | 3.16 | 3.66 | 6.5 | -7.3%, 2008-10-22 |
| S&P 500 | 5,033 | 2.70 (2.23 to 3.17) | 2.69 | 2.40 | 12.5 | -12.8%, 2020-03-16 |
| Shanghai Composite | 4,858 | 2.70 (2.22 to 3.18) | 3.34 | 2.49 | 5.8 | -9.3%, 2007-02-27 |
| Dow Jones Industrial Average | 5,033 | 2.70 (2.23 to 3.18) | 2.71 | 2.46 | 15.3 | -13.8%, 2020-03-16 |
| Nikkei 225 | 4,890 | 2.78 (2.28 to 3.27) | 3.08 | 3.44 | 8.1 | -13.2%, 2024-08-05 |
| S&P/ASX 200 | 5,054 | 2.89 (2.39 to 3.40) | 2.78 | 3.34 | 7.8 | -10.2%, 2020-03-16 |
| Bovespa | 4,955 | 2.91 (2.40 to 3.43) | 2.87 | 3.73 | 11.2 | -16.0%, 2020-03-12 |
| DAX | 5,076 | 2.94 (2.43 to 3.46) | 3.31 | 3.12 | 8.2 | -13.1%, 2020-03-12 |
| Hang Seng | 4,926 | 2.94 (2.42 to 3.46) | 3.15 | 3.70 | 8.2 | -14.2%, 2025-04-07 |
| Euro Stoxx 50 | 4,935 | 2.97 (2.45 to 3.50) | 3.31 | 3.05 | 7.7 | -13.2%, 2020-03-12 |
| CAC 40 | 5,115 | 2.98 (2.47 to 3.50) | 2.86 | 3.07 | 8.5 | -13.1%, 2020-03-12 |
| Russell 2000 | 5,033 | 2.99 (2.47 to 3.51) | 2.83 | 3.42 | 7.5 | -15.4%, 2020-03-16 |
| FTSE 100 | 5,054 | 3.07 (2.53 to 3.60) | 3.09 | 2.85 | 10.4 | -11.5%, 2020-03-12 |
| Nasdaq Composite | 5,033 | 3.26 (2.69 to 3.83) | 2.96 | 2.86 | 7.7 | -13.1%, 2020-03-16 |

How to read the table:
- **Days** are daily log returns in local currency (price indices, no dividends).
- **Hill alpha** uses the worst 2.5% of days (about 125).
- **Lower alpha means a fatter tail.**
  - Below 4, kurtosis does not exist.
  - Below 2, variance does not exist.

![Tail index](outputs/01_tail_index_by_index.png)

![Log-log tail](outputs/03_loglog_tail_sp500.png)

The choice of k (how many of the largest losses to use) matters, so here is every index's Hill plot:

![Hill plots](outputs/02_hill_plots.png)

**How the tail index moves through time.** The 3D surface shows a rolling 4-year window across thresholds from 2% to 10% of days:

![3D surface](outputs/07_hill_surface_3d_sp500.png)

## VaR backtests

**The test setup:**
- **Days.** Every model forecasts tomorrow's loss from data up to today. All five are evaluated on the same days: after a 1,030-day warm-up, from early 2011 to 4 December 2026.
- **Pooled numbers.** The table sums over the 17 indices.
- **Kupiec rejections.** Counted at 5%: the number of violations is wrong. From 97.5% up, every Gaussian rejection is for too many violations.

| Model | 95% | 97.5% | 99% | 99.5% | 99.9% | Kupiec rejections at 99% | Basel blocks at 99% (green / yellow / red) |
|---|---|---|---|---|---|---|---|
| Gaussian, 500-day window | 1.01 | 1.35 | 2.13 | 3.12 | 9.20 | 17 of 17 | 139 / 74 / 50 |
| Gaussian, EWMA volatility (RiskMetrics) | 1.16 | 1.48 | 2.29 | 3.27 | 8.64 | 17 of 17 | 83 / 161 / 19 |
| Historical simulation, 500 days | 1.04 | 1.10 | 1.34 | 1.46 | 2.94 | 9 of 17 | 177 / 72 / 14 |
| Hill (EVT), 1,000 days | 0.89 | 0.98 | 0.98 | 0.93 | 0.92 | 1 of 17 | 224 / 24 / 15 |
| Filtered Hill (EVT on EWMA-standardised losses) | 0.99 | 1.12 | 1.07 | 0.95 | 0.52 | 0 of 17 | 229 / 34 / 0 |

How to read the table:
- **The level columns** show actual violations divided by expected violations; 1.00 is a model that keeps its promise.
- **Basel blocks** are non-overlapping 250-day blocks, 263 in total. A block is green with 0 to 4 violations, yellow with 5 to 9 and red with 10 or more.

**Reading it:**
- **Gaussian.** Its error grows with the confidence level, because the gap between a power-law tail and a Gaussian tail widens the further out you go. Over the full sample, the Gaussian 99.9% loss quantile was exceeded on 0.87% of days instead of 0.1%.
- **Historical simulation.** It cannot see beyond the worst day in its window, so it breaks at 99.9% (2.9 times).
- **Hill.** It extrapolates the tail with the fitted power law, so the count is right at every level. Without a volatility filter it lags regime changes and its violations bunch together.
- **Filtered Hill.** It handles volatility clustering (EWMA) and the fat tail (Hill on standardised losses) separately. It is the only model with no red block and no Kupiec rejection at 99%. At 99.9% it is conservative (0.52 times).

![Violation heatmap](outputs/04_violation_heatmap.png)

![S&P 500 timeline](outputs/06_var_timeline_sp500.png)

![Sigma events](outputs/08_sigma_events.png)

## Methodology (`src/tail.py`, repeated in `dashboard.html`)

**Data:**
- Daily closes from Yahoo Finance via `yfinance`, from 30 November 2006.
- Log returns in local currency. The download day's (possibly intraday) close is dropped.
- An index enters with at least ten years of data.

**Hill estimator.** Sort losses from largest to smallest, X(1) ≥ X(2) ≥ ...
- H(k) = (1/k) Σ log X(i) − log X(k+1), summing over the k largest losses.
- alpha = 1 / H(k).
- 95% interval: alpha ± 1.96 alpha / √k.
- The headline uses k = 2.5% of days. The Hill plots show the estimate for every k up to 10%.

**VaR models.** One-day VaR is a positive loss threshold, and a violation is a day whose loss exceeds it.

| Model | Window | VaR at level q |
|---|---|---|
| Gaussian | 500 days | −mean + z(q) × standard deviation |
| Gaussian with EWMA volatility (RiskMetrics) | λ = 0.94, zero mean | z(q) × σ_t |
| Historical simulation | 500 days | The order statistic at floor(500 × (1 − q)) of the sorted losses |
| Hill (EVT) | 1,000 days, k = 50 | The Weissman tail quantile: X(k+1) × (k / (n (1 − q)))^(1/alpha) |
| Filtered Hill | 1,000 days | σ_t × the same Weissman quantile, fitted to losses divided by their EWMA volatility (the McNeil and Frey approach, with Hill in place of a generalised Pareto fit) |

**Backtests:**
- **Kupiec.** Proportion of failures, a likelihood ratio with a chi-square(1) p-value.
- **Christoffersen.** Independence of violations (does one today make one tomorrow more likely?). Its conditional-coverage version combines both tests, chi-square(2).
- **Basel traffic light.** Applied at 99%.

**Sigma events.** Days with a loss beyond k full-sample standard deviations, against n × P(Z > k) under the Gaussian.

## The dashboard (`dashboard.html`)

**Controls:** pick an index, a confidence level and which models to draw.

**What the page computes in the browser:**
- the loss timeline with each model's VaR and its breaches;
- the backtest table;
- the Hill plot;
- the log-log tail against the Gaussian and the fitted power law;
- the rolling Hill surface in 3D.

It recomputes everything from the embedded returns with a JavaScript port of `src/tail.py`.

## Files

| Path | What it is |
|---|---|
| `data/indices.json` | The 17 indices and the start date |
| `data/raw/` | Downloaded closes (not committed; run `src/download.py`) |
| `src/download.py` | Downloads the index closes with yfinance |
| `src/data.py` | Closes to log returns |
| `src/tail.py` | Hill estimator, the five VaR models, the backtests, the rolling surface |
| `src/report.py` | Runs the study and writes `outputs/metrics.json` |
| `src/charts.py` | Charts and `dashboard.html` |
| `src/dashboard_template.html` | The dashboard |
| `tests/` | Python tests and the dashboard parity test |

## Reproduce

```
pip install -r requirements.txt
python src/download.py
python src/report.py && python src/charts.py
pytest -q tests/test_tail.py
node tests/dashboard_test.js    # Playwright
```

## Verification

**12 tests pass.** They cover:
- Hill recovering the index of exact Pareto samples (1.5, 3 and 5) to within 4%, and the Student-t's degrees of freedom;
- Hill giving a large index for Gaussian data;
- the Hill curve against its definition;
- the Weissman quantile against the exact Pareto quantile;
- Kupiec against a hand computation and scipy's chi-square;
- Christoffersen detecting clustered violations and accepting evenly spaced ones;
- the traffic-light zones;
- the EWMA recursion;
- **no look-ahead:** changing returns after day t leaves every VaR up to day t unchanged;
- historical VaR as an order statistic;
- a simulated GARCH-t series on which the Gaussian 99.9% VaR fails and the filtered Hill model passes.

**Dashboard parity:** the JavaScript reproduces Python for all 17 indices. It checks every Hill curve point, all 25 backtests per index (5 models × 5 levels: violations, test statistics, p-values, traffic lights) and every point of the rolling surface: 66,450 values, worst relative gap 3.5e-15.

## Limitations

- **The choice of k.** Hill estimates depend on how many tail observations are used; the Hill plots show how much. The 2.5% headline sits in the stable stretch for most indices, but no choice is free of bias.
- **Dependence.** Hill assumes independent observations. Daily returns cluster in volatility, which widens the true uncertainty beyond the ±1.96 alpha / √k interval. The filtered model exists for this reason.
- **Price indices in local currency.** No dividends and no currency effects, which barely matter for one-day tails.
- **No COLCAP.** Yahoo Finance has no COLCAP history (`^COLCAP`, `COLCAP.CL` and `^COLCAPI` all fail), so Colombia is not in the sample.
- **One-day horizon only.** Square-root-of-time scaling to 10 days is itself a Gaussian assumption and is not tested here.
- **Out-of-sample window.** The warm-up means the 2008 crisis is in the Hill estimates but not in the VaR backtest, which starts in 2011. COVID, 2022, the 2024 yen carry unwind and the April 2025 tariff selloff are in it.

## Sources

- Hill, B. (1975). A simple general approach to inference about the tail of a distribution. *Annals of Statistics* 3(5).
- Weissman, I. (1978). Estimation of parameters and large quantiles based on the k largest observations. *Journal of the American Statistical Association* 73(364).
- McNeil, A. and Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. *Journal of Empirical Finance* 7(3-4).
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2).
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review* 39(4).
- Basel Committee on Banking Supervision (1996). Supervisory framework for the use of backtesting in conjunction with the internal models approach to market risk capital requirements.
- J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document* (4th edition).
- Daily index closes: Yahoo Finance via `yfinance`.

## Development process and use of AI

I chose the problem from my portfolio list and decided on the scope:
- the indices;
- comparing five VaR models rather than only Gaussian against Hill;
- formal backtests on top of violation counts.

I built it with Claude (Anthropic) as a coding assistant. Claude wrote:
- the tail-risk code;
- the dashboard and its JavaScript twin of the Python code;
- the charts;
- the tests.

I ran the data download on my own machine.

**The first filtered-Hill forecasts were blank for a few days.** The EVT window reached back into the days used to start the EWMA volatility, which have no standardised loss. The no-look-ahead test caught it. The warm-up is now the EVT window plus the EWMA seed, so every model starts on the same, fully defined day.

**COLCAP was the one index the download could not find.** It is reported as missing rather than replaced with an ETF that would not cover 20 years.
