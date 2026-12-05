# S&P 500 timing and credit-risk research

**English** · [简体中文](README.md)

When both equities and corporate credit weaken, does a risk alert for a long-term S&P 500 holding supply information worth acting on? This project tests a monthly rule against dividend-inclusive buy-and-hold. The broader [equity index research collection](https://github.com/KAMCHIU-LAB/equity-index-research/blob/main/README.en.md) covers allocation, factors and valuation.

## Architecture and execution

```mermaid
flowchart LR
    A[Local price, dividend, cash proxy and credit snapshots] --> B[dataset.py checks hashes and prepares inputs]
    B --> C[backtest.py replays signals and trades]
    B --> D[Monthly credit and threshold studies]
    C --> E[Main daily ledger and candidate results]
    E --> D
    D --> H[Supplemental study results]
    H --> F[verify_publication.py compares aggregates]
    C --> J[Main replay aggregates]
    J --> F
    E --> I[verify_external.py independently checks the daily ledger]
    G[Published summary results] --> F
```

The full replay uses Python 3.12, NumPy, pandas and xlrd. The importer checks SHA-256 before preparing the original study data. The monthly credit and threshold studies reuse backtest logic and some of its results. A separate script recomputes trades, costs and portfolio values from the main daily ledger. [Dependencies](requirements.txt) · [Data and replay guide](docs/data-and-replay.en.md) · [Backtest](backtest.py) · [Monthly credit](monthly_credit.py) · [Threshold study](thresholds/threshold_study.py) · [Independent replay check](verify_external.py)

Raw price and credit snapshots and the daily ledger stay local. The repository includes frozen summary results that can be checked directly. With matching inputs, `--compare-replay` also checks regenerated results. [Published results](published_results) · [Publication verifier](verify_publication.py)

## Signal and execution

At month-end, the rule moves from the S&P 500 to U.S. dollar cash when 12-month equity momentum is negative and the Moody's Baa–Aaa spread has widened by at least the chosen threshold over three months. It returns to equities when the index is above its ten-month moving average or the three-month spread change is no longer positive. The default backtest trades at the next trading day's close with a one-way cost of five basis points.

The sample runs from March 4, 1957 to November 30, 2026, with 17,554 daily closes across 837 months. Daily total returns before 1988 use prices and estimated dividends. The credit series is tested with both one- and two-month publication lags.

## Published annualized compound returns

| Rule | Since 1957 | Last 50 years | Last 20 years | Last 10 years |
| --- | ---: | ---: | ---: | ---: |
| Dividend-inclusive buy-and-hold | 10.71% | 11.83% | 10.71% | 14.68% |
| One-month lag, 25 bp | 11.19% | 13.22% | 13.67% | 14.77% |
| One-month lag, 35 bp | 11.36% | 13.11% | 13.36% | 14.68% |
| Two-month lag, 25 bp | 10.79% | 12.40% | 12.16% | 13.98% |
| Two-month lag, 35 bp | 11.12% | 12.87% | 13.08% | 14.68% |

All four windows end on the same date. The 35 bp rule made no trades in the last ten years under either lag. Replacing its most valuable 2008 exit with buy-and-hold eliminated the last 20 years' excess return. Across the full sample, terminal wealth then fell 6.12% and 15.25% below buy-and-hold under the two respective lags. The tested rules did not clear their full robustness criteria. The study contains no post-freeze forward results. The historical evidence is most useful for reviewing credit stress and concentration in a single crisis. [Window results](published_results/thresholds/window_metrics.csv) · [Best-exit sensitivity](published_results/thresholds/exclude_best_spell.csv) · [Full study, Chinese](docs/window-threshold-report-zh.md)

## Verify from a clean checkout

Run these commands from the repository root with Python 3.12. The publication check uses the committed summary files.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify_publication.py
```

A full daily replay additionally requires an authorized local data snapshot with inputs matching the recorded SHA-256 digests. The replay guide identifies the providers, execution order and independent verification step. [English replay guide](docs/data-and-replay.en.md) · [Input hashes](input_hashes.txt) · [Published metrics](published_results/metrics.csv)
