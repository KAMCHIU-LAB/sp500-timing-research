# Data sources and full replay

**English** · [简体中文](data-and-replay.md) · [Project overview](../README.en.md)

The published cutoff is November 30, 2026. Historical vendors can revise an observation after the study freezes. Compare checksums before attributing a difference between two runs to the strategy.

| Input | Purpose and sources |
| --- | --- |
| Equity prices and total returns | S&P 500 closes from [Yahoo price history](https://finance.yahoo.com/quote/%5EGSPC/history/) and [total-return history](https://finance.yahoo.com/quote/%5ESP500TR/history/). Historical cross-checks include [CRAN](https://gt.rstudio.com/reference/sp500.html) and [FRED](https://fred.stlouisfed.org/series/SP500). |
| Early dividends and annual checks | [Shiller's monthly data](https://shillerdata.com/) and [Damodaran's historical returns](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.htm). |
| Cash yield | FRED [DTB3](https://fred.stlouisfed.org/series/DTB3) and [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO). |
| Credit | Monthly Moody's [Aaa](https://fred.stlouisfed.org/series/AAA) and [Baa](https://fred.stlouisfed.org/series/BAA), plus their daily series. FRED lists redistribution restrictions. |
| Volatility and warm-up history | [Cboe VIX](https://www.cboe.com/tradable_products/vix/) and [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS), frozen sector and economic inputs, and the [French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html) for pre-1957 market history. |

## Run the frozen study

From the repository root, use a Python 3.12 environment with the requirements installed. Replace the first path with your local study snapshot. The importer checks hashes before placing listed inputs in Git-ignored directories.

```sh
python3.12 -m pip install -r requirements.txt
python3.12 -B prepare_inputs.py --from-study /path/to/local/inception-study
python3.12 -B dataset.py
python3.12 -B backtest.py
python3.12 -B monthly_credit.py
python3.12 -B verify_external.py
python3.12 -B thresholds/threshold_study.py
python3.12 -B verify_publication.py --compare-replay
```

The backtest builds the daily ledger. The external check recalculates net asset values and costs from that ledger. Threshold experiments write scenario results in `thresholds/`. The summaries distributed with the repository live in `published_results/`. To check those summaries without raw inputs, run `python3.12 -B verify_publication.py`.
