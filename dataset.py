"""Build audited daily and monthly S&P 500 series from the downloaded archive."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUTPUT = ROOT / "data"
LAUNCH = pd.Timestamp("1957-03-04")
END = pd.Timestamp("2026-11-30")


def verify_hashes(manifest):
    for row in (ROOT / manifest).read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archive differs from checksum: {name}")


def yahoo(filename, ticker):
    chart = json.loads((RAW / filename).read_text())["chart"]
    record, = chart["result"]
    if chart["error"] or record["meta"]["symbol"] != ticker:
        raise ValueError(f"Wrong index source for {filename}")
    dates = pd.to_datetime(record["timestamp"], unit="s", utc=True).tz_convert(
        "America/New_York"
    ).tz_localize(None).normalize().rename("date")
    close = pd.Series(record["indicators"]["quote"][0]["close"], index=dates, dtype=float).round(2)
    if close.isna().any() or close.le(0).any() or not close.index.is_monotonic_increasing or not close.index.is_unique:
        raise ValueError(f"Invalid closing data in {filename}")
    return close.loc[:END]


def fred(identifier):
    frame = pd.read_csv(RAW / f"{identifier}.csv", index_col="observation_date", parse_dates=True)
    values = pd.to_numeric(frame[identifier], errors="coerce").dropna().rename_axis("date").loc[:END]
    if not values.index.is_monotonic_increasing or not values.index.is_unique:
        raise ValueError(f"Invalid FRED dates for {identifier}")
    return values


def dividends():
    raw = pd.read_excel(RAW / "shiller.xls", sheet_name="Data", header=None, usecols="A:D", engine="xlrd")
    raw.columns = ["year_month", "monthly_average_price", "dividend_ttm", "earnings_ttm"]
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(subset=["year_month", "dividend_ttm"])
    year = numeric.year_month.astype(int)
    month = ((numeric.year_month - year) * 100).round().astype(int)
    dates = pd.to_datetime({"year": year, "month": month, "day": 1})
    series = numeric.drop(columns="year_month").set_index(pd.PeriodIndex(dates, freq="M", name="month"))
    if not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError("Invalid Shiller month archive")
    return series


def nyu_annual():
    raw = pd.read_excel(
        RAW / "damodaran.xls", sheet_name="S&P 500 & Raw Data", header=None, skiprows=2,
        usecols="A:C", engine="xlrd",
    )
    raw.columns = ["year", "nyu_year_end_price", "nyu_annual_dividends"]
    raw = raw.apply(pd.to_numeric, errors="coerce").dropna()
    raw.year = raw.year.astype(int)
    frame = raw.loc[raw.year.between(1927, END.year)].set_index("year")
    frame["nyu_annual_return"] = (
        (frame.nyu_year_end_price + frame.nyu_annual_dividends) / frame.nyu_year_end_price.shift() - 1
    )
    return frame


def comparison(one, two):
    joined = pd.concat([one.rename("selected"), two.rename("check")], axis=1, sort=True).dropna()
    error = (joined.selected - joined.check).abs()
    return dict(
        count=len(error), first=error.index[0].date().isoformat(), last=error.index[-1].date().isoformat(),
        within_one_cent=int(error.le(0.01 + 1e-10).sum()), maximum_abs=float(error.max()),
        largest_gap_date=error.idxmax().date().isoformat(),
    )


def cash_rate(days):
    dgs = fred("DGS3MO")
    dtb = fred("DTB3")
    guessed = 100 * (np.power(1 - dtb / 100 * (91 / 360), -365 / 91) - 1)
    quotes = guessed.combine_first(dgs).sort_index()
    quotes.loc[dgs.index] = dgs
    asof = quotes.reindex(days, method="ffill", tolerance=pd.Timedelta(days=14)).shift(2)
    observation = quotes.index.to_series().reindex(
        days, method="ffill", tolerance=pd.Timedelta(days=14)
    ).shift(2)
    source = pd.Series(np.where(observation.isin(dgs.index), "DGS3MO", "DTB3"), index=days).where(
        observation.notna()
    )
    if asof.loc[LAUNCH:].isna().any():
        raise ValueError("Uncovered long-window cash factor")
    return asof, observation, source


def month_panel(daily):
    periods = daily.index.to_period("M")
    marks = daily.groupby(periods).tail(1)
    monthly = marks[[
        "spx_close", "sp500tr_published_close", "total_return_level",
        "signal_tr_level", "cash_annual_tbill_pct_lag2",
    ]].copy()
    monthly["price_return"] = monthly.spx_close.pct_change()
    monthly["total_return"] = monthly.total_return_level.pct_change()
    monthly["day_count"] = daily.spx_close.groupby(periods).transform("size").reindex(marks.index)
    monthly["published_total_return_days"] = daily.sp500tr_published_return_mark.groupby(
        periods
    ).transform("sum").reindex(marks.index)
    monthly["cash_factor"] = daily.cash_factor_main.groupby(periods).transform("prod").reindex(marks.index)
    monthly.iloc[0, monthly.columns.get_loc("price_return")] = marks.spx_close.iloc[0] / daily.spx_close.iloc[0] - 1
    monthly.iloc[0, monthly.columns.get_loc("total_return")] = (
        marks.total_return_level.iloc[0] / daily.total_return_level.iloc[0] - 1
    )
    return monthly


def build():
    price = yahoo("spx_yahoo.json", "^GSPC")
    official = yahoo("spxtr_yahoo.json", "^SP500TR")
    pd.testing.assert_series_equal(official, yahoo("spxtr_yahoo2.json", "^SP500TR"))
    if price.index[-1] != END or official.index[-1] != END or price.at[LAUNCH] != 44.06:
        raise ValueError("Index dataset does not reach requested launch and cutoff dates")
    if not official.index.equals(price.loc[official.index[0]:].index):
        raise ValueError("Official price and total-return trading calendars differ")
    days = price.index
    previous_price = price.shift()
    month = days.to_period("M")
    annual = nyu_annual()
    shiller = dividends()
    current_dividend = shiller.dividend_ttm.reindex(month).set_axis(days)
    lagged_dividend = shiller.dividend_ttm.reindex(month - 6).set_axis(days)
    days_in_month = price.groupby(month).transform("size")
    early_daily_d = current_dividend / 12 / days_in_month
    nyu_div = annual.nyu_annual_dividends.reindex(days.year).set_axis(days)
    nyu_daily_d = nyu_div / price.groupby(days.year).transform("size")
    price_factor = price / previous_price
    official_factor = official / official.shift()
    coverage = official_factor.notna().reindex(days, fill_value=False)
    if not (early_daily_d.loc[:official.index[0]].notna().all()
            and nyu_daily_d.loc[:official.index[0]].notna().all()
            and lagged_dividend.loc[:official.index[0]].notna().all()):
        raise ValueError("Incomplete early dividend coverage")

    def replace_later(early):
        return official_factor.reindex(days).combine_first(early).fillna(1)

    total_factor = replace_later((price + early_daily_d) / previous_price)
    alternative = replace_later((price + nyu_daily_d) / previous_price)
    safe_for_signal = replace_later((price + lagged_dividend / 12 / 21) / previous_price)
    signal_price_only = replace_later(price_factor)
    rate, obs, cash_source = cash_rate(days)
    calendar_elapsed = days.to_series().diff().dt.days.fillna(0)
    cash_main = np.exp(np.log1p((rate - 0.50).clip(lower=0).fillna(0) / 100) * calendar_elapsed / 365)
    daily = pd.DataFrame({
        "spx_close": price,
        "sp500tr_published_close": official.reindex(days),
        "price_return_factor": price_factor.fillna(1),
        "total_return_factor": total_factor,
        "total_return_level": total_factor.cumprod(),
        "total_return_using_nyu_dividends_level": alternative.cumprod(),
        "signal_tr_level": safe_for_signal.cumprod(),
        "signal_unadjusted_then_sp500tr_level": signal_price_only.cumprod(),
        "sp500tr_published_return_mark": coverage,
        "early_estimated_dividend_points": early_daily_d.where(~coverage),
        "early_lagged_dividend_ttm_for_signal": lagged_dividend.where(~coverage),
        "cash_rate_quote_date": obs,
        "cash_rate_source": cash_source,
        "cash_annual_tbill_pct_lag2": rate,
        "cash_factor_main": cash_main,
    }).rename_axis("date")
    early_check = pd.read_csv(RAW / "cran_gt_spx.csv", parse_dates=["Date"], index_col="Date").Close
    source_audit = {
        "launch": LAUNCH.date().isoformat(),
        "end": END.date().isoformat(),
        "daily_rows": int(len(daily.loc[LAUNCH:])),
        "first_published_total_return_close": official.index[0].date().isoformat(),
        "first_daily_return_from_published_total_return": coverage[coverage].index[0].date().isoformat(),
        "published_daily_return_rows": int(coverage.loc[LAUNCH:].sum()),
        "price_source_early_check_gt": comparison(price.loc[LAUNCH:"1987-12-31"], early_check),
        "price_source_fred_check": comparison(price.loc[LAUNCH:], fred("SP500")),
        "last_spx_price_close": float(price.iloc[-1]),
        "last_sp500_total_return_close": float(official.iloc[-1]),
        "last_cash_source_date": obs.iloc[-1].date().isoformat(),
        "first_dgs3mo_quote_date": fred("DGS3MO").index[0].date().isoformat(),
        "latest_fred_price_date": fred("SP500").index[-1].date().isoformat(),
    }
    annual_level = daily.groupby(days.year).tail(1)
    annual_level.index = annual_level.index.year
    annual = annual.join(annual_level[["spx_close", "total_return_level"]])
    annual["simulated_full_year_return"] = annual.total_return_level.pct_change(fill_method=None)
    annual["simulation_minus_nyu_annual_return"] = annual.simulated_full_year_return - annual.nyu_annual_return
    errors = annual.loc[1958:1987, "simulation_minus_nyu_annual_return"].abs()
    source_audit["early_nyu_validation"] = dict(
        years=int(errors.notna().sum()), annual_mean_absolute_gap=float(errors.mean()),
        annual_largest_absolute_gap=float(errors.max()), largest_gap_year=int(errors.idxmax()),
    )
    return daily, annual, source_audit


def main():
    verify_hashes("protocol.sha256")
    verify_hashes("input_hashes.txt")
    full, annual, audit = build()
    OUTPUT.mkdir(exist_ok=True)
    normalized = full.loc[LAUNCH:].copy()
    levels = [c for c in normalized if c.endswith("_level")]
    normalized[levels] = normalized[levels].div(normalized[levels].iloc[0]).mul(100)
    for col in ("price_return_factor", "total_return_factor", "cash_factor_main"):
        normalized.at[LAUNCH, col] = 1.0
    normalized.to_csv(OUTPUT / "sp500_daily_1957_to_latest.csv")
    price_matches = pd.concat([
        normalized.spx_close.rename("yahoo_spx_close"), fred("SP500").rename("fred_spx_close"),
    ], axis=1, sort=True).dropna()
    price_matches["yahoo_minus_fred"] = price_matches.yahoo_spx_close - price_matches.fred_spx_close
    price_matches.loc[price_matches.yahoo_minus_fred.abs().gt(0.01 + 1e-10)].to_csv(
        OUTPUT / "price_source_differences.csv", index_label="date"
    )
    monthly = month_panel(normalized)
    monthly.to_csv(OUTPUT / "sp500_monthly_1957_to_latest.csv")
    annual.loc[1957:2025].to_csv(OUTPUT / "annual_source_comparison.csv", index_label="year")
    audit["monthly_rows"] = int(len(monthly))
    (OUTPUT / "source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
