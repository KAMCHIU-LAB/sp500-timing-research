"""The eight frozen round-two rules and their decision-time inputs."""

import numpy as np
import pandas as pd

import previous


NEW_BINARY = (
    "credit_momentum", "breadth_week", "vix_curve_week", "variance_premium_week",
    "excess_ridge_month", "consensus_week",
)
NEW_PARTIAL = ("vol_target_month", "breadth_half_week")
NEW_CANDIDATES = (*NEW_BINARY, *NEW_PARTIAL)


def market_inputs(root, days):
    inputs = root / "legacy_inputs"
    sectors = pd.read_csv(inputs / "sector_adj_close.csv", parse_dates=["date"], index_col="date")
    vix = pd.read_csv(inputs / "vix.csv", parse_dates=["date"], index_col="date")["vix_close"]
    long_vix = pd.read_csv(
        root / "inputs/VIX3M.csv", parse_dates=["date"], index_col="date"
    )["vix3m_close"]
    for frame in (sectors, vix, long_vix):
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError("Market inputs must have unique increasing dates")
    return sectors.reindex(days), vix.reindex(days), long_vix.reindex(days)


def month_ends_from_closed_archive(price):
    """Extract month ends from an archive whose right edge is a confirmed month end."""
    return price.groupby(price.index.to_period("M")).tail(1).index


def binary_state(index, exit_signal, entry_signal):
    # Entry applies only to the previous flat state, exit only to the previous holding.
    state = 1.0
    history = []
    for exit_now, enter_now in zip(exit_signal, entry_signal, strict=True):
        if state == 1.0 and exit_now:
            state = 0.0
        elif state == 0.0 and enter_now:
            state = 1.0
        history.append(state)
    return pd.Series(history, index=index, dtype=float)


def excess_ridge(features, price, rate):
    columns = ["momentum12", "credit_change3", "variance_premium"]
    x = features[columns].to_numpy()
    complete = np.isfinite(x).all(axis=1)
    days = price.index
    next_close = pd.Series(days, index=days).shift(-1).reindex(features.index)
    later_close = next_close.shift(-1)
    cash_log = np.log(previous.cash_factors(days, rate, 0.50)).cumsum()
    relative_log = np.log(price) - cash_log
    labels = 100 * (later_close.map(relative_log) - next_close.map(relative_log))
    label_array = labels.to_numpy()
    threshold = 100 * np.log((1 + previous.BASE_FEE) / (1 - previous.BASE_FEE))
    rows = []
    state = 1.0
    for i, day in enumerate(features.index):
        eligible = (
            (features.index >= pd.Timestamp("2000-01-01"))
            & later_close.le(day).to_numpy()
            & np.isfinite(label_array)
            & complete
        )
        count = int(eligible.sum())
        predicted = np.nan
        intercept = np.nan
        coefficients = np.full(len(columns), np.nan)
        contributions = np.full(len(columns), np.nan)
        if count >= 60 and complete[i]:
            observed = x[eligible]
            history = label_array[eligible]
            average = observed.mean(axis=0)
            spread = observed.std(axis=0)
            spread[spread <= 1e-12] = 1.0
            z = np.clip((observed - average) / spread, -3, 3)
            query = np.clip((x[i] - average) / spread, -3, 3)
            centered = z - z.mean(axis=0)
            coefficients = np.linalg.solve(
                centered.T @ centered / count + np.eye(len(columns)),
                centered.T @ (history - history.mean()) / count,
            )
            intercept = history.mean() - z.mean(axis=0) @ coefficients
            contributions = query * coefficients
            predicted = intercept + contributions.sum()
            if predicted > threshold:
                state = 1.0
            elif predicted < -threshold:
                state = 0.0
        rows.append(
            (count, later_close[eligible].max(), labels.iloc[i], predicted, intercept,
             *coefficients, *contributions, state)
        )
    return pd.DataFrame(rows, index=features.index, columns=[
        "train_n", "latest_eligible_exit", "label_log_margin_pct", "forecast_log_margin_pct",
        "intercept", *["beta_" + c for c in columns], *["contrib_" + c for c in columns],
        "target",
    ])


def derive(price, panel, rate, sectors, vix, vix3m, *, month_ends):
    days = price.index
    daily_return = np.log(price).diff()
    volatility21 = 100 * np.sqrt(252) * daily_return.rolling(21).std()
    volatility63 = 100 * np.sqrt(252) * daily_return.rolling(63).std()
    sma200 = price.rolling(200).mean()
    sma63 = price.rolling(63).mean()
    sector_average = sectors.rolling(200).mean()
    breadth = sectors.gt(sector_average).mean(axis=1).where(sector_average.notna().all(axis=1))
    variance_premium = vix.pow(2) - volatility21.pow(2)
    premium_history = variance_premium.shift().rolling(252, min_periods=240)
    premium_low = premium_history.quantile(0.25)
    premium_median = premium_history.median()

    monthly_close = price.loc[days.intersection(month_ends)]
    monthly = pd.DataFrame(index=monthly_close.index)
    monthly["price"] = monthly_close
    monthly["sma10_month"] = monthly_close.rolling(10).mean()
    monthly["momentum12"] = 100 * np.log(monthly_close / monthly_close.shift(12))
    monthly["credit_pp"] = panel.credit_pp.reindex(monthly.index)
    monthly["credit_change3"] = monthly.credit_pp.diff(3)
    monthly["variance_premium"] = variance_premium.reindex(monthly.index)
    monthly["volatility63"] = volatility63.reindex(monthly.index)
    monthly_valid = monthly[["sma10_month", "momentum12", "credit_change3"]].notna().all(axis=1)
    credit_exit = monthly.momentum12.lt(0) & monthly.credit_change3.ge(0.25)
    credit_entry = monthly.price.gt(monthly.sma10_month) | monthly.credit_change3.le(0)
    monthly["credit_momentum"] = binary_state(
        monthly.index, monthly_valid & credit_exit, monthly_valid & credit_entry
    )
    ridge = excess_ridge(monthly, price, rate)
    monthly["excess_ridge_month"] = ridge.target
    monthly["vol_target_month"] = (15 / monthly.volatility63).clip(0.5, 1).ffill().fillna(1)

    weekly_close = price.groupby(days.to_period("W-FRI")).tail(1)
    full_week = weekly_close.index.to_period("W-FRI").end_time.normalize() <= days[-1]
    weekly_close = weekly_close.loc[full_week]
    weekly = pd.DataFrame({
        "price": price, "sma200": sma200, "sma63": sma63, "breadth": breadth,
        "vix": vix, "vix3m": vix3m, "variance_premium": variance_premium,
        "premium_q25": premium_low, "premium_median": premium_median,
    }).reindex(weekly_close.index)
    below = weekly.price.lt(weekly.sma200)
    above = weekly.price.gt(weekly.sma200)

    valid = weekly[["breadth", "sma200"]].notna().all(axis=1)
    weekly["breadth_week"] = binary_state(
        weekly.index, valid & below & weekly.breadth.lt(1 / 3),
        valid & (above | weekly.breadth.ge(2 / 3)),
    )
    valid = weekly[["vix", "vix3m", "sma200", "sma63"]].notna().all(axis=1)
    weekly["vix_curve_week"] = binary_state(
        weekly.index, valid & below & weekly.vix.gt(weekly.vix3m),
        valid & (weekly.vix.le(weekly.vix3m) | weekly.price.gt(weekly.sma63)),
    )
    valid = weekly[["variance_premium", "premium_q25", "premium_median", "sma200"]].notna().all(axis=1)
    weekly["variance_premium_week"] = binary_state(
        weekly.index, valid & below & weekly.variance_premium.lt(weekly.premium_q25),
        valid & (above | weekly.variance_premium.ge(weekly.premium_median)),
    )
    weekly["known_credit_target"] = (
        monthly.credit_momentum.reindex(weekly.index, method="ffill").fillna(1)
    )
    vote_columns = ["breadth_week", "vix_curve_week", "variance_premium_week", "known_credit_target"]
    weekly["long_votes"] = weekly[vote_columns].sum(axis=1)
    weekly["consensus_week"] = binary_state(
        weekly.index, weekly.long_votes.le(1), weekly.long_votes.ge(3),
    )
    weekly["breadth_half_week"] = 0.5 + 0.5 * weekly.breadth_week
    targets = pd.concat([
        monthly[["credit_momentum", "excess_ridge_month", "vol_target_month"]],
        weekly[["breadth_week", "vix_curve_week", "variance_premium_week", "consensus_week", "breadth_half_week"]],
    ], axis=1, sort=True)
    return targets.loc[:, list(NEW_CANDIDATES)], monthly, weekly, ridge
