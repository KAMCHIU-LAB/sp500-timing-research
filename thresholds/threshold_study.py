"""Replay fixed exit thresholds and extract like-for-like historical windows."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
BASE = OUT.parent
sys.path.insert(0, str(BASE))

import backtest
import dataset
import previous
import signals


THRESHOLDS_BP = (25, 35, 50, 75, 100)
SOURCES = ("monthly_lag1", "monthly_lag2", "daily_credit")
LAUNCH, END = dataset.LAUNCH, dataset.END
MAIN_CASES = ("primary", "zero_cash", "cost20", "cost20_delay")
CASES = {case: backtest.CASES[case] for case in MAIN_CASES} | {"no_fee": previous.Scenario(0, 1, .50)}


def archived(file):
    frame = pd.read_csv(BASE / "results" / file, parse_dates=[0], index_col=0)
    return frame.set_axis(frame.index.as_unit("s"), axis="index")


def signals_by_threshold(daily):
    close = daily.signal_tr_level
    monthly = close.groupby(close.index.to_period("M")).tail(1)
    momentum = np.log(monthly / monthly.shift(12))
    moving = monthly.rolling(10).mean()
    raw = pd.concat([dataset.fred("AAA"), dataset.fred("BAA")], axis=1).dropna()
    observations = (raw.BAA - raw.AAA).set_axis(raw.index.to_period("M"))
    old_panel, _, _, _ = previous.load_original()
    daily_credit, _ = backtest.credit_history(old_panel, close.index, monthly.index)
    published = {
        "monthly_lag1": observations.reindex(monthly.index.to_period("M") - 1).set_axis(monthly.index),
        "monthly_lag2": observations.reindex(monthly.index.to_period("M") - 2).set_axis(monthly.index),
        "daily_credit": daily_credit,
    }
    credits, rounded, context = {}, {}, {}
    for source in SOURCES:
        change = published[source].diff(3)
        valid = moving.notna() & momentum.notna() & change.notna()
        exit_allowed = valid & momentum.lt(0)
        enter = valid & (monthly.gt(moving) | change.le(0))
        context[source] = change
        for bp in THRESHOLDS_BP:
            name = f"{source}_{bp}"
            credits[name] = signals.binary_state(monthly.index, exit_allowed & change.ge(bp / 100), enter)
            rounded[name] = signals.binary_state(
                monthly.index, exit_allowed & (change * 100).round(8).ge(bp), enter,
            )
    targets = pd.DataFrame(credits)
    prior_monthly = archived("monthly_credit_targets.csv")
    prior_daily = archived("monthly_support.csv").credit_momentum
    for name, reference in {
        "monthly_lag1_25": prior_monthly.monthly_credit_lag1,
        "monthly_lag2_25": prior_monthly.monthly_credit_lag2,
        "daily_credit_25": prior_daily,
    }.items():
        pd.testing.assert_series_equal(targets[name], reference, check_names=False)
    return targets, pd.DataFrame(rounded), pd.DataFrame(context)


def window_dates(calendar, daily_start):
    starts = {years: calendar.asof(END - pd.DateOffset(years=years)) for years in (50, 20, 10)}
    requested = {"launch": (LAUNCH, END), **{f"years{n}": (d, END) for n, d in starts.items()}}
    disjoint = {
        "1957_1976": (LAUNCH, starts[50]), "1976_2006": (starts[50], starts[20]),
        "2006_2016": (starts[20], starts[10]), "2016_2026": (starts[10], END),
    }
    return requested, disjoint, {"daily_coverage": (daily_start, END)}


def measure(account, hold, a, b, first, hold_start):
    cagr, mdd, multiplier = backtest.metrics(account.nav, a, b, first)
    base, _, base_multiplier = backtest.metrics(hold.nav, a, b, hold_start)
    sliced = account.loc[a:b]
    orders = sliced.trade.iloc[1:]
    return {
        "cagr": cagr, "mdd": mdd, "multiple": multiplier, "excess_cagr": cagr - base,
        "relative_end": multiplier / base_multiplier - 1,
        "buy_count": int(orders.gt(0).sum()), "sell_count": int(orders.lt(0).sum()),
        "operations": int(orders.ne(0).sum()), "one_way_turnover": orders.abs().sum(),
        "average_stock_weight": sliced.stock.iloc[:-1].mean(),
    }


def leave_best_out(account, hold, a, b, relative):
    spells = previous.completed_spells(account.loc[a:b], hold.loc[a:b])
    best_a, best_b, best_factor = max(spells, key=lambda row: row[2]) if spells else (None, None, np.nan)
    return {
        "complete_spells": len(spells), "winning_spells": sum(r[2] > 1 + 1e-10 for r in spells),
        "best_exit": best_a, "best_reentry": best_b, "best_relative_factor": best_factor,
        "relative_end_without_best": (1 + relative) / best_factor - 1,
    }


def report_bootstrap(nav, label):
    names = list(nav.columns.drop("hold"))
    paired = pd.DataFrame({"hold": 1.0}, index=nav.index)
    for name in names:
        source, bp = name.rsplit("_", 1)
        if bp != "25":
            paired[name] = nav[name] / nav[f"{source}_25"]
    return pd.concat(
        [
            backtest.bootstrap(nav, names).assign(comparison="hold"),
            backtest.bootstrap(paired, list(paired.columns.drop("hold"))).assign(comparison="original_25"),
        ],
        names=["candidate"],
    ).assign(family=label)


def rolling_windows(account, hold, name, first, calendar):
    for end_year in range(first.year + 10, END.year + 1):
        nominal_end = END.replace(year=end_year)
        a, b = (calendar.asof(day) for day in (nominal_end.replace(year=end_year - 10), nominal_end))
        if a >= first:
            yield {
                "candidate": name, "start": a, "end": b,
                **measure(account, hold, a, b, first, LAUNCH),
            }


def main():
    for manifest in ("protocol.sha256", "input_hashes.txt", "monthly_credit_freeze.sha256"):
        dataset.verify_hashes(manifest)
    daily, _, _ = dataset.build()
    price, rate = daily.total_return_level, daily.cash_annual_tbill_pct_lag2
    coverage = pd.read_csv(BASE / "results" / "candidate_coverage.csv", index_col="candidate",
                           parse_dates=["first_mature_decision"])
    daily_start = coverage.at["credit_momentum", "first_mature_decision"]
    windows, segments, own = window_dates(price.index, daily_start)
    credit, rounded, context = signals_by_threshold(daily)
    first = {name: daily_start if name.startswith("daily_credit_") else LAUNCH for name in credit}
    launch = archived("launch_targets.csv")
    recent = archived("common_targets.csv").loc[:, list(backtest.RECENT)].drop(columns="credit_momentum")
    for name in recent:
        first[name] = coverage.at[name, "first_mature_decision"]
        recent.loc[recent.index < first[name], name] = np.nan
    first.update(dict.fromkeys(launch.columns, LAUNCH))
    targets = pd.concat([credit, launch, recent], axis=1, sort=True)
    rows, spells, trades, bootstrap, rolling, precision = [], [], [], [], [], []
    for label, case in CASES.items():
        cash = previous.cash_factors(price.index, rate, case.cash_discount)
        benchmarks = {
            start: previous.replay(price, cash, pd.Series(1.0, index=pd.DatetimeIndex([start])), case.fee, start)
            for start in (LAUNCH, daily_start)
        }
        common_nav = pd.DataFrame({"hold": benchmarks[LAUNCH].nav})
        daily_nav = pd.DataFrame({"hold": benchmarks[daily_start].nav})
        candidates = targets.columns if label == "primary" else credit.columns
        report_windows = windows | segments | own
        for window, (a, b) in report_windows.items():
            hold_start = daily_start if window == "daily_coverage" else LAUNCH
            hold = benchmarks[hold_start]
            rows.append(dict(case=label, candidate="hold", window=window, start=a, end=b,
                             **measure(hold, hold, a, b, hold_start, hold_start)))
        for name in candidates:
            start = first[name]
            is_credit = name in credit
            target = targets[name].dropna()
            schedule = previous.schedule(target, price.index, case.lag)
            account = previous.replay(price, cash, schedule, case.fee, start)
            for window, (a, b) in report_windows.items():
                if a < start or (window == "daily_coverage" and not name.startswith("daily_credit_")):
                    continue
                hold_start = daily_start if window == "daily_coverage" else LAUNCH
                hold = benchmarks[hold_start]
                result = measure(account, hold, a, b, start, hold_start)
                rows.append(dict(case=label, candidate=name, window=window, start=a, end=b, **result))
                if label == "primary" and is_credit:
                    spells.append(dict(candidate=name, window=window,
                                       **leave_best_out(account, hold, a, b, result["relative_end"])))
            if label != "primary" or not is_credit:
                continue
            nav = daily_nav if start == daily_start else common_nav
            nav[name] = account.nav
            changed = account.trade.iloc[1:].ne(0)
            linked = pd.Series(target.index[:len(schedule)], index=schedule.index)
            book = account.iloc[1:].loc[changed, ["target", "trade", "nav"]].copy()
            book.insert(0, "decision", linked.reindex(book.index))
            source = name.rsplit("_", 1)[0]
            book["credit_change_pp"] = book.decision.map(context[source])
            trades.append(book.assign(candidate=name))
            rolling.extend(rolling_windows(account, benchmarks[LAUNCH], name, start, price.index))
            alternate = rounded[name]
            corrected = previous.replay(price, cash, previous.schedule(alternate, price.index, case.lag), case.fee, start)
            for window, (a, b) in (windows | own).items():
                if a < start or (window == "daily_coverage" and start != daily_start):
                    continue
                hold_start = daily_start if window == "daily_coverage" else LAUNCH
                hold = benchmarks[hold_start]
                corrected_metrics = measure(corrected, hold, a, b, start, hold_start)
                original_metrics = measure(account, hold, a, b, start, hold_start)
                precision.append(dict(
                    candidate=name, window=window,
                    differing_target_months=int(alternate.loc[a:b].ne(credit[name].loc[a:b]).sum()),
                    cagr_delta=corrected_metrics["cagr"] - original_metrics["cagr"],
                    operation_delta=corrected_metrics["operations"] - original_metrics["operations"],
                ))
        if label == "primary":
            bootstrap = [
                report_bootstrap(common_nav, "monthly_from_1957"),
                report_bootstrap(daily_nav, "daily_from_1986"),
            ]
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "区间绩效.csv", index=False)
    pd.DataFrame(spells).to_csv(OUT / "剔除最佳减仓.csv", index=False)
    pd.concat(trades).to_csv(OUT / "信用策略成交.csv", index_label="execution")
    pd.DataFrame(rolling).to_csv(OUT / "滚动十年.csv", index=False)
    pd.DataFrame(precision).to_csv(OUT / "门槛舍入敏感性.csv", index=False)
    pd.concat(bootstrap).to_csv(OUT / "区块抽样下界.csv", index_label="candidate")
    original = summary.query("case == 'primary' and window in @windows").pivot(
        index="candidate", columns="window", values="cagr",
    )
    print((original[list(windows)] * 100).round(4).to_string())


if __name__ == "__main__":
    main()
