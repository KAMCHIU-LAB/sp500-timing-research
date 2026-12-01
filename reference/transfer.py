"""Pre-SPY training and transparent time-period transfer to three binary rules."""

import csv
from io import StringIO
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

import previous
import signals
import study


ROOT = study.ROOT
TRAIN_FIRST = "1930-01-01"
TRAIN_LAST = "1962-12-31"
PROXY_SPLIT = "1977-12-31"
PROXY_LAST = "1992-12-31"
NEW = ("transfer_week", "transfer_month", "recovery_breakout_week")
ALL = (*study.CANDIDATES, *NEW)


def proxy_input():
    with ZipFile(ROOT / "inputs" / "french_daily.zip") as archive:
        raw = archive.read(archive.namelist()[0]).decode("utf-8-sig")
    rows = []
    for row in csv.reader(StringIO(raw)):
        date = row[0].strip() if row else ""
        if len(row) == 5 and len(date) == 8 and date.isdigit():
            rows.append((date, float(row[1]), float(row[4])))
    frame = pd.DataFrame(rows, columns=["day", "excess", "cash"])
    frame["day"] = pd.to_datetime(frame.day, format="%Y%m%d")
    frame = frame.set_index("day").loc[:PROXY_LAST] / 100
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Invalid proxy dates")
    if not np.isfinite(frame).all().all() or frame.le(-0.99).any().any():
        raise ValueError("Invalid proxy factors")
    return (1 + frame.sum(axis=1)).cumprod().rename("price"), frame.cash.add(1)


def build_features(price, month_ends):
    days = price.index
    sma200 = price.rolling(200).mean()
    v = 100 * np.sqrt(252) * np.log(price).diff().rolling(63).std()
    short_ret = price.pct_change(21)
    weekly = price.groupby(days.to_period("W-FRI")).tail(1)
    weekly = weekly.loc[weekly.index.to_period("W-FRI").end_time.normalize() <= days[-1]]
    monthly = price.loc[days.intersection(month_ends)]
    month_ma = monthly.rolling(10).mean()
    month_ret = monthly.pct_change()

    def state(ma, change, vol, reference):
        code = reference.lt(ma).astype(int) + 2 * change.lt(0).astype(int) + 4 * vol.ge(20).astype(int)
        return code.where(ma.notna() & change.notna() & vol.notna())

    features = {
        "transfer_week": state(sma200.reindex(weekly.index), short_ret.reindex(weekly.index),
                               v.reindex(weekly.index), weekly),
        "transfer_month": state(month_ma, month_ret, v.reindex(monthly.index), monthly),
    }
    breakout = pd.DataFrame({
        "close": weekly,
        "sma200": sma200.reindex(weekly.index),
        "previous_low20": price.shift().rolling(20).min().reindex(weekly.index),
        "previous_high10": price.shift().rolling(10).max().reindex(weekly.index),
    })
    return features, breakout


def fit_proxies(price, cash, month_ends):
    features, _ = build_features(price, month_ends)
    daily_log_margin = np.log(price) - np.log(cash).cumsum()
    next_day = pd.Series(price.index, index=price.index).shift(-1)
    models, observations = {}, []
    for name, k in (("transfer_week", 52), ("transfer_month", 24)):
        state = features[name]
        entry = next_day.reindex(state.index)
        end = entry.shift(-1)
        labels = 100 * (end.map(daily_log_margin) - entry.map(daily_log_margin))
        eligible = labels.loc[TRAIN_FIRST:].where(end.le(pd.Timestamp(TRAIN_LAST))).dropna()
        eligible = eligible.loc[state.loc[eligible.index].notna()]
        mean = eligible.mean()
        records = []
        for code in range(8):
            subset = eligible.loc[state.loc[eligible.index].eq(code)]
            shrunk = (subset.sum() + k * mean) / (len(subset) + k)
            records.append(dict(strategy=name, state=code, count=len(subset), pool_mean=mean,
                                prior_count=k, observed_mean=subset.mean(), shrunk_mean=shrunk,
                                last_training_exit=end.loc[eligible.index].max()))
        models[name] = pd.DataFrame(records).set_index("state")
        observations.extend(dict(strategy=name, decision=date, entry=entry[date], exit=end[date],
                                 state=int(state[date]), label=label) for date, label in eligible.items())
    return models, pd.DataFrame(observations)


def signal_targets(price, models, month_ends, warmup_until=None):
    features, breakout = build_features(price, month_ends)
    threshold = 100 * np.log((1 + previous.BASE_FEE) / (1 - previous.BASE_FEE))
    targets = {}
    for name, model in models.items():
        state = features[name]
        if warmup_until is not None:
            state = state.loc[warmup_until:]
        forecast = state.map(model.shrunk_mean)
        targets[name] = signals.binary_state(
            state.index, forecast.lt(-threshold), forecast.gt(threshold)
        )
    if warmup_until is not None:
        breakout = breakout.loc[warmup_until:]
    enter = breakout.close.gt(breakout.sma200) | breakout.close.gt(breakout.previous_high10)
    exit_now = breakout.close.lt(breakout.sma200) & breakout.close.lt(breakout.previous_low20)
    valid = breakout.notna().all(axis=1)
    targets["recovery_breakout_week"] = signals.binary_state(
        breakout.index, valid & exit_now, valid & enter,
    )
    return pd.DataFrame(targets).sort_index()


def cash_and_stock_replays(price, cash, target, fee, lag, start):
    days = price.index
    orders = {c: previous.schedule(target[c].dropna(), days, lag) for c in NEW}
    orders["hold"] = pd.Series(1.0, index=pd.DatetimeIndex([start]))
    ledgers = {c: previous.replay(price, cash, event, fee, start) for c, event in orders.items()}
    return orders, ledgers


def proxy_trial(price, cash, models):
    days = price.index
    start, mid, end = days[days.searchsorted(pd.to_datetime([TRAIN_LAST, PROXY_SPLIT, PROXY_LAST]), side="right") - 1]
    targets = signal_targets(price, models, signals.month_ends_from_closed_archive(price), warmup_until=start)
    rows = []
    for name, factors in (("archived_rf", cash), ("zero_cash", cash * 0 + 1)):
        _, values = cash_and_stock_replays(price, factors, targets, previous.BASE_FEE, 1, start)
        for window, a, b in (("all", start, end), ("early", start, mid), ("late", mid, end)):
            base = previous.metrics(values["hold"].nav, a, b, start)["cagr"]
            for c, path in values.items():
                stat = previous.metrics(path.nav, a, b, start)
                rows.append(dict(scenario=name, candidate=c, window=window, **stat, excess=stat["cagr"] - base))
    return pd.DataFrame(rows)


def spy_trial(price, rate, models):
    start, end = study.START, study.END
    targets = signal_targets(price, models, signals.month_ends_from_closed_archive(price))
    price_in_sample = price.loc[start:]
    primary = pd.read_csv(ROOT / "results" / "ledger_primary.csv", index_col="date", parse_dates=True)
    compare = primary[["price", "cash_factor"]]
    if not compare.index.equals(price_in_sample.index):
        raise ValueError("Legacy and new calendars differ")
    np.testing.assert_allclose(compare.price, price_in_sample, rtol=1e-14)
    rows, spells, details, diagnostics = [], [], [], []
    for scenario, case in previous.SCENARIOS.items():
        cash = previous.cash_factors(price.index, rate, case.cash_discount)
        orders, ledgers = cash_and_stock_replays(price, cash, targets, case.fee, case.lag, start)
        hold = ledgers["hold"]
        for c, path in ledgers.items():
            windows = [("all", start, end)]
            if scenario == "primary":
                windows.extend(previous.SEGMENTS)
            for window, a, b in windows:
                base = previous.metrics(hold.nav, a, b, start)["cagr"]
                stat = previous.metrics(path.nav, a, b, start)
                rows.append(dict(scenario=scenario, candidate=c, window=window, **stat,
                                 excess=stat["cagr"] - base,
                                 rebalances=int(path.trade.loc[a:b].iloc[1:].ne(0).sum()),
                                 avg_stock=path.stock.loc[a:b].iloc[:-1].mean()))
            if scenario == "primary" and c != "hold":
                stats, episodes = study.spell_summary(c, orders[c], path, hold, price, cash, case.fee)
                spells.append(stats)
                details.extend(episodes)
                diagnostics.append(study.timing_diagnostics(c, path, hold, compare))
                primary[c] = path.nav
                primary[c + "_trade"] = path.trade
                primary[c + "_stock"] = path.stock
                primary[c + "_target"] = path.target
        if scenario == "primary":
            np.testing.assert_allclose(hold.nav, primary.hold, rtol=1e-14)
    return (pd.DataFrame(rows), pd.DataFrame(spells).set_index("candidate"), primary, targets,
            pd.DataFrame(details), pd.DataFrame(diagnostics))


def main():
    for filename in ("protocol.sha256", "inputs.sha256", "transfer_freeze.sha256"):
        study.verify_manifest(filename)
    proxy, historical_cash = proxy_input()
    train_proxy = proxy.loc[:TRAIN_LAST]
    models, evidence = fit_proxies(
        train_proxy, historical_cash.loc[train_proxy.index], signals.month_ends_from_closed_archive(proxy),
    )
    early = proxy_trial(proxy, historical_cash, models)
    _, price, _, _ = previous.load_original()
    rate, _, _ = previous.external_series(price)
    spy, spells, primary, targets, details, diagnostics = spy_trial(price, rate, models)
    bounds = study.simultaneous_bounds(primary, ALL)
    gates = study.apply_gates(spy, spells, bounds, NEW)
    early_primary = early.loc[early.window.eq("all")].pivot(index="candidate", columns="scenario", values="excess")
    gates["passes_spy_gates"] = gates.pop("passes")
    gates["both_proxy_cash_cases_win"] = early_primary.loc[list(NEW)].gt(study.TOLERANCE).all(axis=1)
    gates["passes"] = gates["passes_spy_gates"] & gates["both_proxy_cash_cases_win"]
    output = ROOT / "transfer_results"
    output.mkdir(exist_ok=True)
    weights = primary[[*NEW, *[c + suffix for c in NEW for suffix in ("_stock", "_trade", "_target")]]]
    state_estimates = pd.concat([model.reset_index() for model in models.values()], ignore_index=True)
    for file, frame, include_index in (
        ("state_estimates", state_estimates, False), ("training_labels", evidence, False),
        ("actual_spy", spy, False), ("early_proxy", early, False), ("spells", spells, True),
        ("episodes", details, False), ("diagnostics", diagnostics, False), ("targets", targets, True),
        ("ledger", weights, True), ("bootstrap_all20", bounds, True), ("gates", gates, True),
    ):
        frame.to_csv(output / f"{file}.csv", index=include_index)
    decision = {
        "training_most_recent_allowed_exit": TRAIN_LAST,
        "paper_passes": gates.index[gates.passes].tolist(),
        "prospective_count": 0,
    }
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(spy[(spy.window == "all") & (spy.scenario == "primary")][
        ["candidate", "cagr", "excess", "max_drawdown"]
    ].to_string(index=False))
    print(gates.to_string())
    print(json.dumps(decision))


if __name__ == "__main__":
    main()
