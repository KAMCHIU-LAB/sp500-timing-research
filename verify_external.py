"""Independent source, accounting, resampling and decision audit of exported research files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW, DATA, RESULTS = (ROOT / name for name in ("raw", "data", "results"))
START, END = pd.Timestamp("1957-03-04"), pd.Timestamp("2026-11-30")
CASES = {"primary": (0.0005, 1), "zero_cash": (0.0005, 1), "cost20": (0.002, 1),
         "delay": (0.0005, 2), "cost20_delay": (0.002, 2), "cost50": (0.005, 1)}


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=3e-12)


def dated(folder, filename):
    return pd.read_csv(folder / filename, parse_dates=[0], index_col=0)


def chart(filename, symbol):
    source = json.loads((RAW / filename).read_text())["chart"]["result"][0]
    assert source["meta"]["symbol"] == symbol
    index = pd.to_datetime(source["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    values = source["indicators"]["quote"][0]["close"]
    return pd.Series([round(value, 2) for value in values], index=index.normalize().tz_localize(None)).loc[:END]


def audit_source():
    daily = dated(DATA, "sp500_daily_1957_to_latest.csv")
    monthly = dated(DATA, "sp500_monthly_1957_to_latest.csv")
    px = chart("spx_yahoo.json", "^GSPC")
    tr = chart("spxtr_yahoo.json", "^SP500TR")
    assert (daily.index[0], daily.index[-1]) == (START, END)
    assert daily.index.is_unique and daily.index.equals(px.loc[START:].index)
    same(daily.spx_close, px.loc[START:])
    assert tr.index[0] == pd.Timestamp("1988-01-04")
    assert daily.index[daily.sp500tr_published_return_mark].equals(tr.index[1:])
    same(daily.loc[tr.index, "sp500tr_published_close"], tr)

    sheet = pd.read_excel(RAW / "shiller.xls", sheet_name="Data", header=None, usecols="A,C")
    annualized = {}
    for month, dividend in sheet.itertuples(index=False, name=None):
        if isinstance(month, (int, float)) and pd.notna(month):
            annualized[round(month * 100)] = dividend
    sessions = px.groupby(px.index.to_period("M")).size()
    early = daily.index[1:daily.index.get_loc(tr.index[0]) + 1]
    previous = px.shift().loc[early]
    early_div = np.array([annualized[d.year * 100 + d.month] / 12 / sessions[d.to_period("M")] for d in early])
    early_factor = (px.loc[early] + early_div) / previous
    observed = tr.pct_change().dropna().add(1)
    factors = np.r_[1, early_factor, observed]
    same(daily.total_return_factor, factors)
    same(daily.total_return_level, 100 * np.cumprod(factors))
    historical = px.loc[:tr.index[0]].iloc[1:]
    releases = historical.index.to_period("M") - 6
    signal_points = np.array([annualized[p.year * 100 + p.month] / (12 * 21) for p in releases])
    signal_factors = (historical + signal_points) / px.shift().loc[historical.index]
    signal = pd.concat([pd.Series(1.0, index=px.index[:1]), signal_factors, observed]).cumprod()
    same(daily.signal_tr_level, 100 * signal.loc[START:] / signal.at[START])
    groups = daily.groupby(daily.index.to_period("M"))
    assert monthly.index.equals(groups.tail(1).index)
    same(monthly.total_return + 1, groups.total_return_factor.prod())
    same(monthly.cash_factor, groups.cash_factor_main.prod())
    same(monthly.day_count, groups.size())
    same(monthly.published_total_return_days, groups.sp500tr_published_return_mark.sum())

    discount = dated(RAW, "DTB3.csv").iloc[:, 0].dropna()
    coupon = dated(RAW, "DGS3MO.csv").iloc[:, 0].dropna()
    effective = ((1 - discount * 91 / 36000) ** (-365 / 91) - 1) * 100
    rates = pd.concat([coupon, effective]).groupby(level=0, sort=True).first()
    previous_session = px.index.to_series().shift(2).loc[daily.index]
    source_dates = rates.index[rates.index.searchsorted(previous_session, side="right") - 1]
    assert source_dates.equals(pd.DatetimeIndex(daily.cash_rate_quote_date))
    assert (previous_session.to_numpy() - source_dates.to_numpy()).max() <= np.timedelta64(14, "D")
    annual_rate = rates.loc[source_dates].to_numpy()
    same(daily.cash_annual_tbill_pct_lag2, annual_rate)
    days = daily.index.to_series().diff().dt.days.fillna(0).to_numpy()
    cash = (1 + np.maximum(annual_rate - 0.50, 0) / 100) ** (days / 365)
    same(daily.cash_factor_main, cash)
    return daily, px.index, signal


def orders_for(targets, calendar, dates, lag):
    orders = pd.DataFrame(index=calendar, columns=["hold", *targets.columns], dtype=float)
    orders.loc[dates[0], "hold"] = 1.0
    for name in targets:
        decisions = targets[name].dropna()
        assert decisions.index.isin(calendar).all()
        pos = calendar.get_indexer(decisions.index) + lag
        use = pos < len(calendar)
        orders.loc[calendar[pos[use]], name] = decisions.to_numpy()[use]
    known = orders.loc[:dates[0]].ffill().iloc[-1].fillna(1)
    orders = orders.loc[dates].copy()
    orders.iloc[0] = known
    return orders


def account(primary, orders, fee, free_cash):
    prices = primary.total_return_level.to_numpy()
    interest = primary.cash_factor_main.to_numpy()
    shape = orders.shape
    nav, weight, trade = (np.zeros(shape) for _ in range(3))
    shares = np.zeros(shape[1])
    cash = np.ones(shape[1])
    for i, goals in enumerate(orders.to_numpy()):
        if i and not free_cash:
            cash *= interest[i]
        stock = shares * prices[i]
        before = cash + stock
        valid = np.isfinite(goals)
        change = valid & (abs(goals * before - stock) > before * 1e-12)
        # Solve V_after + fee * |w * V_after - stock_before| = V_before.
        w = goals[change]
        side = np.sign(w * before[change] - stock[change])
        after = (before[change] + side * fee * stock[change]) / (1 + side * fee * w)
        shares[change] = w * after / prices[i]
        cash[change] = (1 - w) * after
        trade[i, change] = (w * after - stock[change]) / before[change]
        equity = shares * prices[i]
        nav[i] = cash + equity
        weight[i] = equity / nav[i]
    return tuple(pd.DataFrame(x, index=orders.index, columns=orders.columns) for x in (nav, weight, trade))


def bounds(nav):
    rel = np.log(nav.iloc[:, 1:].div(nav.hold, axis=0).resample("ME").last()).diff().dropna().to_numpy()
    n = len(rel)
    annual = rel.mean(axis=0) * 12
    result = {"annual_log_excess": annual, "months": [n] * len(annual)}
    centered = rel - rel.mean(axis=0)
    prefix = np.vstack([np.zeros(len(annual)), np.tile(centered, (2, 1)).cumsum(axis=0)])
    for length in (12, 24):
        offsets = np.arange(n)
        full = prefix[offsets + length] - prefix[offsets]
        rem = n % length
        partial = prefix[offsets + rem] - prefix[offsets]
        rng = np.random.default_rng(20261201)
        starts = rng.integers(0, n, size=(8000, (n + length - 1) // length))
        # Sum blocks directly. Only the last block can be truncated.
        noise = full[starts[:, :n // length]].sum(axis=1)
        if rem:
            noise += partial[starts[:, -1]]
        critical = np.quantile((noise * (12 / n)).max(axis=1), .95)
        result[f"lower{length}"] = annual - critical
    return pd.DataFrame(result, index=nav.columns[1:])


def audit_monthly_decisions(signal):
    saved = dated(RESULTS, "monthly_credit_targets.csv")
    monthly = signal.groupby(signal.index.to_period("M")).tail(1)
    credit = dated(RAW, "BAA.csv").BAA - dated(RAW, "AAA.csv").AAA
    credit.index = credit.index.to_period("M")
    assert saved.index.equals(monthly.index)
    for lag in (1, 2):
        name = f"monthly_credit_lag{lag}"
        month = monthly.index.to_period("M") - lag
        spread = credit.reindex(month).set_axis(monthly.index)
        change = spread - spread.shift(3)
        assert (saved[name + "_asof_month"] == month.astype(str)).all()
        same(saved[name + "_available_spread_pp"], spread)
        same(saved[name + "_change3_pp"], change)
        history = monthly.to_numpy()
        expected = np.ones(len(history))
        for i in range(12, len(history)):
            expected[i] = expected[i - 1]
            if not np.isfinite(change.iloc[i]):
                continue
            if expected[i - 1] == 1 and history[i] < history[i - 12] and change.iloc[i] >= .25:
                expected[i] = 0
            elif expected[i - 1] == 0 and (history[i] > history[i - 9:i + 1].mean() or change.iloc[i] <= 0):
                expected[i] = 1
        same(saved[name], expected)


def audit_window(scope, daily, calendar, metrics, spells):
    supplement = scope == "monthly_credit"
    ledger = dated(RESULTS, f"{scope}_ledger.csv" if supplement else f"{scope}_daily_ledger.csv")
    inputs = dated(RESULTS, f"{scope}_targets.csv")
    if supplement:
        inputs = inputs[["monthly_credit_lag1", "monthly_credit_lag2"]]
    start = pd.Timestamp("2008-01-31") if scope == "common" else START
    primary = daily.loc[start:]
    assert ledger.index.equals(primary.index)
    assert inputs.columns.is_unique and len(inputs.columns) == {"launch": 4, "common": 11, "monthly_credit": 2}[scope]
    gates = pd.read_csv(RESULTS / f"{scope}_gates.csv", index_col=0)
    wins = {}
    for case, (fee, lag) in CASES.items():
        orders = orders_for(inputs, calendar, primary.index, lag)
        nav, weight, trade = account(primary, orders, fee, case == "zero_cash")
        records = metrics[(metrics.scope == scope) & (metrics.case == case)]
        for record in records.itertuples():
            name = record.candidate
            a, b = pd.Timestamp(record.start), pd.Timestamp(record.end)
            window = nav.loc[a:b, name]
            base = 1 if a == start else window.iloc[0]
            total = window.iloc[-1] / base
            years = (b - a).days / 365.2425
            compound = total ** (1 / years) - 1
            hold = nav.loc[b, "hold"] / (1 if a == start else nav.loc[a, "hold"])
            dd = window / np.maximum.accumulate(np.maximum(window, base)) - 1
            same([total, compound, dd.min(), compound - (hold ** (1 / years) - 1),
                  weight.loc[a:b, name].iloc[:-1].mean()],
                 [record.multiple, record.cagr, record.mdd, record.excess_cagr, record.average_stock_weight])
            assert trade.loc[a:b, name].iloc[1:].ne(0).sum() == record.buy_sell_events
            wins[case, record.window, name] = record.excess_cagr > 1e-10
        if case != "primary":
            continue
        same(nav, ledger[nav.columns])
        targets = orders.ffill()
        family = nav
        bootstrap_file = f"{scope}_bootstrap.csv"
        if supplement:
            launch = dated(RESULTS, "launch_daily_ledger.csv")
            canonical = dated(RESULTS, "launch_targets.csv")
            family = launch[["hold", *canonical.columns]].join(nav[inputs.columns])
            bootstrap_file = "monthly_credit_joint_bootstrap.csv"
        base_bounds = bounds(family)
        published = pd.read_csv(RESULTS / bootstrap_file, index_col=0)
        same(base_bounds, published.loc[base_bounds.index, base_bounds.columns])
        for name in inputs:
            same(weight[name], ledger[name + "_weight"])
            same(trade[name], ledger[name + "_trade"])
            same(targets[name], ledger[name + "_target"])
            ratio = nav[name] / nav.hold
            low = targets[name].lt(1).to_numpy()
            edges = np.flatnonzero(np.diff(low.astype(int)) != 0) + 1
            entry = None
            episodes = []
            for pos in edges:
                if low[pos]:
                    entry = pos
                elif entry is not None:
                    episodes.append((ratio.iloc[pos] / ratio.iloc[entry - 1], entry, pos))
                    entry = None
            row = spells.loc[(scope, name)]
            assert len(episodes) == row.complete_spells
            assert sum(f > 1 + 1e-10 for f, _, _ in episodes) == row.wins
            if episodes:
                best, i, j = max(episodes, key=lambda e: e[0])
                same([best, ratio.iloc[-1] / best - 1], [row.best_factor, row.relative_without_best])
                assert (nav.index[i], nav.index[j]) == (pd.Timestamp(row.best_start), pd.Timestamp(row.best_end))
    for name in inputs:
        row = spells.loc[(scope, name)]
        checks = [wins[c, "all", name] for c in ("primary", "zero_cash", "cost20", "cost20_delay")]
        checks += [sum(wins["primary", f"era{i}", name] for i in (1, 2, 3)) >= 2,
                   row.complete_spells >= 5, row.relative_without_best > 1e-10,
                   base_bounds.loc[name, ["lower12", "lower24"]].min() > 1e-10]
        assert gates.loc[name].tolist() == checks + [all(checks)]
    return {"sessions": len(primary), "strategies": len(inputs.columns), "scenarios": len(CASES),
            "passed": list(gates.index[gates.passes])}


def main():
    daily, calendar, signal = audit_source()
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    spells = pd.read_csv(RESULTS / "spells.csv").set_index(["scope", "candidate"])
    labels = pd.read_csv(RESULTS / "prelaunch_training_labels.csv")
    for column in ("decision", "entry", "exit"):
        labels[column] = pd.to_datetime(labels[column])
    assert (labels.decision < labels.entry).all() and (labels.entry < labels.exit).all()
    assert labels.exit.max() <= pd.Timestamp("1956-12-31")
    summary = {scope: audit_window(scope, daily, calendar, metrics, spells) for scope in ("launch", "common")}
    reported = json.loads((RESULTS / "decision.json").read_text())
    assert reported["passing_historical_gates"] == {scope: case["passed"] for scope, case in summary.items()}
    audit_monthly_decisions(signal)
    supplement_metrics = pd.read_csv(RESULTS / "monthly_credit_metrics.csv").assign(scope="monthly_credit")
    supplement_spells = pd.read_csv(RESULTS / "monthly_credit_spells.csv").assign(scope="monthly_credit")
    supplement = audit_window(
        "monthly_credit", daily, calendar, supplement_metrics, supplement_spells.set_index(["scope", "candidate"]),
    )
    reported = json.loads((RESULTS / "monthly_credit_decision.json").read_text())
    assert reported["passes_by_lag"] == supplement["passed"]
    assert reported["robust_to_both_lags"] == (len(supplement["passed"]) == 2)
    summary["monthly_credit"] = supplement
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
