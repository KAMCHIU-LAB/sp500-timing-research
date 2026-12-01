"""Replay the frozen SPY rules on the S&P 500 launch-to-cutoff dataset."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import dataset


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
OUTPUT = ROOT / "results"
sys.path.insert(0, str(REFERENCE))
import previous
import signals
import transfer


BOUNDARY_1956 = pd.Timestamp("1956-12-31")
BOUNDARY_1962 = pd.Timestamp("1962-12-31")
BOUNDARY_1988 = pd.Timestamp("1988-01-04")
BOUNDARY_COMMON = pd.Timestamp("2008-01-31")
END = dataset.END
EPSILON = 1e-10
FULL = ("transfer_week", "transfer_month", "recovery_breakout_week", "vol_target_month")
RECENT = ("credit_momentum", "breadth_week", "vix_curve_week", "variance_premium_week",
          "excess_ridge_month", "consensus_week", "breadth_half_week")
NEW = (*FULL, *RECENT)
FULL_PHASES = (pd.Timestamp("1987-12-31"), pd.Timestamp("2006-11-30"))
COMMON_PHASES = (pd.Timestamp("2012-11-30"), pd.Timestamp("2019-12-31"))
CASES = {
    label: previous.SCENARIOS[label]
    for label in ("primary", "zero_cash", "cost20", "delay", "cost20_delay", "cost50")
}


def credit_history(panel, days, month_ends):
    matched = pd.concat([dataset.fred("DBAA"), dataset.fred("DAAA")], axis=1, sort=True).dropna()
    spread = matched.DBAA - matched.DAAA
    dates = pd.Series(days, index=days).shift(5).reindex(month_ends).dropna()
    row = spread.index.searchsorted(dates, side="right") - 1
    found = dates.iloc[np.flatnonzero(row >= 0)]
    observation = pd.Series(spread.index[row[row >= 0]], index=found.index)
    values = observation.map(spread).where((found - observation).le(pd.Timedelta(days=10)))
    result = values.reindex(month_ends)
    result.loc[panel.index] = panel.credit_pp
    return result, observation


def training_models():
    proxy, treasury = transfer.proxy_input()
    training = proxy.loc[:"1956-12-31"]
    month_ends = signals.month_ends_from_closed_archive(proxy)
    fitted, evidence = transfer.fit_proxies(training, treasury.loc[training.index], month_ends)
    if evidence.exit.max() >= dataset.LAUNCH:
        raise ValueError("A launch test label overlaps the evaluation window")
    old_states = pd.read_csv(REFERENCE / "state_estimates.csv", parse_dates=["last_training_exit"])
    frozen = {}
    for name, group in old_states.groupby("strategy"):
        frozen[name] = group.set_index("state")
    return fitted, frozen, evidence


def maturity(monthly, weekly, ridge):
    both_short = weekly[["sma200", "sma63", "vix", "vix3m"]].notna().all(axis=1)
    breadth = weekly[["sma200", "breadth"]].notna().all(axis=1)
    premium = weekly[["sma200", "variance_premium", "premium_q25", "premium_median"]].notna().all(axis=1)
    credit = monthly[["momentum12", "credit_change3", "sma10_month"]].notna().all(axis=1)
    consensus = credit.reindex(weekly.index, method="ffill").fillna(False) & both_short & breadth & premium
    valid = dict(
        credit_momentum=credit, breadth_week=breadth, vix_curve_week=both_short,
        variance_premium_week=premium, excess_ridge_month=ridge.forecast_log_margin_pct.notna(),
        consensus_week=consensus, breadth_half_week=breadth,
    )
    return {name: tests.index[tests][0] for name, tests in valid.items()}


def long_targets(price, models, warmup_until=None):
    month_ends = signals.month_ends_from_closed_archive(price)
    target = transfer.signal_targets(price, models, month_ends, warmup_until=warmup_until)
    rv63 = 100 * np.sqrt(252) * np.log(price).diff().rolling(63).std()
    vol_target = (15 / rv63.reindex(month_ends)).clip(0.5, 1).ffill().fillna(1)
    if warmup_until is not None:
        vol_target = vol_target.loc[warmup_until:]
    return pd.concat([target, vol_target.rename("vol_target_month")], axis=1, sort=True)


def make_targets(daily, fitted, frozen):
    price = daily.signal_tr_level
    days = price.index
    month_ends = signals.month_ends_from_closed_archive(price)
    old_panel, _, _, _ = previous.load_original()
    credit, source_day = credit_history(old_panel, days, month_ends)
    sectors, vix, vix3m = signals.market_inputs(REFERENCE, days)
    new, monthly, weekly, ridge = signals.derive(
        price, credit.to_frame("credit_pp"), daily.cash_annual_tbill_pct_lag2,
        sectors, vix, vix3m, month_ends=month_ends,
    )
    monthly["credit_fred_early_observation_date"] = source_day.reindex(monthly.index).where(
        monthly.index < old_panel.index[0]
    )
    monthly["credit_source"] = np.select(
        [monthly.index >= old_panel.index[0], monthly.credit_pp.notna()],
        ["frozen_previous_round", "moody_daily_fred_lag5"], default="unavailable",
    )
    live = new[[*RECENT]].copy()
    long = long_targets(price, fitted, warmup_until=BOUNDARY_1956).loc[:, list(FULL)]
    old_long = long_targets(price, frozen, warmup_until=BOUNDARY_1962).loc[:, list(FULL)]
    dates = maturity(monthly, weekly, ridge)
    return long, old_long, live, dates, monthly, weekly, ridge


def metrics(nav, start, end, first):
    section = nav.loc[start:end]
    initial = 1.0 if start == first else section.iloc[0]
    years = (end - start).days / 365.2425
    factor = section.iloc[-1] / initial
    return float(factor ** (1 / years) - 1), float((section / section.cummax().clip(lower=initial) - 1).min()), float(factor)


def episode_summary(account, hold, price, cash, orders, fee, start):
    spells = previous.completed_spells(account, hold)
    best = max(spells, key=lambda spell: spell[2]) if spells else None
    left = np.nan
    if best:
        first, last, _ = best
        counterfactual = orders.copy()
        counterfactual.loc[first:last] = 1
        adjusted = previous.replay(price, cash, counterfactual, fee, start)
        left = adjusted.nav.iloc[-1] / hold.nav.iloc[-1] - 1
        np.testing.assert_allclose(left, account.nav.iloc[-1] / hold.nav.iloc[-1] / best[2] - 1, atol=1e-10)
    return {
        "complete_spells": len(spells), "wins": sum(item[2] > 1 + EPSILON for item in spells),
        "best_start": best[0] if best else None, "best_end": best[1] if best else None,
        "best_factor": best[2] if best else np.nan, "relative_without_best": left,
    }


def replay(price, rate, targets, start, splits=(), cases=CASES):
    names = list(targets.columns)
    dates = price.index
    rows, spells = [], []
    main_nav = None
    windows_main = [("all", start, END)]
    keys = (start, *splits, END)
    if splits:
        windows_main += [(f"era{i + 1}", a, b) for i, (a, b) in enumerate(zip(keys[:-1], keys[1:]))]
    for scenario, case in cases.items():
        cash = previous.cash_factors(dates, rate, case.cash_discount)
        hold_orders = pd.Series(1.0, index=pd.DatetimeIndex([start]))
        hold = previous.replay(price, cash, hold_orders, case.fee, start)
        if scenario == "primary":
            main_nav = hold[["nav"]].rename(columns={"nav": "hold"})
        for name in ["hold", *names]:
            if name == "hold":
                ledger = hold
            else:
                orders = previous.schedule(targets[name].dropna(), dates, case.lag)
                ledger = previous.replay(price, cash, orders, case.fee, start)
            windows = windows_main if scenario == "primary" else [windows_main[0]]
            for window, a, b in windows:
                cagr, mdd, multiple = metrics(ledger.nav, a, b, start)
                hold_cagr, _, _ = metrics(hold.nav, a, b, start)
                part = ledger.loc[a:b]
                rows.append(dict(
                    case=scenario, candidate=name, window=window, start=a, end=b,
                    cagr=cagr, mdd=mdd, multiple=multiple, excess_cagr=cagr - hold_cagr,
                    buy_sell_events=int(part.trade.iloc[1:].ne(0).sum()),
                    average_stock_weight=part.stock.iloc[:-1].mean(),
                ))
            if scenario == "primary" and name != "hold":
                main_nav[name] = ledger.nav
                main_nav[name + "_weight"] = ledger.stock
                main_nav[name + "_target"] = ledger.target
                main_nav[name + "_trade"] = ledger.trade
                summary = episode_summary(ledger, hold, price, cash, orders, case.fee, start)
                spells.append(dict(candidate=name, **summary))
    return pd.DataFrame(rows), pd.DataFrame(spells).set_index("candidate"), main_nav


def bootstrap(primary, names):
    monthly_marks = primary.groupby(primary.index.to_period("M")).tail(1)
    pair = np.log(monthly_marks[names].div(monthly_marks.hold, axis=0)).diff().dropna()
    observed = pair.to_numpy()
    n = len(observed)
    means = observed.mean(axis=0)
    centered = observed - means
    intervals = pd.DataFrame({"annual_log_excess": 12 * means, "months": n}, index=names)
    for block in (12, 24):
        rng = np.random.default_rng(20261201)
        maxima = []
        for _ in range(80):
            starts = rng.integers(0, n, size=(100, (n + block - 1) // block))
            monthly = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
            maxima.append((12 * centered[monthly].mean(axis=1)).max(axis=1))
        intervals[f"lower{block}"] = 12 * means - np.quantile(np.concatenate(maxima), 0.95)
    return intervals


def evaluate_gates(table, spells, intervals):
    by_cost = table[table.window.eq("all")].pivot(index="candidate", columns="case", values="excess_cagr")
    by_era = table[table.window.str.startswith("era")].pivot(index="candidate", columns="window", values="excess_cagr")
    gates = pd.DataFrame(index=spells.index)
    for case in ("primary", "zero_cash", "cost20", "cost20_delay"):
        gates["wins_" + case] = by_cost[case] > EPSILON
    gates["wins_two_of_three_eras"] = by_era.gt(EPSILON).sum(axis=1) >= 2
    gates["has_five_completed_spells"] = spells.complete_spells >= 5
    gates["positive_without_best_spell"] = spells.relative_without_best > EPSILON
    gates["positive_both_simultaneous_lower_bounds"] = intervals[["lower12", "lower24"]].gt(EPSILON).all(axis=1)
    gates["passes"] = gates.all(axis=1)
    return gates


def main():
    for manifest in ("protocol.sha256", "input_hashes.txt"):
        dataset.verify_hashes(manifest)
    daily, _, _ = dataset.build()
    price = daily.total_return_level
    rate = daily.cash_annual_tbill_pct_lag2
    fitted, frozen, evidence = training_models()
    long, old_long, recent, availability, monthly, weekly, ridge = make_targets(daily, fitted, frozen)
    common = pd.concat([old_long, recent], axis=1, sort=True).loc[:, list(NEW)]
    eligible = pd.DataFrame([dict(candidate=name, first_mature_decision=date) for name, date in availability.items()])
    eligible["first_mature_execution"] = price.index[price.index.searchsorted(eligible.first_mature_decision, side="right")]
    if eligible.first_mature_execution.max() > BOUNDARY_COMMON:
        raise ValueError("Common start precedes the available supporting inputs")
    OUTPUT.mkdir(exist_ok=True)
    pd.concat([model.reset_index() for model in fitted.values()], ignore_index=True).to_csv(
        OUTPUT / "prelaunch_state_estimates.csv", index=False
    )
    evidence.to_csv(OUTPUT / "prelaunch_training_labels.csv", index=False)
    eligible.to_csv(OUTPUT / "candidate_coverage.csv", index=False)
    monthly.to_csv(OUTPUT / "monthly_support.csv", index_label="decision")
    weekly.to_csv(OUTPUT / "weekly_support.csv", index_label="decision")
    ridge.to_csv(OUTPUT / "excess_ridge_forecasts.csv", index_label="decision")
    long.to_csv(OUTPUT / "launch_targets.csv", index_label="decision")
    common.to_csv(OUTPUT / "common_targets.csv", index_label="decision")

    tables, all_spells, gate_result = [], [], {}
    scopes = (
        ("launch", price, long, dataset.LAUNCH, FULL_PHASES, CASES),
        ("common", price, common, BOUNDARY_COMMON, COMMON_PHASES, CASES),
        ("published_tr_1988", price, old_long, BOUNDARY_1988, (), CASES),
        ("frozen_1962_models", price, old_long[["transfer_week", "transfer_month"]], BOUNDARY_1962, (), CASES),
        ("launch_nyu_dividend_smoothing", daily.total_return_using_nyu_dividends_level,
         long, dataset.LAUNCH, (), {"primary": CASES["primary"]}),
        ("launch_price_signal_sensitivity", price, long_targets(
             daily.signal_unadjusted_then_sp500tr_level, fitted, warmup_until=BOUNDARY_1956),
         dataset.LAUNCH, (), {"primary": CASES["primary"]}),
    )
    for scope, mark, goals, start, splits, cases in scopes:
        table, spells, nav = replay(mark, rate, goals, start, splits, cases)
        tables.append(table.assign(scope=scope))
        all_spells.append(spells.assign(scope=scope).reset_index())
        if scope in {"launch", "common"}:
            names = list(goals.columns)
            intervals = bootstrap(nav, names)
            gates = evaluate_gates(table, spells, intervals)
            nav.to_csv(OUTPUT / f"{scope}_daily_ledger.csv", index_label="date")
            intervals.to_csv(OUTPUT / f"{scope}_bootstrap.csv", index_label="candidate")
            gates.to_csv(OUTPUT / f"{scope}_gates.csv")
            gate_result[scope] = gates.index[gates.passes].tolist()
    for name, date in availability.items():
        # Start at the first usable decision close, before it can execute.
        table, spells, _ = replay(price, rate, recent.loc[date:, [name]], date)
        tables.append(table.assign(scope="own_coverage_" + name))
        all_spells.append(spells.assign(scope="own_coverage_" + name).reset_index())

    metrics_table = pd.concat(tables, ignore_index=True)
    metrics_table.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.concat(all_spells, ignore_index=True).to_csv(OUTPUT / "spells.csv", index=False)
    result = {"date": END.date().isoformat(), "passing_historical_gates": gate_result, "prospective_count": 0}
    (OUTPUT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    relevant = metrics_table[
        metrics_table.scope.isin(["launch", "common", "published_tr_1988", "frozen_1962_models"])
        & metrics_table.case.eq("primary") & metrics_table.window.eq("all")
    ]
    print(relevant[["scope", "candidate", "cagr", "mdd", "excess_cagr"]].to_string(index=False))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
