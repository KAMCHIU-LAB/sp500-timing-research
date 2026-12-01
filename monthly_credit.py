"""Replay the two historical reporting-lag cases for monthly credit spreads."""

import json

import numpy as np
import pandas as pd

import backtest
import dataset
import signals


def main():
    dataset.verify_hashes("monthly_credit_freeze.sha256")
    daily, _, _ = dataset.build()
    signal = daily.signal_tr_level
    monthly = signal.groupby(signal.index.to_period("M")).tail(1)
    moving = monthly.rolling(10).mean()
    momentum = np.log(monthly / monthly.shift(12))
    raw = pd.concat([dataset.fred("AAA"), dataset.fred("BAA")], axis=1, sort=True).dropna()
    credit = (raw.BAA - raw.AAA).set_axis(raw.index.to_period("M"))
    if not credit.index.is_unique:
        raise ValueError("Expected one spread per calendar month")
    targets, details = {}, {}
    for lag in (1, 2):
        asof_month = monthly.index.to_period("M") - lag
        available = credit.reindex(asof_month).set_axis(monthly.index)
        change = available.diff(3)
        valid = available.notna() & change.notna() & momentum.notna() & moving.notna()
        if not valid.loc[dataset.LAUNCH:].all():
            raise ValueError("Required early credit inputs are missing")
        name = f"monthly_credit_lag{lag}"
        targets[name] = signals.binary_state(
            monthly.index, valid & momentum.lt(0) & change.ge(0.25),
            valid & (monthly.gt(moving) | change.le(0)),
        )
        details[name + "_asof_month"] = asof_month
        details[name + "_available_spread_pp"] = available
        details[name + "_change3_pp"] = change
    matrix = pd.DataFrame(targets)
    table, spells, nav = backtest.replay(
        daily.total_return_level, daily.cash_annual_tbill_pct_lag2, matrix, dataset.LAUNCH, backtest.FULL_PHASES,
    )
    canonical = pd.read_csv(backtest.OUTPUT / "launch_daily_ledger.csv", parse_dates=["date"], index_col="date")
    np.testing.assert_allclose(canonical.hold, nav.hold, atol=1e-9)
    family = canonical.join(nav[list(targets)])
    bounds = backtest.bootstrap(family, [*backtest.FULL, *targets])
    gates = backtest.evaluate_gates(table, spells, bounds)
    table.to_csv(backtest.OUTPUT / "monthly_credit_metrics.csv", index=False)
    spells.to_csv(backtest.OUTPUT / "monthly_credit_spells.csv")
    pd.DataFrame({**details, **targets}).to_csv(backtest.OUTPUT / "monthly_credit_targets.csv", index_label="decision")
    nav.to_csv(backtest.OUTPUT / "monthly_credit_ledger.csv", index_label="date")
    bounds.to_csv(backtest.OUTPUT / "monthly_credit_joint_bootstrap.csv", index_label="candidate")
    gates.to_csv(backtest.OUTPUT / "monthly_credit_gates.csv")
    decision = {"passes_by_lag": gates.index[gates.passes].tolist(), "robust_to_both_lags": bool(gates.passes.all())}
    (backtest.OUTPUT / "monthly_credit_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(table[table.case.eq("primary") & table.window.eq("all")][["candidate", "cagr", "excess_cagr"]].to_string(index=False))
    print(json.dumps(decision))


if __name__ == "__main__":
    main()
