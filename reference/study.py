"""Execute the preregistered SPY/cash study with the original execution ledger."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import previous
import signals


ROOT = Path(__file__).resolve().parent
START, END = previous.START, previous.END
OVERLAP = pd.Timestamp("2008-01-31")
CANDIDATES = (*previous.CANDIDATES, *signals.NEW_CANDIDATES)
CONTROLS = previous.CONTROLS
TOLERANCE = previous.TIE_TOLERANCE


def verify_manifest(name):
    for row in (ROOT / name).read_text().splitlines():
        digest, filename = row.split(maxsplit=1)
        observed = sha256((ROOT / filename).read_bytes()).hexdigest()
        if digest != observed:
            raise ValueError(f"Frozen file does not match {name}: {filename}")


def decision_inputs():
    panel, price, full, control = previous.load_original()
    rate, fx, fx_dates = previous.external_series(price)
    original = previous.target_series(panel, price, full, control, rate)
    sectors, vix, vix3m = signals.market_inputs(ROOT, price.index)
    month_ends = signals.month_ends_from_closed_archive(price)
    new, monthly, weekly, ridge = signals.derive(
        price, panel, rate, sectors, vix, vix3m, month_ends=month_ends
    )
    targets = pd.concat([original, new], axis=1, sort=True).loc[:, [*CONTROLS, *CANDIDATES]]
    if targets.index[-1] != END or not targets.stack().dropna().between(0, 1).all():
        raise ValueError("Targets exceed the frozen calendar or long-only bounds")
    for name in signals.NEW_BINARY:
        if not targets[name].dropna().isin([0.0, 1.0]).all():
            raise ValueError(f"Non-binary target for {name}")
    return targets, price, rate, fx, fx_dates, monthly, weekly, ridge


def simultaneous_bounds(primary, candidates=CANDIDATES):
    monthly = primary.groupby(primary.index.to_period("M")).tail(1)
    paired = np.log(monthly[list(candidates)].div(monthly.hold, axis=0)).diff().dropna()
    sample = paired.to_numpy()
    n = len(sample)
    if n != 240 or not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("Expected 240 paired months and a unique fixed candidate list")
    annual = 12 * sample.mean(axis=0)
    centered = sample - sample.mean(axis=0)
    out = pd.DataFrame({"annual_log_excess": annual, "months": n}, index=candidates)
    for length in (12, 24):
        generator = np.random.default_rng(20261201)
        maxima = []
        for _ in range(40):
            draws = generator.integers(0, n, (200, (n + length - 1) // length))
            indexes = ((draws[:, :, None] + np.arange(length)) % n).reshape(len(draws), -1)[:, :n]
            maxima.append((12 * centered[indexes].mean(axis=1)).max(axis=1))
        critical = np.quantile(np.concatenate(maxima), 0.95)
        out[f"lower{length}"] = annual - critical
    return out


def spell_summary(name, orders, account, hold, price, cash, fee):
    episodes = previous.completed_spells(account, hold)
    best = max(episodes, key=lambda row: row[2]) if episodes else None
    removed = np.nan
    if best:
        first, last, factor = best
        revised = orders.copy()
        revised.loc[first:last] = 1
        adjusted = previous.replay(price, cash, revised, fee, START).nav
        removed = adjusted.iloc[-1] / hold.nav.iloc[-1] - 1
        np.testing.assert_allclose(removed, account.nav.iloc[-1] / hold.nav.iloc[-1] / factor - 1, atol=1e-10)
    summary = {
        "candidate": name,
        "complete_spells": len(episodes),
        "net_wins": sum(factor > 1 + TOLERANCE for _, _, factor in episodes),
        "best_start": best[0] if best else None,
        "best_end": best[1] if best else None,
        "best_factor": best[2] if best else None,
        "relative_without_best": removed,
        "starts_reduced": bool(account.target.iloc[0] < 1),
        "ends_reduced": bool(account.target.iloc[-1] < 1),
    }
    return summary, [{"candidate": name, "start": a, "end": b, "relative_factor": f} for a, b, f in episodes]


def timing_diagnostics(name, account, hold, primary):
    ratio = account.nav / hold.nav
    month_ends = ratio.groupby(ratio.index.to_period("M")).tail(1)
    year_ends = month_ends.loc[month_ends.index.month == 12]
    annual = year_ends.pct_change().dropna()
    rolling = month_ends.pct_change(36).dropna()
    stock_gross = primary.price.pct_change().add(1).fillna(1)
    yesterday_weight = account.stock.shift()
    before_fee = yesterday_weight * stock_gross + (1 - yesterday_weight) * primary.cash_factor
    log_before_fee = np.log(before_fee / stock_gross).dropna()
    good = log_before_fee.clip(lower=0).sum()
    bad = log_before_fee.clip(upper=0).sum()
    excess_log = np.log(ratio.iloc[-1])
    log_fee_net = excess_log - log_before_fee.sum()
    return dict(
        candidate=name, whole_calendar_years=len(annual),
        positive_years=int(annual.gt(TOLERANCE).sum()),
        worst_rolling36=rolling.min(), worst_rolling36_end=rolling.idxmin(),
        log_gain_from_cash_days=good, log_cost_from_cash_days=bad,
        relative_log_effect_of_fees=log_fee_net, terminal_log_excess=excess_log,
    )


def apply_gates(table, spells, bootstrap, candidates=CANDIDATES):
    all_windows = table[table.window.eq("all")].pivot(index="candidate", columns="scenario", values="excess")
    phases = table[(table.scenario == "primary") & table.window.isin([x[0] for x in previous.SEGMENTS])]
    phases = phases.pivot(index="candidate", columns="window", values="excess")
    gates = pd.DataFrame(index=candidates)
    for scenario in ("primary", "zero_cash", "cost20", "cost20_delay"):
        gates["wins_" + scenario] = all_windows[scenario] > TOLERANCE
    gates["wins_2_phases"] = phases.gt(TOLERANCE).sum(axis=1) >= 2
    gates["five_spells"] = spells.complete_spells >= 5
    gates["survives_best_spell"] = spells.relative_without_best > TOLERANCE
    gates["positive_both_bootstrap_bounds"] = bootstrap[["lower12", "lower24"]].gt(TOLERANCE).all(axis=1)
    gates["passes"] = gates.all(axis=1)
    return gates


def main():
    verify_manifest("protocol.sha256")
    verify_manifest("inputs.sha256")
    targets, price, rate, fx, fx_dates, monthly, weekly, ridge = decision_inputs()
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    for filename, frame in [
        ("targets", targets), ("features_monthly", monthly), ("features_weekly", weekly), ("ridge", ridge),
    ]:
        frame.to_csv(output / f"{filename}.csv", index_label="decision")
    summaries, spells, episodes, events, diagnostics = [], [], [], [], []
    primary = pd.DataFrame({
        "price": price,
        "cash_factor": previous.cash_factors(price.index, rate, 0.50),
        "usd_cny": fx,
        "fx_fix_date": fx_dates,
    }).loc[START:]
    for label, case in previous.SCENARIOS.items():
        cash = previous.cash_factors(price.index, rate, case.cash_discount)
        schedules = {
            name: previous.schedule(targets[name].dropna(), price.index, case.lag) for name in targets
        }
        ledger = {
            name: previous.replay(price, cash, orders, case.fee, START) for name, orders in schedules.items()
        }
        hold = ledger["hold"]
        for name, account in ledger.items():
            windows = [("all", START, END)]
            if label == "primary":
                windows.extend([*previous.SEGMENTS, ("common_vix3m", OVERLAP, END)])
            for window, begin, end in windows:
                stats = previous.metrics(account.nav, begin, end, START)
                base = previous.metrics(hold.nav, begin, end, START)
                summaries.append(dict(
                    scenario=label, candidate=name, window=window, **stats,
                    excess=stats["cagr"] - base["cagr"],
                    avg_stock=account.stock.loc[begin:end].iloc[:-1].mean(),
                    rebalances=int(account.trade.loc[begin:end].iloc[1:].ne(0).sum()),
                ))
            if label != "primary":
                continue
            for column, series in [
                (name, account.nav), (name + "_stock", account.stock),
                (name + "_trade", account.trade), (name + "_target", account.target),
            ]:
                primary[column] = series
            normalized_fx = fx.loc[START:] / fx.loc[START]
            cny = previous.metrics(account.nav * normalized_fx, START, END, START)
            cny_base = previous.metrics(hold.nav * normalized_fx, START, END, START)
            summaries.append(dict(scenario="cny_primary", candidate=name, window="all", **cny,
                                  excess=cny["cagr"] - cny_base["cagr"]))
            for event, begin, end in previous.EVENTS:
                window_nav = account.nav.loc[begin:end]
                events.append(dict(event=event, candidate=name, start=begin, end=end,
                                   total_return=window_nav.iloc[-1] / window_nav.iloc[0] - 1,
                                   exposure=account.stock.loc[begin:end].iloc[:-1].mean()))
            if name in CANDIDATES:
                summary, details = spell_summary(name, schedules[name], account, hold, price, cash, case.fee)
                spells.append(summary)
                episodes.extend(details)
                diagnostics.append(timing_diagnostics(name, account, hold, primary))

    table = pd.DataFrame(summaries)
    spell = pd.DataFrame(spells).set_index("candidate")
    bootstrap = simultaneous_bounds(primary)
    gates = apply_gates(table, spell, bootstrap)
    new_binary = gates.loc[list(signals.NEW_BINARY), "passes"]
    new_partial = gates.loc[list(signals.NEW_PARTIAL), "passes"]
    decision = {
        "cutoff": END.date().isoformat(),
        "new_binary_candidates": list(signals.NEW_BINARY),
        "new_partial_candidates": list(signals.NEW_PARTIAL),
        "passing_new_binary": new_binary[new_binary].index.tolist(),
        "passing_new_partial": new_partial[new_partial].index.tolist(),
        "candidates_in_joint_test": len(CANDIDATES),
        "prospective_observations_after_freeze": 0,
        "live_deployment_gate": "not_met",
    }
    table.to_csv(output / "metrics.csv", index=False)
    primary.to_csv(output / "ledger_primary.csv", index_label="date")
    spell.to_csv(output / "spells.csv")
    pd.DataFrame(episodes).to_csv(output / "episodes.csv", index=False)
    pd.DataFrame(events).to_csv(output / "events.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "timing_diagnostics.csv", index=False)
    bootstrap.to_csv(output / "bootstrap.csv", index_label="candidate")
    gates.to_csv(output / "gates.csv", index_label="candidate")
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(table[(table.scenario == "primary") & (table.window == "all")][
        ["candidate", "cagr", "max_drawdown", "excess"]
    ].to_string(index=False))
    print(json.dumps(decision))


if __name__ == "__main__":
    main()
