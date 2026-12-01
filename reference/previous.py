"""Replay the fixed SPY/cash candidates and write evidence for the research protocol."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import original_strategy


ROOT = Path(__file__).resolve().parent
START = pd.Timestamp("2006-11-30")
END = pd.Timestamp("2026-11-30")
EARLY = pd.Timestamp("1994-12-30")
BASE_FEE = 0.0005
TIE_TOLERANCE = 1e-10
CANDIDATES = (
    "ridge13", "ridge2", "ridge13_carry", "sma10", "momentum12",
    "trend_consensus", "trend_labor", "crash_guard", "trend_half",
)
CONTROLS = ("hold", "fixed80")
SEGMENTS = (
    ("first", START, pd.Timestamp("2012-11-30")),
    ("middle", pd.Timestamp("2012-11-30"), pd.Timestamp("2019-12-31")),
    ("latest", pd.Timestamp("2019-12-31"), END),
)
EVENTS = (
    ("gfc", "2007-10-09", "2009-03-09"),
    ("covid", "2020-02-19", "2020-03-23"),
    ("covid_bounce", "2020-03-23", "2020-06-01"),
    ("inflation", "2022-01-03", "2022-10-12"),
)


@dataclass(frozen=True)
class Scenario:
    fee: float
    lag: int
    cash_discount: float | None


SCENARIOS = {
    "primary": Scenario(BASE_FEE, 1, 0.50),
    "zero_cash": Scenario(BASE_FEE, 1, None),
    "full_cash_proxy": Scenario(BASE_FEE, 1, 0.0),
    "cost20": Scenario(0.0020, 1, 0.50),
    "cost50": Scenario(0.0050, 1, 0.50),
    "delay": Scenario(BASE_FEE, 2, 0.50),
    "cost20_delay": Scenario(0.0020, 2, 0.50),
}


def load_original():
    panel, price, _ = original_strategy.make_panel(ROOT / "legacy_inputs", END.to_period("M"))
    full = original_strategy.estimate(panel, original_strategy.GROUPS, BASE_FEE)
    control = original_strategy.estimate(
        panel, {"trend": ["momentum12"], "economy": ["unemployment_gap"]}, BASE_FEE
    )
    return panel, price, full, control


def external_series(price):
    external = ROOT / "inputs_external"
    def read(file, column):
        data = pd.read_csv(external / file, parse_dates=["observation_date"])
        series = data.set_index("observation_date")[column].dropna()
        if not series.index.is_unique or not series.index.is_monotonic_increasing:
            raise ValueError(f"Bad dates in {file}")
        return series

    raw_rate = read("DGS3MO.csv", "DGS3MO")
    rate = raw_rate.reindex(
        price.index, method="ffill", tolerance=pd.Timedelta(days=14)
    ).shift(2)
    if rate.loc[EARLY:].isna().any():
        raise ValueError("Missing or stale lagged rates")

    raw_fx = read("DEXCHUS.csv", "DEXCHUS")
    fx = raw_fx.reindex(price.index, method="ffill", tolerance=pd.Timedelta(days=7))
    fx_dates = raw_fx.index.to_series().reindex(price.index, method="ffill")
    if fx.loc[START:].isna().any() or (fx.loc[START:] <= 0).any():
        raise ValueError("Missing, stale or invalid FX marks")
    return rate, fx, fx_dates


def target_series(panel, price, full, control, rate):
    monthly = price.groupby(price.index.to_period("M")).tail(1)
    above = monthly.gt(monthly.rolling(10).mean())
    rising = monthly.gt(monthly.shift(12))
    targets = pd.DataFrame(index=monthly.index)
    targets["hold"] = 1.0
    targets["fixed80"] = 0.80
    targets["ridge13"] = full.target.reindex(monthly.index).fillna(1)
    targets["ridge2"] = control.target.reindex(monthly.index).fillna(1)

    cash_log_pct = 100 * np.log1p((rate.reindex(full.index) - 0.50).clip(lower=0) / 100) / 12
    edge = full.forecast - cash_log_pct
    state = pd.Series(np.nan, index=full.index)
    state.loc[edge > full.threshold] = 1.0
    state.loc[edge < -full.threshold] = 0.0
    targets["ridge13_carry"] = state.ffill().reindex(monthly.index).fillna(1)
    targets["sma10"] = above.where(monthly.rolling(10).count().eq(10), True)
    targets["momentum12"] = rising.where(monthly.shift(12).notna(), True)
    agreement = above.astype(float).where(above.eq(rising) & monthly.shift(12).notna())
    targets["trend_consensus"] = agreement.ffill().fillna(1)
    targets["trend_labor"] = above | ~panel.unemployment_gap.reindex(monthly.index).ge(0.25)
    targets["trend_half"] = 0.5 + 0.5 * targets["sma10"].astype(float)

    drawdown = 100 * (price / price.rolling(252).max() - 1)
    vol = 100 * np.sqrt(252) * np.log(price).diff().rolling(21).std(ddof=1)
    guard = []
    invested = True
    for date in monthly.index:
        if invested and drawdown[date] <= -10 and vol[date] >= 25:
            invested = False
        elif not invested and (above[date] or drawdown[date] > -5):
            invested = True
        guard.append(invested)
    targets["crash_guard"] = guard
    return targets.astype(float).loc[:, [*CONTROLS, *CANDIDATES]]


def cash_factors(days, rates, discount):
    if discount is None:
        return pd.Series(1.0, index=days)
    day_count = days.to_series().diff().dt.days.fillna(0)
    annual = (rates.reindex(days) - discount).clip(lower=0).fillna(0) / 100
    return np.exp(np.log1p(annual) * day_count / 365)


def schedule(target, days, lag):
    offsets = days.searchsorted(target.index, side="right") + lag - 1
    usable = offsets < len(days)
    return pd.Series(target.to_numpy()[usable], index=days[offsets[usable]])


def replay(price, cash, events, fee, start):
    price = price.loc[start:]
    days = price.index
    stock_factor = price.pct_change().add(1).fillna(1).to_numpy()
    cash_factor = cash.reindex(days).to_numpy()
    rebalance = events.reindex(days).copy()
    known = events.loc[:start]
    rebalance.iloc[0] = known.iloc[-1] if len(known) else 1.0
    recorded_target = rebalance.ffill()
    stock, balance = 0.0, 1.0
    rows = []
    for i, weight in enumerate(rebalance.to_numpy()):
        stock *= stock_factor[i]
        balance *= cash_factor[i] if i else 1.0
        nav_before = stock + balance
        trade = 0.0
        if np.isfinite(weight):
            gap = weight * nav_before - stock
            if abs(gap) > nav_before * 1e-12:
                trade = gap / (1 + weight * fee * np.sign(gap))
                stock += trade
                balance -= trade + fee * abs(trade)
        if abs(balance) < nav_before * 1e-13:
            balance = 0.0
        if abs(stock) < nav_before * 1e-13:
            stock = 0.0
        if min(stock, balance) < 0:
            raise ArithmeticError("Leveraged portfolio")
        nav = stock + balance
        rows.append((nav, stock / nav, trade / nav_before))
    out = pd.DataFrame(rows, index=days, columns=["nav", "stock", "trade"])
    out["target"] = recorded_target
    return out


def years_between(start, end):
    return (end.to_period("M").ordinal - start.to_period("M").ordinal) / 12


def metrics(nav, start, end, first):
    values = nav.loc[start:end]
    initial = 1.0 if start == first else values.iloc[0]
    drawdowns = values / values.cummax().clip(lower=initial) - 1
    trough = drawdowns.idxmin()
    peak = values.loc[:trough].idxmax()
    return {
        "cagr": (values.iloc[-1] / initial) ** (1 / years_between(start, end)) - 1,
        "max_drawdown": drawdowns.loc[trough],
        "peak": peak.date().isoformat(),
        "trough": trough.date().isoformat(),
        "end": values.iloc[-1] / initial,
    }


def completed_spells(ledger, hold):
    under = ledger.target.lt(1)
    ratio = ledger.nav / hold.nav
    entries = ledger.index[under & ~under.shift(1, fill_value=True)]
    exits = ledger.index[~under & under.shift(1, fill_value=False)]
    rows = []
    for first in entries:
        i = exits.searchsorted(first, side="right")
        if i == len(exits):
            continue
        last = exits[i]
        before = ledger.index[ledger.index.get_loc(first) - 1]
        rows.append((first, last, ratio[last] / ratio[before]))
    return rows


def joint_bootstrap(primary):
    monthly = primary.groupby(primary.index.to_period("M")).tail(1)
    diff = np.log(monthly[list(CANDIDATES)].div(monthly.hold, axis=0)).diff().dropna()
    observed = diff.to_numpy()
    n = len(observed)
    annual = 12 * observed.mean(axis=0)
    centered = observed - observed.mean(axis=0)
    out = pd.DataFrame({"annual_log_excess": annual, "months": n}, index=CANDIDATES)
    for block in (12, 24):
        rng = np.random.default_rng(20261201)
        maxima = []
        for _ in range(40):
            starts = rng.integers(0, n, size=(200, (n + block - 1) // block))
            draw = (starts[:, :, None] + np.arange(block)) % n
            indexes = draw.reshape(len(starts), -1)[:, :n]
            maxima.extend((12 * centered[indexes].mean(axis=1)).max(axis=1))
        critical = np.quantile(maxima, 0.95)
        out[f"lower{block}"] = annual - critical
    return out


def main():
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    panel, price, full, control = load_original()
    rate, fx, fx_dates = external_series(price)
    targets = target_series(panel, price, full, control, rate)
    targets.to_csv(output / "targets.csv", index_label="decision")
    summaries, spells, events_out, early_rows = [], [], [], []
    primary = pd.DataFrame(index=price.loc[START:].index)
    primary["price"] = price
    primary["cash_factor"] = cash_factors(price.index, rate, 0.50)
    primary["usd_cny"] = fx
    primary["fx_fix_date"] = fx_dates
    start_fx = fx.loc[START]
    for label, case in SCENARIOS.items():
        cash = cash_factors(price.index, rate, case.cash_discount)
        schedules = {name: schedule(targets[name], price.index, case.lag) for name in targets}
        ledger = {name: replay(price, cash, orders, case.fee, START) for name, orders in schedules.items()}
        hold = ledger["hold"]
        for name, account in ledger.items():
            nav = account.nav
            windows = [("all", START, END), *SEGMENTS] if label == "primary" else [("all", START, END)]
            for window, begin, end in windows:
                stats = metrics(nav, begin, end, START)
                base = metrics(hold.nav, begin, end, START)
                summaries.append(dict(
                    scenario=label, candidate=name, window=window, **stats,
                    excess=stats["cagr"] - base["cagr"],
                    avg_stock=account.stock.loc[begin:end].iloc[:-1].mean(),
                    rebalances=int((account.trade.loc[begin:end].iloc[1:] != 0).sum()),
                ))
            if label != "primary":
                continue

            primary[name] = nav
            primary[name + "_stock"] = account.stock
            primary[name + "_trade"] = account.trade
            primary[name + "_target"] = account.target
            cny = nav * fx.reindex(nav.index) / start_fx
            report = metrics(cny, START, END, START)
            summaries.append(dict(scenario="cny_primary", candidate=name, window="all", **report))
            for event, from_date, to_date in EVENTS:
                cut = nav.loc[from_date:to_date]
                events_out.append(dict(
                    event=event, candidate=name, start=from_date, end=to_date,
                    total_return=cut.iloc[-1] / cut.iloc[0] - 1,
                    exposure=account.stock.reindex(cut.index).iloc[:-1].mean(),
                ))
            if name not in CANDIDATES:
                continue
            episodes = completed_spells(account, hold)
            best = max(episodes, key=lambda row: row[2]) if episodes else None
            removed = None
            if best is not None:
                first, last, _ = best
                reroute = schedules[name].copy()
                reroute.loc[first:last] = 1
                removed = replay(price, cash, reroute, case.fee, START).nav.iloc[-1] / hold.nav.iloc[-1] - 1
                np.testing.assert_allclose(removed, nav.iloc[-1] / hold.nav.iloc[-1] / best[2] - 1, atol=1e-10)
            spells.append(dict(
                candidate=name, complete_spells=len(episodes),
                net_wins=sum(row[2] > 1 + TIE_TOLERANCE for row in episodes),
                best_start=best[0] if best else None, best_end=best[1] if best else None,
                best_factor=best[2] if best else None, relative_without_best=removed,
                starts_reduced=bool(account.target.iloc[0] < 1),
                ends_reduced=bool(account.target.iloc[-1] < 1),
            ))

    cash = cash_factors(price.index, rate, 0.50)
    for name in ("hold", "fixed80", "sma10", "momentum12", "trend_consensus", "crash_guard", "trend_half"):
        orders = schedule(targets[name], price.index, 1)
        path = replay(price, cash, orders, BASE_FEE, EARLY)
        early_rows.append(dict(candidate=name, **metrics(path.nav, EARLY, START, EARLY)))

    table = pd.DataFrame(summaries)
    spell = pd.DataFrame(spells).set_index("candidate")
    boot = joint_bootstrap(primary)
    all_windows = table[table.window.eq("all")].pivot(index="candidate", columns="scenario", values="excess")
    phases = table[(table.scenario == "primary") & (table.window != "all")].pivot(
        index="candidate", columns="window", values="excess"
    )
    gates = pd.DataFrame(index=list(CANDIDATES))
    for scenario in ("primary", "zero_cash", "cost20", "cost20_delay"):
        gates["wins_" + scenario] = all_windows[scenario] > TIE_TOLERANCE
    gates["wins_2_phases"] = phases.gt(TIE_TOLERANCE).sum(axis=1) >= 2
    gates["five_spells"] = spell.complete_spells >= 5
    gates["survives_best_spell"] = spell.relative_without_best > TIE_TOLERANCE
    gates["positive_both_bootstrap_bounds"] = boot[["lower12", "lower24"]].gt(TIE_TOLERANCE).all(axis=1)
    passed = gates.all(axis=1)
    gates["passes"] = passed

    table.to_csv(output / "metrics.csv", index=False)
    primary.to_csv(output / "ledger_primary.csv", index_label="date")
    spell.to_csv(output / "spells.csv")
    boot.to_csv(output / "bootstrap.csv", index_label="candidate")
    pd.DataFrame(events_out).to_csv(output / "events.csv", index=False)
    pd.DataFrame(early_rows).to_csv(output / "early_prices_only.csv", index=False)
    gates.to_csv(output / "gates.csv", index_label="candidate")
    decision = {
        "passing_paper_candidates": passed[passed].index.tolist(),
        "prospective_observations_after_freeze": 0,
        "rmb_1m_live_gate": "not_met",
        "equity_cutoff": END.date().isoformat(),
        "latest_fx_fix_date": fx_dates.loc[END].date().isoformat(),
    }
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(table[(table.scenario == "primary") & (table.window == "all")][
        ["candidate", "cagr", "max_drawdown", "excess"]
    ].to_string(index=False))
    print("Paper candidates passing all gates:", decision["passing_paper_candidates"])


if __name__ == "__main__":
    main()
