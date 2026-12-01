"""Check the published aggregates and optionally match a locally regenerated replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PUBLISHED = ROOT / "published_results"
THRESHOLD_OUTPUTS = {
    "window_metrics.csv": "区间绩效.csv",
    "exclude_best_spell.csv": "剔除最佳减仓.csv",
    "bootstrap_bounds.csv": "区块抽样下界.csv",
    "rolling_ten_years.csv": "滚动十年.csv",
    "threshold_rounding.csv": "门槛舍入敏感性.csv",
}


def verify_summary():
    folder = PUBLISHED / "thresholds"
    metrics = pd.read_csv(folder / "window_metrics.csv").set_index(["case", "candidate", "window"])
    best = pd.read_csv(folder / "exclude_best_spell.csv").set_index(["candidate", "window"])
    bounds = pd.read_csv(folder / "bootstrap_bounds.csv")
    assert metrics.index.is_unique and best.index.is_unique
    np.testing.assert_allclose(
        [metrics.loc[("primary", "hold", w), "cagr"] for w in ("launch", "years50", "years20", "years10")],
        [0.10710780935, 0.1182803786, 0.10711480215, 0.1467690327], atol=1e-9,
    )
    for lag, deficit in [(1, -0.0612), (2, -0.1525)]:
        old, new = (f"monthly_lag{lag}_{n}" for n in (25, 35))
        original = metrics.loc[("primary", old, "launch")]
        improved = metrics.loc[("primary", new, "launch")]
        recent = metrics.loc[("primary", new, "years10")]
        crisis = best.loc[(new, "years20")]
        assert improved.cagr > original.cagr and improved.operations == original.operations - 8
        assert recent.operations == 0 and crisis.complete_spells == 1
        np.testing.assert_allclose(crisis.relative_end_without_best, 0, atol=1e-10)
        assert round(best.loc[(new, "launch"), "relative_end_without_best"], 4) == deficit
    assert bounds[["lower12", "lower24"]].lt(0).all(axis=None)
    base = json.loads((PUBLISHED / "decision.json").read_text())
    supplement = json.loads((PUBLISHED / "monthly_credit_decision.json").read_text())
    assert not any(base["passing_historical_gates"].values())
    assert not supplement["passes_by_lag"]
    print(f"Verified key claims against {len(metrics)} published window rows.")


def verify_replay():
    generated = {path: ROOT / "results" / path.name for path in PUBLISHED.iterdir() if path.is_file()}
    generated.update({
        PUBLISHED / "thresholds" / target: ROOT / "thresholds" / original
        for target, original in THRESHOLD_OUTPUTS.items()
    })
    for reference, local in generated.items():
        if reference.read_bytes() != local.read_bytes():
            raise ValueError(f"Replay output differs for {reference.relative_to(PUBLISHED)}")
    print(f"Reproduced {len(generated)} aggregate files byte-for-byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-replay", action="store_true")
    args = parser.parse_args()
    verify_summary()
    if args.compare_replay:
        verify_replay()
