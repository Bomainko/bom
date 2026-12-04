"""Command-line runner: ``python -m regime_lab.cli --demo --out results``.

Writes decision log, trades, equity, playbook stats, metrics and validation
plots (HTML). Every output is SIMULATED PAPER TRADING.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import PAPER_BANNER
from .config import LabConfig
from .data import load_csv, synthetic_universe, validate_ohlcv
from .engine import run_lab
from . import reports


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"REGIME LAB — {PAPER_BANNER}")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="use SYNTHETIC demo data")
    src.add_argument("--csv", type=Path, help="long-format 15m OHLCV CSV")
    ap.add_argument("--assets", type=int, default=4, help="synthetic assets (1-8)")
    ap.add_argument("--bars", type=int, default=4000, help="synthetic bars per asset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args(argv)

    cfg = LabConfig(threshold=a.threshold)
    if a.demo:
        frames, reps = validate_ohlcv(synthetic_universe(a.assets, a.bars, a.seed))
    else:
        frames, reps = load_csv(a.csv, cfg.bar_minutes)
    res = run_lab(frames, cfg)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    res.decisions.to_csv(out / "decision_log.csv", index=False)
    res.trades.to_csv(out / "paper_trades.csv", index=False)
    res.equity.to_csv(out / "equity.csv", index=False)
    pd.DataFrame([s.summary() for s in res.stats.values()]).to_csv(out / "playbook_stats.csv", index=False)
    pd.DataFrame([r.as_dict() for r in reps.values()]).to_csv(out / "data_validation.csv", index=False)
    labels = []
    for s, m in res.models.items():
        for row in m.labeling.table:
            labels.append({"symbol": s, **row})
    pd.DataFrame(labels).to_csv(out / "state_labels.csv", index=False)
    meta = {"banner": PAPER_BANNER, "synthetic_data": res.synthetic, "model_version": res.model_version,
            "splits": res.splits.as_dict(), "metrics": res.metrics, "config": cfg.to_dict()}
    (out / "summary.json").write_text(json.dumps(meta, indent=2, default=str))

    reports.equity_chart(res).write_html(out / "equity.html")
    reports.playbook_figure(reports.playbook_calibration(res)).write_html(out / "playbook_calibration.html")
    acc = reports.regime_accuracy(res)
    if acc is not None:
        reports.confusion_figure(acc, cfg.threshold).write_html(out / "regime_confusion.html")
        reports.reliability_figure(acc).write_html(out / "regime_reliability.html")
    print(PAPER_BANNER)
    print(json.dumps(res.metrics, indent=2, default=str))
    print(f"outputs written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
