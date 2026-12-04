"""Data loading, validation, gap detection and a clearly labelled synthetic demo.

Real historical measurements are never fabricated: the synthetic generator
produces symbols named ``SYNTH-*`` and every frame it returns carries
``df.attrs["synthetic"] = True`` plus a ``regime_true`` ground-truth column.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("timestamp", "symbol", "open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")


class DataValidationError(ValueError):
    """Raised when input OHLCV data cannot be used safely."""


@dataclass
class ValidationReport:
    symbol: str
    rows: int
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    n_gaps: int = 0
    missing_bars: int = 0
    gap_starts: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "rows": self.rows,
            "start": str(self.start),
            "end": str(self.end),
            "n_gaps": self.n_gaps,
            "missing_bars": self.missing_bars,
            "warnings": "; ".join(self.warnings),
        }


def validate_ohlcv(df: pd.DataFrame, bar_minutes: int = 15) -> tuple[dict, dict]:
    """Validate a long-format OHLCV frame.

    Returns ``(frames, reports)`` keyed by symbol. Hard errors raise
    :class:`DataValidationError`; recoverable issues (gaps) are reported and
    flagged with a ``gap_before`` column — gaps are NEVER forward-filled.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing required columns: {missing}")
    if df.empty:
        raise DataValidationError("no rows")

    out = df.copy()
    try:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    except Exception as exc:  # noqa: BLE001
        raise DataValidationError(f"unparseable timestamps: {exc}") from exc
    if out["timestamp"].isna().any():
        raise DataValidationError("null timestamps present")
    out["symbol"] = out["symbol"].astype(str)
    for c in (*PRICE_COLUMNS, "volume"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if out[c].isna().any():
            raise DataValidationError(f"non-numeric or missing values in '{c}'")
        if not np.isfinite(out[c].to_numpy()).all():
            raise DataValidationError(f"non-finite values in '{c}'")
    if (out[list(PRICE_COLUMNS)] <= 0).any().any():
        raise DataValidationError("non-positive prices present")
    if (out["volume"] < 0).any():
        raise DataValidationError("negative volume present")
    bad_hi = out["high"] < out[["open", "close", "low"]].max(axis=1) - 1e-12
    bad_lo = out["low"] > out[["open", "close", "high"]].min(axis=1) + 1e-12
    if bad_hi.any() or bad_lo.any():
        raise DataValidationError(
            f"inconsistent OHLC rows: {int(bad_hi.sum())} high, {int(bad_lo.sum())} low"
        )

    step = pd.Timedelta(minutes=bar_minutes)
    frames: dict[str, pd.DataFrame] = {}
    reports: dict[str, ValidationReport] = {}
    for sym, g in out.groupby("symbol", sort=True):
        ts = g["timestamp"]
        if not ts.is_monotonic_increasing:
            raise DataValidationError(f"{sym}: timestamps are not in ascending order")
        if ts.duplicated().any():
            raise DataValidationError(f"{sym}: duplicate timestamps")
        misaligned = (ts - ts.dt.floor(f"{bar_minutes}min")) != pd.Timedelta(0)
        rep = ValidationReport(sym, len(g), ts.iloc[0], ts.iloc[-1])
        if misaligned.any():
            raise DataValidationError(
                f"{sym}: {int(misaligned.sum())} timestamps not aligned to {bar_minutes}-minute bars"
            )
        diffs = ts.diff()
        gap = diffs > step
        rep.n_gaps = int(gap.sum())
        rep.missing_bars = int(((diffs[gap] / step) - 1).sum()) if rep.n_gaps else 0
        rep.gap_starts = [str(t) for t in ts[gap]]
        if rep.n_gaps:
            rep.warnings.append(f"{rep.n_gaps} gap(s), {rep.missing_bars} missing bar(s) — not filled")
        g = g.set_index("timestamp").drop(columns=["symbol"])
        g["gap_before"] = gap.to_numpy()
        g.attrs = dict(df.attrs)
        frames[sym] = g
        reports[sym] = rep
    return frames, reports


def load_csv(path: str | Path, bar_minutes: int = 15) -> tuple[dict, dict]:
    df = pd.read_csv(path)
    return validate_ohlcv(df, bar_minutes)


# --------------------------------------------------------------------------
# Adapter interface for publicly authorised historical data
# --------------------------------------------------------------------------
class HistoricalDataAdapter(ABC):
    """Interface for a *read-only* historical OHLCV source.

    Implementations must return measured data from a source you are authorised
    to use, in long format with :data:`REQUIRED_COLUMNS`. Adapters must never
    synthesise, interpolate or "fill in" market measurements, and must never
    hold trading credentials. This project ships only the local CSV adapter.
    """

    name: str = "abstract"

    @abstractmethod
    def fetch(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp,
              bar_minutes: int) -> pd.DataFrame:
        ...


class LocalCSVAdapter(HistoricalDataAdapter):
    name = "local-csv"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def fetch(self, symbols, start, end, bar_minutes):
        df = pd.read_csv(self.path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        mask = df["symbol"].astype(str).isin(symbols) if symbols else True
        mask = mask & (df["timestamp"] >= start) & (df["timestamp"] <= end)
        return df[mask].reset_index(drop=True)


# --------------------------------------------------------------------------
# Synthetic demo data (clearly labelled, ground truth included)
# --------------------------------------------------------------------------
SYNTH_REGIME_PARAMS = {
    # drift per bar, per-bar volatility, volume multiplier
    "TREND_UP": (0.0011, 0.0045, 1.2),
    "TREND_DOWN": (-0.0011, 0.0050, 1.3),
    "CHOP": (0.0, 0.0045, 1.0),
    "SQUEEZE": (0.0, 0.0012, 0.6),
}


def synthetic_ohlcv(
    symbol: str,
    n_bars: int = 4000,
    seed: int = 0,
    start: str = "2026-01-01",
    bar_minutes: int = 15,
    stay_prob: float = 0.985,
    schedule: list[tuple[str, int]] | None = None,
    start_price: float = 100.0,
) -> pd.DataFrame:
    """Generate SYNTHETIC regime-switching OHLCV with a ground-truth column.

    ``schedule`` (list of ``(regime, n_bars)``) forces a deterministic regime
    sequence, used for controlled tests; otherwise a sticky Markov chain is used.
    """
    rng = np.random.default_rng(seed)
    regimes = list(SYNTH_REGIME_PARAMS)
    if schedule:
        labels = [r for r, n in schedule for _ in range(n)]
        n_bars = len(labels)
    else:
        labels = []
        cur = rng.integers(len(regimes))
        for _ in range(n_bars):
            labels.append(regimes[cur])
            if rng.random() > stay_prob:
                cur = rng.choice([i for i in range(len(regimes)) if i != cur])

    price = start_price
    anchor = price
    rows = []
    ts0 = pd.Timestamp(start, tz="UTC")
    for i, reg in enumerate(labels):
        mu, sigma, vmult = SYNTH_REGIME_PARAMS[reg]
        if reg == "CHOP":  # mean reversion toward an anchor
            mu = -0.08 * np.log(price / anchor)
        else:
            anchor = price
        r = mu + sigma * rng.standard_t(5) / np.sqrt(5 / 3)
        o = price
        c = o * np.exp(r)
        wick = abs(sigma) * np.abs(rng.normal(0, 0.6, 2))
        h = max(o, c) * np.exp(wick[0])
        lo = min(o, c) * np.exp(-wick[1])
        v = float(rng.lognormal(np.log(50_000 * vmult), 0.35))
        rows.append((ts0 + pd.Timedelta(minutes=bar_minutes * i), symbol, o, h, lo, c, v, reg))
        price = c
    df = pd.DataFrame(rows, columns=[*REQUIRED_COLUMNS, "regime_true"])
    df.attrs["synthetic"] = True
    return df


def synthetic_universe(n_assets: int = 4, n_bars: int = 4000, seed: int = 42,
                       bar_minutes: int = 15) -> pd.DataFrame:
    n_assets = int(np.clip(n_assets, 1, 8))
    parts = [
        synthetic_ohlcv(f"SYNTH-{chr(65 + k)}", n_bars=n_bars, seed=seed + 101 * k,
                        bar_minutes=bar_minutes, start_price=50.0 + 25 * k)
        for k in range(n_assets)
    ]
    df = pd.concat(parts, ignore_index=True)
    df.attrs["synthetic"] = True
    return df
