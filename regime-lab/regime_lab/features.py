"""Causal feature engineering and a train-only scaler.

Every feature at bar *t* uses only bars <= t (decisions are taken at bar close,
entries fill at the NEXT bar's open). Any feature whose look-back window spans
a data gap is set to NaN rather than computed across the hole.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FeatureConfig

HMM_FEATURES = ("ret_n", "rvol", "volu", "ma_dist")
FEATURE_DESCRIPTIONS = {
    "ret_n": "multi-bar log return log(C_t / C_{t-n})",
    "rvol": "realized volatility: rolling std of 1-bar log returns",
    "volu": "log(volume_t / rolling mean volume)",
    "ma_dist": "(C_t - SMA_t) / SMA_t",
}


def compute_features(bars: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    c = bars["close"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=bars.index)
    f["lr1"] = lr
    f["ret_n"] = np.log(c / c.shift(cfg.ret_window))
    f["rvol"] = lr.rolling(cfg.vol_window, min_periods=cfg.vol_window).std()
    vmean = bars["volume"].rolling(cfg.volume_window, min_periods=cfg.volume_window).mean()
    f["volu"] = np.log((bars["volume"] + 1.0) / (vmean + 1.0))
    sma = c.rolling(cfg.ma_window, min_periods=cfg.ma_window).mean()
    f["ma_dist"] = (c - sma) / sma

    prev_c = c.shift(1)
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - prev_c).abs(),
                    (bars["low"] - prev_c).abs()], axis=1).max(axis=1)
    f["atr"] = tr.rolling(cfg.atr_window, min_periods=cfg.atr_window).mean()
    # previous N bars' range (excludes the current bar, so a breakout is detectable)
    f["range_hi"] = bars["high"].shift(1).rolling(cfg.range_window, min_periods=cfg.range_window).max()
    f["range_lo"] = bars["low"].shift(1).rolling(cfg.range_window, min_periods=cfg.range_window).min()

    # invalidate windows spanning a gap
    if "gap_before" in bars.columns:
        gap = bars["gap_before"].astype(float)
        longest = max(cfg.ret_window, cfg.vol_window, cfg.volume_window, cfg.ma_window,
                      cfg.atr_window, cfg.range_window) + 1
        tainted = gap.rolling(longest, min_periods=1).sum() > 0
        f.loc[tainted, :] = np.nan
    return f


@dataclass
class TrainScaler:
    """Z-score scaler whose statistics come from the training window ONLY."""

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    columns: tuple = HMM_FEATURES

    def fit(self, X: pd.DataFrame) -> "TrainScaler":
        arr = X[list(self.columns)].dropna().to_numpy(float)
        if len(arr) < 10:
            raise ValueError("not enough clean training rows to fit scaler")
        self.mean_ = arr.mean(axis=0)
        self.std_ = arr.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("scaler not fitted")
        return (X[list(self.columns)].to_numpy(float) - self.mean_) / self.std_

    def inverse(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.std_ + self.mean_
