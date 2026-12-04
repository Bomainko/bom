import numpy as np
import pandas as pd
import pytest

from regime_lab.config import FeatureConfig
from regime_lab.data import DataValidationError, synthetic_ohlcv, validate_ohlcv
from regime_lab.features import TrainScaler, compute_features


def base(n=200):
    return synthetic_ohlcv("SYNTH-T", n_bars=n, seed=1)


def test_synthetic_is_labelled():
    df = base()
    assert df.attrs["synthetic"] is True
    assert df["symbol"].str.startswith("SYNTH-").all()
    assert "regime_true" in df


def test_missing_column_rejected():
    with pytest.raises(DataValidationError):
        validate_ohlcv(base().drop(columns=["volume"]))


def test_unsorted_timestamps_rejected():
    df = base()
    df = pd.concat([df.iloc[10:], df.iloc[:10]])
    with pytest.raises(DataValidationError, match="ascending"):
        validate_ohlcv(df)


def test_duplicate_timestamps_rejected():
    df = base()
    df = pd.concat([df.iloc[:5], df.iloc[4:]]).reset_index(drop=True)
    with pytest.raises(DataValidationError):
        validate_ohlcv(df)


def test_inconsistent_ohlc_rejected():
    df = base()
    df.loc[5, "high"] = df.loc[5, "low"] * 0.5
    with pytest.raises(DataValidationError, match="inconsistent"):
        validate_ohlcv(df)


def test_non_positive_price_rejected():
    df = base()
    df.loc[3, "low"] = 0
    with pytest.raises(DataValidationError):
        validate_ohlcv(df)


def test_misaligned_timestamp_rejected():
    df = base()
    df["timestamp"] = df["timestamp"] + pd.Timedelta(minutes=1)
    with pytest.raises(DataValidationError, match="aligned"):
        validate_ohlcv(df)


def test_gap_detected_not_filled_and_features_invalidated():
    df = base(300).drop(index=range(150, 155)).reset_index(drop=True)
    frames, reps = validate_ohlcv(df)
    rep = reps["SYNTH-T"]
    assert rep.n_gaps == 1 and rep.missing_bars == 5
    bars = frames["SYNTH-T"]
    assert len(bars) == 295  # nothing fabricated
    cfg = FeatureConfig()
    f = compute_features(bars, cfg)
    gap_pos = int(np.flatnonzero(bars["gap_before"].to_numpy())[0])
    assert f.iloc[gap_pos:gap_pos + cfg.ma_window].isna().all().all()
    assert f.iloc[gap_pos + 40:].notna().all().all()


def test_features_are_causal():
    bars, _ = validate_ohlcv(base(300))
    bars = bars["SYNTH-T"]
    f1 = compute_features(bars, FeatureConfig())
    b2 = bars.copy()
    b2.iloc[200:, b2.columns.get_loc("close")] *= 3.0
    b2.iloc[200:, b2.columns.get_loc("high")] *= 3.0
    f2 = compute_features(b2, FeatureConfig())
    pd.testing.assert_frame_equal(f1.iloc[:200], f2.iloc[:200])


def test_scaler_uses_training_rows_only():
    bars = validate_ohlcv(base(400))[0]["SYNTH-T"]
    f = compute_features(bars, FeatureConfig())
    s1 = TrainScaler().fit(f.iloc[:250])
    f2 = f.copy()
    f2.iloc[250:] = f2.iloc[250:] * 50
    s2 = TrainScaler().fit(f2.iloc[:250])
    assert np.allclose(s1.mean_, s2.mean_) and np.allclose(s1.std_, s2.std_)
