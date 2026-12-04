import numpy as np
import pandas as pd
import pytest

from regime_lab.config import REGIMES, UNCLEAR, LabConfig
from regime_lab.data import synthetic_ohlcv, synthetic_universe, validate_ohlcv
from regime_lab.engine import fit_asset, gate, make_splits, run_lab


@pytest.fixture(scope="module")
def frames():
    return validate_ohlcv(synthetic_universe(3, 2400, seed=11))[0]


@pytest.fixture(scope="module")
def result(frames):
    cfg = LabConfig()
    cfg.hmm.n_restarts = 1
    return run_lab(frames, cfg, with_baselines=False)


def test_gate_threshold_veto():
    assert gate(np.array([0.79, 0.11, 0.05, 0.05]), 0.80) == (UNCLEAR, 0.79)
    assert gate(np.array([0.05, 0.80, 0.10, 0.05]), 0.80)[0] == "TREND_DOWN"
    assert gate(np.array([0.05, 0.05, 0.05, 0.85]), 0.80)[0] == "SQUEEZE"
    assert gate(np.array([np.nan] * 4), 0.80)[0] == UNCLEAR


def test_posteriors_normalized_for_all_assets(result):
    for m in result.models.values():
        p = m.posterior[m.valid]
        assert np.allclose(p.sum(1), 1.0)


def test_unclear_never_enters(result):
    d = result.decisions
    est = d[d["kind"] == "ESTIMATE"]
    low = est["p_max"] < result.config.threshold
    assert (est.loc[low, "action"].isin(["SKIP_UNCLEAR"])).all()
    approved = est[est["action"] == "APPROVED_PAPER_ENTRY"]
    assert (approved["p_max"] >= result.config.threshold).all()


def test_impossible_threshold_blocks_everything(frames):
    cfg = LabConfig(threshold=1.01)
    cfg.hmm.n_restarts = 1
    r = run_lab(frames, cfg, with_baselines=False)
    assert len(r.trades) == 0
    est = r.decisions[r.decisions["kind"] == "ESTIMATE"]
    assert set(est["action"]) <= {"SKIP_UNCLEAR", "SKIP_NO_DATA"}


def test_accounting_identity_and_costs(result):
    tr, eq = result.trades, result.equity
    start = result.config.risk.starting_equity
    assert eq["equity"].iloc[-1] == pytest.approx(start + tr["net_pnl"].sum() if len(tr) else start)
    if len(tr):
        assert tr["fees"].sum() == pytest.approx(result.metrics["system"]["fees_total"])
        assert (tr["fees"] > 0).all() and (tr["slippage_cost"] > 0).all()


def test_one_position_and_risk_cap(result):
    tr = result.trades
    if len(tr) < 2:
        pytest.skip("not enough trades in this sample")
    tr = tr.sort_values("entry_ts")
    assert (tr["entry_ts"].iloc[1:].to_numpy() >= tr["exit_ts"].iloc[:-1].to_numpy()).all()
    eq_before = tr["equity_after"].shift(1).fillna(result.config.risk.starting_equity)
    assert (tr["modeled_max_loss"] <= 0.01 * eq_before + 1e-6).all()
    assert (tr["qty"] * tr["entry_px"] <= eq_before + 1e-6).all()


def test_kill_switch_blocks_all_entries(frames):
    cfg = LabConfig()
    cfg.hmm.n_restarts = 1
    splits = make_splits(frames, cfg)
    r = run_lab(frames, cfg, kill_at=splits.val_end, with_baselines=False)
    assert len(r.trades) == 0
    assert "KILL_SWITCH_ENGAGED" in set(r.decisions["action"])
    assert r.equity["equity"].iloc[-1] == cfg.risk.starting_equity


def test_unestimated_playbooks_never_trade(frames):
    cfg = LabConfig()
    cfg.hmm.n_restarts = 1
    cfg.strategy.min_samples = 10**9
    r = run_lab(frames, cfg, with_baselines=False)
    assert len(r.trades) == 0
    assert "SKIP_UNESTIMATED" in set(r.decisions["action"])


def test_no_time_leakage_end_to_end(frames):
    """Corrupting data AFTER a cutoff must not change any decision BEFORE it."""
    cfg = LabConfig()
    cfg.hmm.n_restarts = 1
    splits = make_splits(frames, cfg)
    base = run_lab(frames, cfg, with_baselines=False)
    test_ts = sorted(base.equity["timestamp"])
    cutoff = test_ts[len(test_ts) // 2]
    corrupted = {}
    for s, b in frames.items():
        b2 = b.copy()
        m = b2.index >= cutoff
        for col in ("open", "high", "low", "close"):
            b2.loc[m, col] = b2.loc[m, col] * 1.7
        b2.loc[m, "volume"] *= 9
        corrupted[s] = b2
    alt = run_lab(corrupted, cfg, with_baselines=False)
    assert make_splits(corrupted, cfg).val_end == splits.val_end
    a = base.decisions[base.decisions["timestamp"] < cutoff].reset_index(drop=True)
    b = alt.decisions[alt.decisions["timestamp"] < cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    for s in frames:
        assert np.allclose(base.models[s].scaler.mean_, alt.models[s].scaler.mean_)


def test_gaps_produce_no_data_skips():
    df = synthetic_ohlcv("SYNTH-G", n_bars=2400, seed=5)
    df = df.drop(index=range(2000, 2010)).reset_index(drop=True)  # gap inside test window
    frames, reps = validate_ohlcv(df)
    assert reps["SYNTH-G"].n_gaps == 1
    cfg = LabConfig()
    cfg.hmm.n_restarts = 1
    r = run_lab(frames, cfg, with_baselines=False)
    assert "SKIP_NO_DATA" in set(r.decisions["action"])


def test_controlled_sequence_up_range_down():
    """STEP 8: intended regime changes uptrend -> range -> downtrend are recovered.

    Aggregated over 4 fixed seeds (not cherry-picked). Observed per-seed recovery
    at the time of writing: TREND_UP 0.66-0.87, CHOP 0.74-0.90, TREND_DOWN
    0.44-0.79 (downtrends are often confused with CHOP). Chance level is 0.25.
    """
    blocks = [("TREND_UP", 150), ("CHOP", 150), ("SQUEEZE", 150), ("TREND_DOWN", 150)]
    train = blocks * 4
    tail = [("TREND_UP", 200), ("CHOP", 200), ("TREND_DOWN", 200)]
    hits = {r: [] for r, _ in tail}
    for seed in (3, 4, 5, 6):
        df = synthetic_ohlcv("SYNTH-CTRL", seed=seed, schedule=train + tail)
        frames, _ = validate_ohlcv(df)
        bars = frames["SYNTH-CTRL"]
        cfg = LabConfig()
        n_train = sum(n for _, n in train)
        cfg.split.train_frac = n_train / len(bars)
        cfg.split.val_frac = 0.05
        m = fit_asset("SYNTH-CTRL", bars, make_splits(frames, cfg), cfg)
        start = n_train
        for reg, n in tail:
            p = m.posterior[start + 40:start + n]  # allow the filter time to switch
            top = np.array(REGIMES)[np.nanargmax(p, axis=1)]
            hits[reg].append((top == reg).mean())
            start += n
    for reg, h in hits.items():
        assert np.mean(h) > 0.55, (reg, h)
        assert min(h) > 0.25, (reg, h)   # never worse than chance on any seed
