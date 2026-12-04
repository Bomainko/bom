import numpy as np
import pytest

from regime_lab.config import (HARD_MAX_DAILY_DRAWDOWN, HARD_MAX_LEVERAGE,
                               HARD_MAX_RISK_PER_TRADE, CostConfig, PlaybookConfig, RiskConfig)
from regime_lab.costs import CostModel
from regime_lab.risk import RiskManager
from regime_lab.sizing import half_kelly, kelly_fraction
from regime_lab.strategy import PlaybookStats, risk_per_unit, simulate_unit_trade


def test_kelly_matches_tutorial_example():
    assert kelly_fraction(0.64, 2.4) == pytest.approx(0.49)
    assert half_kelly(0.64, 2.4) == pytest.approx(0.245)
    assert kelly_fraction(0.3, 1.0) < 0
    assert np.isnan(kelly_fraction(0.5, 0.0))


def test_hard_limits_cannot_be_loosened():
    rm = RiskManager(RiskConfig(risk_per_trade=0.5, daily_drawdown_limit=0.5, max_leverage=15,
                                max_concurrent_positions=10), CostConfig())
    assert rm.risk_per_trade == HARD_MAX_RISK_PER_TRADE
    assert rm.daily_dd == HARD_MAX_DAILY_DRAWDOWN
    assert rm.max_leverage == HARD_MAX_LEVERAGE
    assert rm.max_positions == 1


def test_sizing_caps_risk_and_leverage_even_with_huge_kelly():
    rm = RiskManager(RiskConfig(), CostConfig())
    sz = rm.size(equity=250, entry_price=100, risk_unit=2.0, half_kelly=0.245, bar_dollar_volume=1e9)
    assert sz.approved
    assert sz.risk_fraction == 0.01                       # NOT 0.245
    assert sz.modeled_loss <= 0.01 * 250 + 1e-9
    assert sz.notional <= 250 + 1e-9                     # no leverage
    tight = rm.size(250, 100, 0.01, 0.245, 1e9)          # very tight stop -> leverage cap binds
    assert tight.notional <= 250 + 1e-9


def test_sizing_rejects_non_positive_kelly_and_illiquid():
    rm = RiskManager(RiskConfig(), CostConfig())
    assert rm.size(250, 100, 2.0, -0.1, 1e9).reason == "NON_POSITIVE_KELLY"
    assert rm.size(250, 100, 2.0, float("nan"), 1e9).reason == "NON_POSITIVE_KELLY"
    assert rm.size(250, 100, 2.0, 0.1, 10.0).reason == "ILLIQUID"


def test_daily_drawdown_shutdown_and_reset():
    rm = RiskManager(RiskConfig(), CostConfig())
    assert not rm.on_mark("d1", 250.0, 250.0)
    assert not rm.on_mark("d1", 243.0, 250.0)   # -2.8%
    assert rm.on_mark("d1", 242.4, 243.0)       # -3.04% -> shutdown
    assert rm.gate_reason("d1", 0) == "DAILY_DD_SHUTDOWN"
    assert not rm.on_mark("d2", 242.4, 242.4)
    assert rm.gate_reason("d2", 0) is None      # new day: allowed again


def test_kill_switch_and_position_limit():
    rm = RiskManager(RiskConfig(), CostConfig())
    assert rm.gate_reason("d", 1) == "POSITION_LIMIT"
    rm.engage_kill()
    assert rm.gate_reason("d", 0) == "KILL_SWITCH"


def test_cost_deductions_on_known_trade():
    """Long, target hit: R must equal hand-computed net PnL / modeled risk."""
    cc = CostConfig(fee_bps=10, slippage_bps=20, stop_gap_extra_bps=0, impact_coef_bps=0)
    costs = CostModel(cc)
    pb = PlaybookConfig(stop_atr=1.0, target_atr=2.0, max_hold_bars=10)
    o = np.array([100.0, 100.0, 101.0, 102.0])
    h = np.array([100.5, 100.5, 102.5, 103.0])
    lo = np.array([99.5, 99.8, 100.8, 101.5])
    c = np.array([100.0, 100.5, 102.0, 102.5])
    dv = np.full(4, 1e9)
    r = simulate_unit_trade(o, h, lo, c, dv, 0, +1, atr=1.0, pb=pb, costs=costs,
                            nominal_notional=250, end_idx=4)
    entry = 100.0 * 1.002                      # buy with 20bps slippage
    exit_ = 102.0 * (1 - 0.002)                # target 102 sold with 20bps slippage
    fees = (entry + exit_) * 0.001
    pnl = exit_ - entry - fees
    stop_fill = 99.0 * (1 - 0.002)
    risk = entry - stop_fill + (entry + stop_fill) * 0.001
    assert r == pytest.approx(pnl / risk)
    assert risk_per_unit(1, entry, 99.0, costs, 0.002) == pytest.approx(risk)
    gross = (102.0 - 100.0) / risk
    assert r < gross                            # costs reduce the result


def test_stop_assumed_before_target_when_both_touched():
    costs = CostModel(CostConfig(fee_bps=0, slippage_bps=0, stop_gap_extra_bps=0, impact_coef_bps=0))
    pb = PlaybookConfig(stop_atr=1.0, target_atr=1.0, max_hold_bars=10)
    o = np.array([100.0, 100.0])
    h = np.array([100.0, 102.0])
    lo = np.array([100.0, 98.0])
    c = np.array([100.0, 100.0])
    r = simulate_unit_trade(o, h, lo, c, np.full(2, 1e9), 0, 1, 1.0, pb, costs, 250, 2)
    assert r == pytest.approx(-1.0)


def test_adverse_gap_fills_at_open_beyond_stop():
    costs = CostModel(CostConfig(fee_bps=0, slippage_bps=0, stop_gap_extra_bps=0, impact_coef_bps=0))
    pb = PlaybookConfig(stop_atr=1.0, target_atr=5.0, max_hold_bars=10)
    o = np.array([100.0, 100.0, 96.0])
    h = np.array([100.0, 100.2, 96.5])
    lo = np.array([100.0, 99.5, 95.0])
    c = np.array([100.0, 100.0, 96.0])
    r = simulate_unit_trade(o, h, lo, c, np.full(3, 1e9), 0, 1, 1.0, pb, costs, 250, 3)
    assert r == pytest.approx(-4.0)   # gap loss exceeds the modeled 1R


def test_unestimated_when_too_few_samples_or_no_losses():
    st = PlaybookStats("TREND_UP", min_samples=20)
    for _ in range(10):
        st.add(1.0)
    assert st.status == "UNESTIMATED"
    for _ in range(15):
        st.add(0.5)
    assert st.status == "UNESTIMATED"   # 25 samples but zero losses: payoff not credible
    st.add(-1.0)
    assert st.status == "ESTIMATED"
