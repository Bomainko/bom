"""Risk Manager — deterministic hard limits, enforced in code.

No text from an LLM, a UI field or a config file can loosen these limits:
every configured value is clamped to the HARD_* constants in ``config``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import (HARD_MAX_CONCURRENT_POSITIONS, HARD_MAX_DAILY_DRAWDOWN,
                     HARD_MAX_LEVERAGE, HARD_MAX_RISK_PER_TRADE, CostConfig, RiskConfig)


@dataclass
class SizingDecision:
    approved: bool
    reason: str
    qty: float = 0.0
    risk_fraction: float = 0.0
    modeled_loss: float = 0.0
    notional: float = 0.0


class RiskManager:
    def __init__(self, cfg: RiskConfig, costs: CostConfig):
        self.risk_per_trade = min(max(cfg.risk_per_trade, 0.0), HARD_MAX_RISK_PER_TRADE)
        self.daily_dd = min(max(cfg.daily_drawdown_limit, 0.0), HARD_MAX_DAILY_DRAWDOWN)
        self.max_leverage = min(max(cfg.max_leverage, 0.0), HARD_MAX_LEVERAGE)
        self.max_positions = int(min(max(cfg.max_concurrent_positions, 0), HARD_MAX_CONCURRENT_POSITIONS))
        self.costs = costs
        self.kill_engaged = False
        self.halted_day = None
        self.current_day = None
        self.day_start_equity = cfg.starting_equity

    # -- switches ------------------------------------------------------------
    def engage_kill(self) -> None:
        self.kill_engaged = True

    def is_halted(self, day) -> bool:
        return self.halted_day is not None and self.halted_day == day

    def gate_reason(self, day, n_open: int) -> str | None:
        if self.kill_engaged:
            return "KILL_SWITCH"
        if self.is_halted(day):
            return "DAILY_DD_SHUTDOWN"
        if n_open >= self.max_positions:
            return "POSITION_LIMIT"
        return None

    # -- daily drawdown ------------------------------------------------------
    def on_mark(self, day, marked_equity: float, prev_marked_equity: float) -> bool:
        """Call once per timestamp after marking. Returns True if shutdown triggers now."""
        if day != self.current_day:
            self.current_day = day
            self.day_start_equity = prev_marked_equity
        if self.is_halted(day):
            return False
        if marked_equity <= self.day_start_equity * (1.0 - self.daily_dd):
            self.halted_day = day
            return True
        return False

    # -- sizing --------------------------------------------------------------
    def size(self, equity: float, entry_price: float, risk_unit: float, half_kelly: float,
             bar_dollar_volume: float) -> SizingDecision:
        if equity <= 0:
            return SizingDecision(False, "NO_EQUITY")
        if half_kelly is None or math.isnan(half_kelly) or half_kelly <= 0:
            return SizingDecision(False, "NON_POSITIVE_KELLY")
        if risk_unit <= 0 or not math.isfinite(risk_unit):
            return SizingDecision(False, "INVALID_STOP")
        if bar_dollar_volume < self.costs.min_bar_dollar_volume:
            return SizingDecision(False, "ILLIQUID")
        # Independent hard cap — the Kelly number can only make size SMALLER.
        risk_frac = min(self.risk_per_trade, half_kelly)
        qty = risk_frac * equity / risk_unit
        qty = min(qty, self.max_leverage * equity / entry_price)                       # no leverage
        qty = min(qty, self.costs.max_participation * bar_dollar_volume / entry_price)  # liquidity
        notional = qty * entry_price
        if notional < 1.0:
            return SizingDecision(False, "SIZE_TOO_SMALL")
        return SizingDecision(True, "APPROVED", qty, risk_frac, qty * risk_unit, notional)
