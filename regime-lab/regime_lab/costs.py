"""Simulated transaction costs: fees, slippage, market impact, adverse gaps."""
from __future__ import annotations

from .config import CostConfig


class CostModel:
    def __init__(self, cfg: CostConfig):
        self.cfg = cfg

    def slip_frac(self, notional: float, bar_dollar_volume: float, stop_fill: bool = False) -> float:
        part = notional / bar_dollar_volume if bar_dollar_volume > 0 else 1.0
        bps = self.cfg.slippage_bps + self.cfg.impact_coef_bps * min(part, 1.0)
        if stop_fill:
            bps += self.cfg.stop_gap_extra_bps
        return bps / 1e4

    @staticmethod
    def fill(raw_price: float, trade_side: int, frac: float) -> float:
        """Adverse fill: buying (+1) pays more, selling (-1) receives less."""
        return raw_price * (1.0 + trade_side * frac)

    def fee(self, notional: float) -> float:
        return abs(notional) * self.cfg.fee_bps / 1e4

    def round_trip_cost_per_unit(self, entry: float, exit_: float) -> float:
        """Fees per unit for an entry+exit (slippage is already in the fill prices)."""
        return (abs(entry) + abs(exit_)) * self.cfg.fee_bps / 1e4
