"""Research playbooks (HYPOTHESES, not validated rules), positions and statistics.

Every playbook has explicit entry, stop, target and time-exit rules. Stops and
targets are price LEVELS fixed at decision time from the signal bar's close and
ATR. Entries fill at the next bar's open. Within a bar, if both stop and target
are touched the STOP is assumed first (conservative).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import PlaybookConfig
from .costs import CostModel
from .sizing import half_kelly, kelly_fraction, wilson_interval

PLAYBOOK_NAMES = {
    "TREND_UP": "pullback-long",
    "TREND_DOWN": "rally-fade-short",
    "CHOP": "range-edge-revert",
    "SQUEEZE": "range-breakout",
}
PLAYBOOK_DOCS = {
    "TREND_UP": "Long after a down bar (lr1<0) while close is above its SMA (ma_dist>0).",
    "TREND_DOWN": "Short after an up bar (lr1>0) while close is below its SMA (ma_dist<0).",
    "CHOP": "Long in the bottom 20% of the prior range, short in the top 20%.",
    "SQUEEZE": "Long on close above prior range high, short on close below prior range low.",
}


def playbook_signal(regime: str, close: float, feats: dict) -> int:
    """Return +1 (long), -1 (short) or 0 for the playbook of ``regime`` at a bar close."""
    lr1, md = feats.get("lr1"), feats.get("ma_dist")
    hi, lo = feats.get("range_hi"), feats.get("range_lo")
    vals = [lr1, md, hi, lo, feats.get("atr")]
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
        return 0
    if regime == "TREND_UP":
        return 1 if (lr1 < 0 and md > 0) else 0
    if regime == "TREND_DOWN":
        return -1 if (lr1 > 0 and md < 0) else 0
    if regime == "CHOP":
        width = hi - lo
        if width <= 0:
            return 0
        if close <= lo + 0.2 * width:
            return 1
        if close >= hi - 0.2 * width:
            return -1
        return 0
    if regime == "SQUEEZE":
        if close > hi:
            return 1
        if close < lo:
            return -1
    return 0


def levels(side: int, ref_close: float, atr: float, pb: PlaybookConfig) -> tuple[float, float]:
    stop = ref_close - side * pb.stop_atr * atr
    target = ref_close + side * pb.target_atr * atr
    return stop, target


def risk_per_unit(side: int, entry_px: float, stop: float, costs: CostModel,
                  slip_frac_stop: float) -> float:
    """Modeled loss per unit if the stop fills (incl. stop slippage + both fees)."""
    stop_fill = CostModel.fill(stop, -side, slip_frac_stop)
    return side * (entry_px - stop_fill) + costs.round_trip_cost_per_unit(entry_px, stop_fill)


@dataclass
class Position:
    symbol: str
    regime: str
    side: int
    qty: float
    stop: float
    target: float
    max_hold: int
    entry_ts: object = None
    entry_raw: float = float("nan")
    entry_px: float = float("nan")
    entry_fee: float = 0.0
    entry_slip_cost: float = 0.0
    bars_held: int = 0
    risk_unit: float = float("nan")
    meta: dict = field(default_factory=dict)

    def check_exit(self, o: float, h: float, lo: float, c: float, first_bar: bool):
        """Return (raw_exit_price, reason, is_stop) or None. Call once per bar."""
        self.bars_held += 1
        s = self.side
        if not first_bar:
            if (s > 0 and o <= self.stop) or (s < 0 and o >= self.stop):
                return o, "STOP_GAP", True          # gapped through the stop: fill at open
            if (s > 0 and o >= self.target) or (s < 0 and o <= self.target):
                return o, "TARGET_GAP", False
        if (s > 0 and lo <= self.stop) or (s < 0 and h >= self.stop):
            return self.stop, "STOP", True
        if (s > 0 and h >= self.target) or (s < 0 and lo <= self.target):
            return self.target, "TARGET", False
        if self.bars_held >= self.max_hold:
            return c, "TIME", False
        return None

    def unrealized(self, price: float) -> float:
        return self.side * (price - self.entry_px) * self.qty


def simulate_unit_trade(o, h, lo, c, dv, i_signal: int, side: int, atr: float,
                        pb: PlaybookConfig, costs: CostModel, nominal_notional: float,
                        end_idx: int):
    """Simulate one hypothetical trade (for playbook statistics) using bars < end_idx.

    Returns the R multiple net of fees and slippage, or None if it cannot fill or
    cannot finish inside the window (no peeking beyond ``end_idx``).
    """
    i_fill = i_signal + 1
    if i_fill >= end_idx:
        return None
    stop, target = levels(side, c[i_signal], atr, pb)
    raw = o[i_fill]
    if (side > 0 and (raw <= stop or raw >= target)) or (side < 0 and (raw >= stop or raw <= target)):
        return None  # gapped through a level before the fill: no trade
    frac_in = costs.slip_frac(nominal_notional, dv[i_fill])
    entry = CostModel.fill(raw, side, frac_in)
    pos = Position("", "", side, 1.0, stop, target, pb.max_hold_bars, entry_raw=raw, entry_px=entry)
    r_unit = risk_per_unit(side, entry, stop, costs, costs.slip_frac(nominal_notional, dv[i_fill], True))
    if r_unit <= 0:
        return None
    for j in range(i_fill, end_idx):
        ex = pos.check_exit(o[j], h[j], lo[j], c[j], first_bar=(j == i_fill))
        if ex:
            raw_x, _reason, is_stop = ex
            px = CostModel.fill(raw_x, -side, costs.slip_frac(nominal_notional, dv[j], is_stop))
            pnl = side * (px - entry) - costs.round_trip_cost_per_unit(entry, px)
            return pnl / r_unit
    return None


@dataclass
class PlaybookStats:
    regime: str
    n: int = 0
    wins: int = 0
    r_values: list = field(default_factory=list)
    min_samples: int = 20

    @property
    def status(self) -> str:
        if self.n < self.min_samples:
            return "UNESTIMATED"
        if self.avg_loss_r <= 0 or math.isnan(self.avg_loss_r):
            return "UNESTIMATED"   # no losses observed => payoff ratio not credible
        return "ESTIMATED"

    @property
    def p(self) -> float:
        return self.wins / self.n if self.n else float("nan")

    @property
    def avg_win_r(self) -> float:
        w = [r for r in self.r_values if r > 0]
        return float(np.mean(w)) if w else float("nan")

    @property
    def avg_loss_r(self) -> float:
        lo = [-r for r in self.r_values if r <= 0]
        return float(np.mean(lo)) if lo else float("nan")

    @property
    def b(self) -> float:
        if math.isnan(self.avg_win_r) or math.isnan(self.avg_loss_r) or self.avg_loss_r <= 0:
            return float("nan")
        return self.avg_win_r / self.avg_loss_r

    @property
    def ev_r(self) -> float:
        """Net expected value per trade in R (costs already inside each R)."""
        return float(np.mean(self.r_values)) if self.n else float("nan")

    @property
    def kelly(self) -> float:
        return kelly_fraction(self.p, self.b)

    @property
    def half_kelly(self) -> float:
        return half_kelly(self.p, self.b)

    def summary(self) -> dict:
        lo, hi = wilson_interval(self.wins, self.n)
        return {
            "regime": self.regime, "playbook": PLAYBOOK_NAMES[self.regime], "status": self.status,
            "n": self.n, "p_win": self.p, "p_win_ci95_lo": lo, "p_win_ci95_hi": hi,
            "avg_win_R": self.avg_win_r, "avg_loss_R": self.avg_loss_r, "payoff_b": self.b,
            "net_ev_R": self.ev_r, "kelly_theoretical": self.kelly,
            "half_kelly_theoretical": self.half_kelly,
        }

    def add(self, r: float) -> None:
        self.n += 1
        self.wins += int(r > 0)
        self.r_values.append(float(r))
