"""Configuration and HARD risk limits.

The hard limits below are module constants enforced by ``risk.RiskManager``.
User configuration may be *stricter* than these limits, never looser: the
risk manager clamps every configured value to them. They live in code, outside
any LLM-generated text or UI input.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

from . import __version__

# ---- HARD LIMITS (not user-configurable upward) ----------------------------
HARD_MAX_RISK_PER_TRADE = 0.01      # max modeled account loss per simulated trade (1%)
HARD_MAX_DAILY_DRAWDOWN = 0.03      # daily virtual drawdown shutdown (3%)
HARD_MAX_LEVERAGE = 1.0             # no leverage: position notional <= equity
HARD_MAX_CONCURRENT_POSITIONS = 1   # one concurrent position across all assets

REGIMES = ("TREND_UP", "TREND_DOWN", "CHOP", "SQUEEZE")
REGIME_DISPLAY = {
    "TREND_UP": "TREND UP",
    "TREND_DOWN": "TREND DOWN",
    "CHOP": "CHOP",
    "SQUEEZE": "SQUEEZE",
}
UNCLEAR = "UNCLEAR"


@dataclass
class FeatureConfig:
    ret_window: int = 8          # bars for multi-bar log return
    vol_window: int = 16         # bars for realized volatility
    volume_window: int = 32      # bars for volume normalisation
    ma_window: int = 32          # bars for moving-average distance
    atr_window: int = 14         # bars for ATR (used by playbooks, not by the HMM)
    range_window: int = 20       # bars for range high/low (playbooks)


@dataclass
class HMMConfig:
    n_states: int = 4
    n_iter: int = 60
    tol: float = 1e-4
    n_restarts: int = 3
    var_floor: float = 1e-3
    seed: int = 7
    sticky_prior: float = 0.9    # initial self-transition probability


@dataclass
class SplitConfig:
    train_frac: float = 0.50     # HMM + scaler fitting
    val_frac: float = 0.25       # playbook statistics estimation (out of HMM sample)
    # remainder = test: simulated paper trading (unseen by both fits)


@dataclass
class CostConfig:
    fee_bps: float = 4.5             # per side, charged on notional
    slippage_bps: float = 5.0        # per side, adverse
    stop_gap_extra_bps: float = 10.0  # extra adverse slippage on stop fills (gap scenario)
    impact_coef_bps: float = 50.0    # extra bps per 100% participation of bar dollar volume
    min_bar_dollar_volume: float = 10_000.0
    max_participation: float = 0.01  # notional must be <= 1% of bar dollar volume


@dataclass
class PlaybookConfig:
    stop_atr: float = 1.5
    target_atr: float = 2.0
    max_hold_bars: int = 16
    enabled: bool = True


def default_playbooks() -> dict:
    return {
        "TREND_UP": PlaybookConfig(stop_atr=1.5, target_atr=3.0, max_hold_bars=24),
        "TREND_DOWN": PlaybookConfig(stop_atr=1.5, target_atr=3.0, max_hold_bars=24),
        "CHOP": PlaybookConfig(stop_atr=1.0, target_atr=1.0, max_hold_bars=12),
        "SQUEEZE": PlaybookConfig(stop_atr=1.0, target_atr=2.5, max_hold_bars=24),
    }


@dataclass
class RiskConfig:
    starting_equity: float = 250.0
    risk_per_trade: float = 0.01
    daily_drawdown_limit: float = 0.03
    max_leverage: float = 1.0
    max_concurrent_positions: int = 1


@dataclass
class StrategyConfig:
    min_samples: int = 20        # playbook trades required before p is "estimated"
    min_ev_r: float = 0.0        # minimum net EV (in R) to approve a candidate


@dataclass
class LabConfig:
    threshold: float = 0.80
    bar_minutes: int = 15
    features: FeatureConfig = field(default_factory=FeatureConfig)
    hmm: HMMConfig = field(default_factory=HMMConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    playbooks: dict = field(default_factory=default_playbooks)
    risk: RiskConfig = field(default_factory=RiskConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:8]

    def model_version(self) -> str:
        return f"regime-lab-{__version__}+cfg.{self.fingerprint()}"
