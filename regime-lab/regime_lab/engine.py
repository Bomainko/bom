"""Pipeline: fit (train) -> estimate playbooks (validation) -> paper replay (test).

Chronology (global timestamps across all assets):
    [ train: scaler + HMM fit ][ validation: playbook stats ][ test: paper replay ]
The test window is never used to fit or estimate anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import REGIMES, UNCLEAR, LabConfig
from .costs import CostModel
from .features import HMM_FEATURES, TrainScaler, compute_features
from .hmm import GaussianHMM, StateLabeling, fit_hmm, label_states
from .risk import RiskManager
from .strategy import (PLAYBOOK_NAMES, PlaybookStats, Position, levels, playbook_signal,
                       risk_per_unit, simulate_unit_trade)


def gate(posterior: np.ndarray, threshold: float) -> tuple[str, float]:
    """Confidence gate on the 4-state regime posterior (ordered like REGIMES).

    This is the model's confidence in its OWN regime classification. It is not a
    calibrated probability that any trade will win.
    """
    if posterior is None or np.isnan(posterior).any():
        return UNCLEAR, float("nan")
    k = int(np.argmax(posterior))
    pmax = float(posterior[k])
    return (REGIMES[k] if pmax >= threshold else UNCLEAR), pmax


@dataclass
class AssetModel:
    symbol: str
    bars: pd.DataFrame
    feats: pd.DataFrame
    scaler: TrainScaler
    hmm: GaussianHMM
    labeling: StateLabeling
    posterior: np.ndarray   # (T, 4) filtered, columns ordered as REGIMES
    valid: np.ndarray       # (T,) bool: features complete at t


@dataclass
class Splits:
    train_end: pd.Timestamp   # exclusive
    val_end: pd.Timestamp     # exclusive
    test_end: pd.Timestamp    # inclusive

    def as_dict(self):
        return {k: str(v) for k, v in self.__dict__.items()}


@dataclass
class LabResult:
    config: LabConfig
    model_version: str
    splits: Splits
    models: dict
    stats: dict
    decisions: pd.DataFrame
    trades: pd.DataFrame
    equity: pd.DataFrame
    metrics: dict = field(default_factory=dict)
    synthetic: bool = False


def make_splits(frames: dict, cfg: LabConfig) -> Splits:
    ts = sorted(set().union(*[set(f.index) for f in frames.values()]))
    n = len(ts)
    i_tr = int(n * cfg.split.train_frac)
    i_va = int(n * (cfg.split.train_frac + cfg.split.val_frac))
    if not (0 < i_tr < i_va < n):
        raise ValueError("invalid split fractions")
    return Splits(ts[i_tr], ts[i_va], ts[-1])


def fit_asset(symbol: str, bars: pd.DataFrame, splits: Splits, cfg: LabConfig) -> AssetModel:
    feats = compute_features(bars, cfg.features)
    train_mask = bars.index < splits.train_end
    scaler = TrainScaler().fit(feats[train_mask])           # TRAIN ONLY
    Z = scaler.transform(feats)
    model = fit_hmm(Z[train_mask], cfg.hmm)                 # TRAIN ONLY
    post_raw, _ = model.filter(Z)                           # causal, every bar
    occ = np.bincount(post_raw[train_mask].argmax(1), minlength=model.n_states) / max(train_mask.sum(), 1)
    raw_means = scaler.inverse(model.means)
    labeling = label_states(model, raw_means, HMM_FEATURES, occ)
    post = post_raw[:, labeling.regime_index()]
    valid = ~np.isnan(Z).any(axis=1)
    post[~valid] = np.nan  # no decision on incomplete features (gap / warm-up)
    return AssetModel(symbol, bars, feats, scaler, model, labeling, post, valid)


def _feat_row(m: AssetModel, i: int) -> dict:
    return {k: float(m.feats[k].iloc[i]) for k in ("lr1", "ma_dist", "range_hi", "range_lo", "atr")}


def estimate_playbooks(models: dict, splits: Splits, cfg: LabConfig, threshold: float) -> dict:
    """Hypothetical-trade statistics on the VALIDATION window only."""
    costs = CostModel(cfg.costs)
    stats = {r: PlaybookStats(r, min_samples=cfg.strategy.min_samples) for r in REGIMES}
    nominal = cfg.risk.starting_equity
    for m in models.values():
        b = m.bars
        o, h, lo, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        dv = c * b["volume"].to_numpy(float)
        idx = b.index
        start = int(np.searchsorted(idx, splits.train_end))
        end = int(np.searchsorted(idx, splits.val_end))   # trades must finish before test
        i = start
        while i < end:
            label, _ = gate(m.posterior[i], threshold)
            if label == UNCLEAR or not cfg.playbooks[label].enabled:
                i += 1
                continue
            f = _feat_row(m, i)
            side = playbook_signal(label, c[i], f)
            if side == 0:
                i += 1
                continue
            r = simulate_unit_trade(o, h, lo, c, dv, i, side, f["atr"], cfg.playbooks[label],
                                    costs, nominal, end)
            if r is not None:
                stats[label].add(r)
            i += 1  # overlapping hypothetical trades allowed: each signal is one sample
    return stats


def run_test(models: dict, stats: dict, splits: Splits, cfg: LabConfig, threshold: float,
             kill_at: pd.Timestamp | None = None, model_version: str = "",
             log_decisions: bool = True):
    """Bar-by-bar paper replay over the TEST window with the risk manager."""
    costs = CostModel(cfg.costs)
    rm = RiskManager(cfg.risk, cfg.costs)
    equity = cfg.risk.starting_equity          # realized
    prev_marked = equity
    pos: Position | None = None
    pending: dict | None = None
    decisions, trades, curve = [], [], []
    syms = sorted(models)
    arr = {}
    for s in syms:
        b = models[s].bars
        arr[s] = {
            "o": b["open"].to_numpy(float), "h": b["high"].to_numpy(float),
            "l": b["low"].to_numpy(float), "c": b["close"].to_numpy(float),
            "dv": (b["close"] * b["volume"]).to_numpy(float),
            "pos": {t: i for i, t in enumerate(b.index)},
        }
    timeline = sorted(t for t in set().union(*[set(models[s].bars.index) for s in syms])
                      if splits.val_end <= t <= splits.test_end)
    fees_total = slip_total = 0.0

    def ev(ts, sym, action, **kw):
        if log_decisions:
            decisions.append({"timestamp": ts, "symbol": sym, "kind": "EVENT", "action": action,
                              "model_version": model_version, **kw})

    def close_position(ts, raw_px, reason, is_stop, dv):
        nonlocal pos, equity, fees_total, slip_total
        frac = costs.slip_frac(pos.qty * raw_px, dv, is_stop)
        px = CostModel.fill(raw_px, -pos.side, frac)
        fee = costs.fee(pos.qty * px)
        gross = pos.side * (px - pos.entry_px) * pos.qty
        pnl = gross - pos.entry_fee - fee
        equity += gross - fee          # entry fee already deducted at fill
        slip_exit = abs(px - raw_px) * pos.qty
        fees_total += fee
        slip_total += slip_exit
        trades.append({
            "symbol": pos.symbol, "regime": pos.regime, "playbook": PLAYBOOK_NAMES[pos.regime],
            "side": "LONG" if pos.side > 0 else "SHORT", "entry_ts": pos.entry_ts, "exit_ts": ts,
            "qty": pos.qty, "entry_raw": pos.entry_raw, "entry_px": pos.entry_px,
            "exit_raw": raw_px, "exit_px": px, "stop": pos.stop, "target": pos.target,
            "exit_reason": reason, "bars_held": pos.bars_held,
            "fees": pos.entry_fee + fee, "slippage_cost": pos.entry_slip_cost + slip_exit,
            "net_pnl": pnl, "R": pnl / (pos.risk_unit * pos.qty) if pos.risk_unit > 0 else float("nan"),
            "modeled_max_loss": pos.risk_unit * pos.qty, "equity_after": equity,
            "p_win_est": pos.meta.get("p_win"), "ev_R_est": pos.meta.get("ev_R"),
            "model_version": model_version,
        })
        ev(ts, pos.symbol, "EXIT", reason=reason, price=px, qty=pos.qty, pnl=pnl, fees=fee,
           slippage=slip_exit, equity=equity)
        pos = None

    for t in timeline:
        day = t.date()
        # ---- A/B: fills and exits on this bar ----------------------------------
        for s in syms:
            i = arr[s]["pos"].get(t)
            if i is None:
                continue
            a = arr[s]
            if pending and pending["symbol"] == s:
                p = pending
                pending = None
                raw = a["o"][i]
                side = p["side"]
                blocked = rm.gate_reason(day, 0)
                if blocked:
                    ev(t, s, "CANCEL", reason=blocked)
                elif (side > 0 and (raw <= p["stop"] or raw >= p["target"])) or \
                        (side < 0 and (raw >= p["stop"] or raw <= p["target"])):
                    ev(t, s, "CANCEL", reason="GAP_THROUGH_LEVEL", price=raw)
                else:
                    frac = costs.slip_frac(equity, a["dv"][i])
                    entry = CostModel.fill(raw, side, frac)
                    r_unit = risk_per_unit(side, entry, p["stop"], costs,
                                           costs.slip_frac(equity, a["dv"][i], True))
                    sz = rm.size(equity, entry, r_unit, p["half_kelly"], a["dv"][i])
                    if not sz.approved:
                        ev(t, s, "CANCEL", reason=sz.reason)
                    else:
                        fee = costs.fee(sz.qty * entry)
                        equity -= fee
                        fees_total += fee
                        slip_in = abs(entry - raw) * sz.qty
                        slip_total += slip_in
                        pos = Position(s, p["regime"], side, sz.qty, p["stop"], p["target"],
                                       cfg.playbooks[p["regime"]].max_hold_bars, entry_ts=t,
                                       entry_raw=raw, entry_px=entry, entry_fee=fee,
                                       entry_slip_cost=slip_in, risk_unit=r_unit, meta=p)
                        ev(t, s, "ENTRY_FILL", price=entry, qty=sz.qty, fees=fee, slippage=slip_in,
                           risk_fraction=sz.risk_fraction, modeled_loss=sz.modeled_loss,
                           notional=sz.notional, stop=p["stop"], target=p["target"], equity=equity)
            if pos and pos.symbol == s:
                ex = pos.check_exit(a["o"][i], a["h"][i], a["l"][i], a["c"][i],
                                    first_bar=(pos.entry_ts == t))
                if ex:
                    close_position(t, ex[0], ex[1], ex[2], a["dv"][i])

        # ---- C: mark, kill switch, daily drawdown --------------------------------
        def mark():
            if pos is None:
                return equity
            i = arr[pos.symbol]["pos"].get(t)
            if i is None:
                return equity + pos.unrealized(pos.meta.get("last_close", pos.entry_px))
            pos.meta["last_close"] = arr[pos.symbol]["c"][i]
            return equity + pos.unrealized(arr[pos.symbol]["c"][i])

        marked = mark()
        if kill_at is not None and t >= kill_at and not rm.kill_engaged:
            rm.engage_kill()
            ev(t, "*", "KILL_SWITCH_ENGAGED")
            pending = None
            if pos:
                i = arr[pos.symbol]["pos"].get(t)
                if i is not None:
                    close_position(t, arr[pos.symbol]["c"][i], "KILL", False, arr[pos.symbol]["dv"][i])
            marked = mark()
        if rm.on_mark(day, marked, prev_marked):
            ev(t, "*", "DAILY_DD_SHUTDOWN", equity=marked, day_start_equity=rm.day_start_equity)
            pending = None
            if pos:
                i = arr[pos.symbol]["pos"].get(t)
                if i is not None:
                    close_position(t, arr[pos.symbol]["c"][i], "RISK_SHUTDOWN", False,
                                   arr[pos.symbol]["dv"][i])
            marked = mark()
        prev_marked = marked
        curve.append({"timestamp": t, "equity": marked, "realized_equity": equity,
                      "in_position": pos is not None, "halted": rm.is_halted(day) or rm.kill_engaged})

        # ---- D: decisions at bar close -------------------------------------------
        cands = []
        rows_t = []
        for s in syms:
            i = arr[s]["pos"].get(t)
            if i is None:
                continue
            m = models[s]
            post = m.posterior[i]
            row = {"timestamp": t, "symbol": s, "kind": "ESTIMATE", "model_version": model_version,
                   "data_ts": t, "close": arr[s]["c"][i], "threshold": threshold}
            for k, r in enumerate(REGIMES):
                row[f"p_{r}"] = float(post[k]) if m.valid[i] else float("nan")
            if not m.valid[i]:
                row.update(regime=UNCLEAR, p_max=float("nan"), action="SKIP_NO_DATA")
                rows_t.append(row)
                continue
            label, pmax = gate(post, threshold)
            row.update(regime=label, p_max=pmax)
            if label == UNCLEAR:
                row["action"] = "SKIP_UNCLEAR"
                rows_t.append(row)
                continue
            pb = cfg.playbooks[label]
            row["playbook"] = PLAYBOOK_NAMES[label]
            if not pb.enabled:
                row["action"] = "SKIP_PLAYBOOK_DISABLED"
                rows_t.append(row)
                continue
            f = _feat_row(m, i)
            side = playbook_signal(label, arr[s]["c"][i], f)
            if side == 0:
                row["action"] = "NO_SIGNAL"
                rows_t.append(row)
                continue
            st = stats[label]
            row.update(side="LONG" if side > 0 else "SHORT", estimate_status=st.status,
                       n_samples=st.n)
            if st.status != "ESTIMATED":
                row["action"] = "SKIP_UNESTIMATED"  # never invent a positive EV
                rows_t.append(row)
                continue
            row.update(p_win=st.p, avg_win_R=st.avg_win_r, avg_loss_R=st.avg_loss_r,
                       net_ev_R=st.ev_r, kelly=st.kelly, half_kelly=st.half_kelly)
            if not (st.ev_r > cfg.strategy.min_ev_r):
                row["action"] = "SKIP_NEGATIVE_EV"
                rows_t.append(row)
                continue
            stop, target = levels(side, arr[s]["c"][i], f["atr"], pb)
            row.update(stop=stop, target=target)
            cands.append(row)
            rows_t.append(row)

        cands.sort(key=lambda r: r["net_ev_R"], reverse=True)
        n_open = int(pos is not None) + int(pending is not None)
        for rank, row in enumerate(cands, 1):
            row["rank"] = rank
            blocked = rm.gate_reason(day, n_open)
            if blocked:
                row["action"] = f"SKIP_{blocked}"
            elif rank > 1:
                row["action"] = "SKIP_RANKED_BELOW_TOP"
            else:
                row["action"] = "APPROVED_PAPER_ENTRY"
                pending = {"symbol": row["symbol"], "regime": row["regime"],
                           "side": 1 if row["side"] == "LONG" else -1, "stop": row["stop"],
                           "target": row["target"], "half_kelly": row["half_kelly"],
                           "p_win": row["p_win"], "ev_R": row["net_ev_R"], "signal_ts": t}
                n_open += 1
        for row in rows_t:
            row["equity"] = marked
        if log_decisions:
            decisions.extend(rows_t)

    # flatten anything left at the end of the window (mark at last close)
    if pos:
        s = pos.symbol
        close_position(timeline[-1], arr[s]["c"][-1], "END_OF_TEST", False, arr[s]["dv"][-1])
        curve[-1]["equity"] = equity
        curve[-1]["realized_equity"] = equity

    dec = pd.DataFrame(decisions)
    tr = pd.DataFrame(trades)
    eq = pd.DataFrame(curve)
    return dec, tr, eq, {"fees_total": fees_total, "slippage_total": slip_total}


# --------------------------------------------------------------------------
# metrics & baselines
# --------------------------------------------------------------------------
def max_drawdown(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    peak = series.cummax()
    return float(((series - peak) / peak).min())


def summarize(eq: pd.DataFrame, tr: pd.DataFrame, start_equity: float, extra: dict) -> dict:
    final = float(eq["equity"].iloc[-1]) if len(eq) else start_equity
    out = {
        "start_equity": start_equity, "final_equity": final,
        "net_return": final / start_equity - 1.0,
        "max_drawdown": max_drawdown(eq["equity"]) if len(eq) else 0.0,
        "n_trades": int(len(tr)),
    }
    if len(tr):
        wins = tr["net_pnl"] > 0
        gl = -tr.loc[~wins, "net_pnl"].sum()
        out.update(win_rate=float(wins.mean()), avg_R=float(tr["R"].mean()),
                   profit_factor=float(tr.loc[wins, "net_pnl"].sum() / gl) if gl > 0 else float("nan"),
                   worst_trade_R=float(tr["R"].min()))
    else:
        out.update(win_rate=float("nan"), avg_R=float("nan"), profit_factor=float("nan"),
                   worst_trade_R=float("nan"))
    out.update(extra)
    return out


def buy_and_hold(models: dict, splits: Splits, cfg: LabConfig) -> pd.DataFrame:
    """Equal-weight, no-leverage buy & hold over the test window, with costs."""
    costs = CostModel(cfg.costs)
    eq0 = cfg.risk.starting_equity
    syms = sorted(models)
    per = eq0 / len(syms)
    series = []
    for s in syms:
        b = models[s].bars
        b = b[(b.index >= splits.val_end) & (b.index <= splits.test_end)]
        if b.empty:
            continue
        entry = CostModel.fill(b["open"].iloc[0], 1, cfg.costs.slippage_bps / 1e4)
        qty = per / (entry * (1 + cfg.costs.fee_bps / 1e4))
        val = qty * b["close"] * (1 - (cfg.costs.slippage_bps + cfg.costs.fee_bps) / 1e4)
        series.append(val.rename(s))
    df = pd.concat(series, axis=1).sort_index().ffill()
    return pd.DataFrame({"timestamp": df.index, "equity": df.sum(axis=1).to_numpy()})


def random_baseline(models: dict, splits: Splits, cfg: LabConfig, seed: int = 0) -> pd.DataFrame:
    """Same risk/cost engine, but regime + direction chosen uniformly at random."""
    rng = np.random.default_rng(seed)
    fake_models = {}
    for s, m in models.items():
        T = len(m.bars)
        post = rng.dirichlet(np.full(4, 0.3), size=T)
        post[~m.valid] = np.nan
        fake_models[s] = AssetModel(s, m.bars, m.feats, m.scaler, m.hmm, m.labeling, post, m.valid)
    stats = {r: PlaybookStats(r, n=100, wins=50, r_values=[1.0] * 50 + [-0.98] * 50)
             for r in REGIMES}  # tiny positive EV so the random strategy actually trades
    _, tr, eq, _ = run_test(fake_models, stats, splits, cfg, threshold=0.0, log_decisions=False)
    return eq[["timestamp", "equity"]]


def run_lab(frames: dict, cfg: LabConfig, kill_at: pd.Timestamp | None = None,
            with_baselines: bool = True) -> LabResult:
    splits = make_splits(frames, cfg)
    models = {s: fit_asset(s, b, splits, cfg) for s, b in frames.items()}
    version = cfg.model_version()
    stats = estimate_playbooks(models, splits, cfg, cfg.threshold)
    dec, tr, eq, extra = run_test(models, stats, splits, cfg, cfg.threshold, kill_at, version)
    metrics = {"system": summarize(eq, tr, cfg.risk.starting_equity, extra)}
    if with_baselines:
        bh = buy_and_hold(models, splits, cfg)
        metrics["buy_and_hold"] = {"final_equity": float(bh["equity"].iloc[-1]),
                                   "net_return": float(bh["equity"].iloc[-1]) / cfg.risk.starting_equity - 1,
                                   "max_drawdown": max_drawdown(bh["equity"])}
        st0 = estimate_playbooks(models, splits, cfg, 0.0)
        _, tr0, eq0, ex0 = run_test(models, st0, splits, cfg, 0.0, None, version, log_decisions=False)
        metrics["no_gate"] = summarize(eq0, tr0, cfg.risk.starting_equity, ex0)
        rb = random_baseline(models, splits, cfg, seed=cfg.hmm.seed)
        metrics["random_entries"] = {"final_equity": float(rb["equity"].iloc[-1]),
                                     "net_return": float(rb["equity"].iloc[-1]) / cfg.risk.starting_equity - 1,
                                     "max_drawdown": max_drawdown(rb["equity"])}
        eq = eq.merge(bh.rename(columns={"equity": "buy_and_hold"}), on="timestamp", how="left")
        eq = eq.merge(eq0[["timestamp", "equity"]].rename(columns={"equity": "no_gate"}), on="timestamp", how="left")
        eq = eq.merge(rb.rename(columns={"equity": "random_entries"}), on="timestamp", how="left")
    synthetic = any(b.attrs.get("synthetic") or "regime_true" in b.columns for b in frames.values())
    return LabResult(cfg, version, splits, models, stats, dec, tr, eq, metrics, synthetic)


def math_isnan(x) -> bool:
    try:
        return math.isnan(x)
    except TypeError:
        return False
