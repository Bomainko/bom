"""REGIME LAB — Streamlit dashboard. PAPER TRADING ONLY.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from regime_lab import PAPER_BANNER, __version__, reports
from regime_lab.config import (HARD_MAX_DAILY_DRAWDOWN, HARD_MAX_RISK_PER_TRADE, REGIME_DISPLAY,
                               REGIMES, LabConfig)
from regime_lab.data import DataValidationError, synthetic_universe, validate_ohlcv
from regime_lab.engine import make_splits, run_lab
from regime_lab.features import FEATURE_DESCRIPTIONS
from regime_lab.strategy import PLAYBOOK_DOCS, PLAYBOOK_NAMES

st.set_page_config(page_title="REGIME LAB — paper trading", layout="wide")
st.markdown(f"""
<style>
.stApp {{ background:{reports.SURFACE}; color:{reports.TEXT}; }}
.banner {{ background:#3a1212; border:2px solid #ec4647; color:#fff; padding:10px 16px;
          border-radius:8px; font-weight:800; letter-spacing:.06em; text-align:center; font-size:1.15rem; }}
.claim {{ background:{reports.PANEL}; border-left:4px solid #d28e05; padding:10px 14px;
         border-radius:6px; color:{reports.TEXT}; font-size:.92rem; }}
.kill {{ background:#ec4647; color:#fff; padding:6px 12px; border-radius:6px; font-weight:800; text-align:center; }}
</style>""", unsafe_allow_html=True)
st.markdown(f'<div class="banner">⚠ {PAPER_BANNER} ⚠ — virtual money · no exchange connectivity · no leverage</div>',
            unsafe_allow_html=True)
st.title("REGIME LAB")
st.caption(f"v{__version__} · educational four-regime HMM research dashboard · not investment advice")
st.markdown(
    '<div class="claim"><b>Attributed, UNVERIFIED claim:</b> X user @SolSt1ne reported a Claude-based '
    'Hyperliquid perp desk turning $250 into $5,184.37 in 14 hours (148 trades, 101 W / 47 L, 64 skipped) '
    'and $126,341.22 all-time wallet P&amp;L. REGIME LAB has <b>not</b> reproduced or verified any of this. '
    'Nothing below is live trading; the post mentions 15x leverage, which can liquidate an account rapidly.</div>',
    unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar
sb = st.sidebar
sb.header("Data")
mode = sb.radio("Source", ["Synthetic demo data", "Upload 15m OHLCV CSV"], index=0)
n_assets = sb.slider("Assets (synthetic)", 1, 8, 4, disabled=mode != "Synthetic demo data")
n_bars = sb.slider("Bars per asset (synthetic)", 2000, 6000, 3000, step=500,
                   disabled=mode != "Synthetic demo data")
seed = sb.number_input("Seed", 0, 10_000, 42)
upload = sb.file_uploader("CSV: timestamp,symbol,open,high,low,close,volume", type="csv",
                          disabled=mode == "Synthetic demo data")

sb.header("Gate")
threshold = sb.slider("Regime-posterior threshold", 0.50, 0.99, 0.80, 0.01,
                      help="Model confidence in its own regime classification — NOT a trade-win probability.")
sb.header("Costs (simulated)")
fee_bps = sb.number_input("Fee, bps per side", 0.0, 50.0, 4.5, 0.5)
slip_bps = sb.number_input("Slippage, bps per side", 0.0, 100.0, 5.0, 0.5)
gap_bps = sb.number_input("Extra adverse slippage on stops (gap scenario), bps", 0.0, 200.0, 10.0, 1.0)
sb.header("Risk (hard-capped in code)")
risk_pt = sb.slider("Max modeled loss per trade", 0.001, HARD_MAX_RISK_PER_TRADE, HARD_MAX_RISK_PER_TRADE,
                    0.001, format="%.3f")
dd = sb.slider("Daily drawdown shutdown", 0.005, HARD_MAX_DAILY_DRAWDOWN, HARD_MAX_DAILY_DRAWDOWN,
               0.005, format="%.3f")
sb.caption("Starting virtual equity $250 · 1 concurrent position · no leverage. "
           "Hard limits live in regime_lab/config.py and are re-clamped by the Risk Manager.")
sb.header("Playbooks (hypotheses)")
enabled = {r: sb.checkbox(f"{REGIME_DISPLAY[r]}: {PLAYBOOK_NAMES[r]}", True, help=PLAYBOOK_DOCS[r])
           for r in REGIMES}

if "kill" not in st.session_state:
    st.session_state.kill = False
sb.header("KILL switch")
if st.session_state.kill:
    sb.markdown('<div class="kill">KILL ENGAGED — no new paper entries</div>', unsafe_allow_html=True)
    if sb.button("Release kill switch"):
        st.session_state.kill = False
        st.rerun()
elif sb.button("🛑 KILL", type="primary", width="stretch"):
    st.session_state.kill = True
    st.rerun()


# ---------------------------------------------------------------- data + run
@st.cache_data(show_spinner=False)
def load_frames(mode, n_assets, n_bars, seed, file_bytes):
    if mode == "Synthetic demo data":
        raw = synthetic_universe(n_assets, n_bars, int(seed))
    else:
        import io
        raw = pd.read_csv(io.BytesIO(file_bytes))
    return validate_ohlcv(raw)


@st.cache_resource(show_spinner=False)
def run(_frames, key, cfg_json, kill):
    cfg = LabConfig()
    d = json.loads(cfg_json)
    cfg.threshold = d["threshold"]
    cfg.costs.fee_bps, cfg.costs.slippage_bps, cfg.costs.stop_gap_extra_bps = d["costs"]
    cfg.risk.risk_per_trade, cfg.risk.daily_drawdown_limit = d["risk"]
    for r, on in d["enabled"].items():
        cfg.playbooks[r].enabled = on
    kill_at = make_splits(_frames, cfg).val_end if kill else None
    return run_lab(_frames, cfg, kill_at=kill_at)


if mode != "Synthetic demo data" and upload is None:
    st.info("Upload a CSV, or switch to synthetic demo data. Real data is never fabricated.")
    st.stop()
try:
    frames, val_reports = load_frames(mode, n_assets, n_bars, seed,
                                      upload.getvalue() if upload is not None else None)
except DataValidationError as exc:
    st.error(f"Data validation failed: {exc}")
    st.stop()
if len(frames) > 8:
    st.warning("More than 8 symbols — using the first 8.")
    frames = dict(list(frames.items())[:8])

cfg_json = json.dumps({"threshold": threshold, "costs": [fee_bps, slip_bps, gap_bps], "risk": [risk_pt, dd],
                       "enabled": enabled}, sort_keys=True)
key = (mode, n_assets, n_bars, seed, upload.name if upload else None)
with st.spinner("Fitting HMMs on the training window and replaying the test window…"):
    res = run(frames, key, cfg_json, st.session_state.kill)

if res.synthetic:
    st.warning("DATA: SYNTHETIC DEMO — generated by regime_lab.data.synthetic_ohlcv, not market history.")

# ---------------------------------------------------------------- replay cursor
times = list(res.equity["timestamp"])
cursor_i = st.slider("Replay cursor (test window bar)", 0, len(times) - 1, len(times) - 1)
cursor = times[cursor_i]
st.caption(f"Bar close: **{cursor}** · model **{res.model_version}** · "
           f"train < {res.splits.train_end} ≤ validation < {res.splits.val_end} ≤ test ≤ {res.splits.test_end}")

snap = reports.snapshot(res, cursor)
c1, c2 = st.columns([3, 2])
with c1:
    st.plotly_chart(reports.posterior_bars(snap, res.config.threshold), theme=None, width="stretch")
with c2:
    st.subheader("UNCLEAR — no entry")
    unclear = snap[snap["regime"] == "UNCLEAR"]
    if unclear.empty:
        st.write("No asset below the gate at this bar.")
    else:
        u = unclear[["symbol", "p_max", "action"]].copy()
        u["top_state"] = [REGIME_DISPLAY[REGIMES[int(np.nanargmax(r))]] if not np.isnan(r).all() else "—"
                          for r in unclear[[f"p_{x}" for x in REGIMES]].to_numpy()]
        st.dataframe(u, hide_index=True, width="stretch")
    eqrow = res.equity[res.equity["timestamp"] == cursor].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Virtual equity", f"${eqrow['equity']:.2f}",
              f"{eqrow['equity'] / res.config.risk.starting_equity - 1:+.2%}")
    m2.metric("In position", "yes" if eqrow["in_position"] else "no")
    m3.metric("Entries halted", "yes" if eqrow["halted"] else "no")

st.subheader("Ranked paper opportunities at this bar")
opp = snap[snap["action"].astype(str).str.startswith(("APPROVED", "SKIP_RANKED", "SKIP_POSITION",
                                                     "SKIP_KILL", "SKIP_DAILY", "SKIP_NEGATIVE",
                                                     "SKIP_UNESTIMATED"))]
cols = [c for c in ["rank", "symbol", "regime", "p_max", "playbook", "side", "estimate_status", "p_win",
                    "avg_win_R", "avg_loss_R", "net_ev_R", "kelly", "half_kelly", "stop", "target", "action"]
        if c in opp]
if opp.empty:
    st.write("No gated signal at this bar (most bars have none — that is normal).")
else:
    st.dataframe(opp.sort_values("net_ev_R", ascending=False, na_position="last")[cols],
                 hide_index=True, width="stretch")
st.caption("p_win and EV come from hypothetical trades in the validation window, net of fees and slippage. "
           "Kelly / half-Kelly are shown for education only; size is capped independently at "
           f"{res.config.risk.risk_per_trade:.1%}"
           " modeled loss per trade. UNESTIMATED playbooks (too few samples) are never traded.")

st.plotly_chart(reports.equity_chart(res, upto=cursor), theme=None, width="stretch")
mt = pd.DataFrame({k: {kk: vv for kk, vv in v.items()} for k, v in res.metrics.items()}).T
st.dataframe(mt, width="stretch")

tabs = st.tabs(["Decision trace", "Paper trades", "Playbook stats", "State labels", "Validation", "Data", "Limitations"])
with tabs[0]:
    sym = st.selectbox("Asset", sorted(res.models))
    st.plotly_chart(reports.posterior_timeseries(res, sym, upto=cursor), theme=None, width="stretch")
    d = res.decisions
    trace = d[((d["symbol"] == sym) | (d["symbol"] == "*")) & (d["timestamp"] <= cursor)]
    only_interesting = st.checkbox("Hide NO_SIGNAL rows", True)
    if only_interesting:
        trace = trace[trace["action"] != "NO_SIGNAL"]
    st.dataframe(trace.sort_values("timestamp", ascending=False).dropna(axis=1, how="all"),
                 hide_index=True, width="stretch", height=380)
    st.download_button("Export full decision log (CSV)", res.decisions.to_csv(index=False), "decision_log.csv")
with tabs[1]:
    st.dataframe(res.trades, hide_index=True, width="stretch")
    st.download_button("Export paper trades (CSV)", res.trades.to_csv(index=False), "paper_trades.csv")
    st.download_button("Export equity curve (CSV)", res.equity.to_csv(index=False), "equity.csv")
with tabs[2]:
    for r in REGIMES:
        st.markdown(f"**{REGIME_DISPLAY[r]} → {PLAYBOOK_NAMES[r]}**: {PLAYBOOK_DOCS[r]} "
                    f"(stop {res.config.playbooks[r].stop_atr}×ATR, target {res.config.playbooks[r].target_atr}×ATR, "
                    f"max hold {res.config.playbooks[r].max_hold_bars} bars)")
    stats = pd.DataFrame([s.summary() for s in res.stats.values()])
    st.dataframe(stats, hide_index=True, width="stretch")
    st.download_button("Export playbook stats (CSV)", stats.to_csv(index=False), "playbook_stats.csv")
with tabs[3]:
    st.write("Features (fitted & scaled on the training window only):")
    st.json(FEATURE_DESCRIPTIONS)
    for s, m in res.models.items():
        with st.expander(f"{s} — how the 4 states were named"):
            for line in m.labeling.reasoning:
                st.write("• " + line)
            for w in m.labeling.warnings:
                st.warning(w)
            st.dataframe(pd.DataFrame(m.labeling.table), hide_index=True, width="stretch")
            st.write("Transition matrix (rows = from state):")
            st.dataframe(pd.DataFrame(m.hmm.transmat).round(4), width="stretch")
with tabs[4]:
    cal = reports.playbook_calibration(res)
    st.plotly_chart(reports.playbook_figure(cal), theme=None, width="stretch")
    st.dataframe(cal, hide_index=True, width="stretch")
    acc = reports.regime_accuracy(res)
    if acc is not None:
        a, b = st.columns(2)
        a.plotly_chart(reports.confusion_figure(acc, res.config.threshold), theme=None, width="stretch")
        b.plotly_chart(reports.reliability_figure(acc), theme=None, width="stretch")
    else:
        st.info("Regime confusion / reliability plots need ground truth, available only for synthetic data.")
with tabs[5]:
    st.dataframe(pd.DataFrame([r.as_dict() for r in val_reports.values()]), hide_index=True,
                 width="stretch")
with tabs[6]:
    st.markdown(open(__file__.replace("app.py", "LIMITATIONS.md")).read())
