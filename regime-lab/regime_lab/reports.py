"""Validation metrics and Plotly figures (dark theme). Shared by the app and CLI."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import REGIME_DISPLAY, REGIMES, UNCLEAR

SURFACE = "#191919"
PANEL = "#222222"
TEXT = "#efefef"
TEXT2 = "#9c9c9c"
GRID = "#333333"
# categorical slots 1-4 of the validated reference palette, dark-mode steps
REGIME_COLORS = {"TREND_UP": "#338ced", "TREND_DOWN": "#e76624", "CHOP": "#00a888", "SQUEEZE": "#d28e05"}
SERIES = {"system": "#338ced", "buy_and_hold": "#e76624", "no_gate": "#00a888", "random_entries": "#d28e05"}
THRESHOLD_COLOR = "#ec4647"


def _layout(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=TEXT, size=15), x=0, xanchor="left"),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(color=TEXT2, size=12),
        height=height, margin=dict(l=70, r=20, t=60, b=50),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right",
                    font=dict(color=TEXT)),
        hoverlabel=dict(bgcolor=PANEL, font_color=TEXT),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True, tickfont=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True, tickfont=dict(color=TEXT2))
    return fig


def snapshot(result, ts) -> pd.DataFrame:
    """Per-asset posterior + gate at timestamp ``ts`` (last bar <= ts)."""
    d = result.decisions
    est = d[(d["kind"] == "ESTIMATE") & (d["timestamp"] <= ts)]
    return est.sort_values("timestamp").groupby("symbol").tail(1).sort_values("symbol")


def posterior_bars(snap: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    syms = list(snap["symbol"])[::-1]
    s = snap.set_index("symbol").loc[syms]
    for r in REGIMES[::-1]:
        fig.add_bar(y=syms, x=s[f"p_{r}"], orientation="h", name=REGIME_DISPLAY[r],
                    marker=dict(color=REGIME_COLORS[r], line=dict(color=SURFACE, width=2)),
                    hovertemplate="%{y} · " + REGIME_DISPLAY[r] + ": %{x:.3f}<extra></extra>")
    fig.add_vline(x=threshold, line=dict(color=THRESHOLD_COLOR, width=2, dash="dash"),
                  annotation=dict(text=f"gate {threshold:.2f}", font=dict(color=TEXT)),
                  annotation_position="bottom right")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05,
                      legend=dict(traceorder="reversed"))
    fig.update_xaxes(range=[0, 1.0], title="filtered posterior P(regime | data through bar close)")
    return _layout(fig, "Four-regime posterior per asset", height=max(260, 70 * len(syms) + 90))


def posterior_timeseries(result, symbol: str, upto=None) -> go.Figure:
    m = result.models[symbol]
    idx = m.bars.index
    mask = idx >= result.splits.train_end
    if upto is not None:
        mask &= idx <= upto
    fig = go.Figure()
    for k, r in enumerate(REGIMES):
        fig.add_scatter(x=idx[mask], y=m.posterior[mask, k], mode="lines", stackgroup="p",
                        name=REGIME_DISPLAY[r], line=dict(width=0.5, color=REGIME_COLORS[r]),
                        hovertemplate="%{x}<br>" + REGIME_DISPLAY[r] + ": %{y:.3f}<extra></extra>")
    fig.add_hline(y=result.config.threshold, line=dict(color=THRESHOLD_COLOR, width=2, dash="dash"))
    fig.add_vline(x=result.splits.val_end, line=dict(color=TEXT2, width=1, dash="dot"),
                  annotation=dict(text="test window →", font=dict(color=TEXT2)))
    fig.update_yaxes(range=[0, 1], title="posterior (stacked)")
    return _layout(fig, f"{symbol}: filtered posterior over time (validation + test)")


def equity_chart(result, upto=None) -> go.Figure:
    eq = result.equity if upto is None else result.equity[result.equity["timestamp"] <= upto]
    fig = go.Figure()
    names = {"equity": ("REGIME LAB (paper)", "system"), "buy_and_hold": ("Buy & hold, equal weight", "buy_and_hold"),
             "no_gate": ("Same rules, no 0.80 gate", "no_gate"), "random_entries": ("Random entries, same risk", "random_entries")}
    for col, (label, key) in names.items():
        if col in eq:
            fig.add_scatter(x=eq["timestamp"], y=eq[col], mode="lines", name=label,
                            line=dict(color=SERIES[key], width=2.5 if col == "equity" else 2),
                            hovertemplate="%{x}<br>" + label + ": $%{y:.2f}<extra></extra>")
    fig.add_hline(y=result.config.risk.starting_equity, line=dict(color=TEXT2, width=1, dash="dot"))
    fig.update_yaxes(title="virtual equity (USD)")
    return _layout(fig, "Virtual equity — SIMULATED, test window only", height=380)


def regime_accuracy(result) -> pd.DataFrame | None:
    """Synthetic data only: compare filtered top state with ground truth."""
    rows = []
    for s, m in result.models.items():
        if "regime_true" not in m.bars:
            return None
        mask = (m.bars.index >= result.splits.train_end) & m.valid
        p = m.posterior[mask]
        rows.append(pd.DataFrame({
            "symbol": s, "true": m.bars["regime_true"].to_numpy()[mask],
            "pred": np.array(REGIMES)[p.argmax(1)], "p_max": p.max(1),
        }))
    return pd.concat(rows, ignore_index=True) if rows else None


def confusion_figure(acc: pd.DataFrame, threshold: float) -> go.Figure:
    gated = acc.copy()
    gated.loc[gated["p_max"] < threshold, "pred"] = UNCLEAR
    cols = [*REGIMES, UNCLEAR]
    cm = pd.crosstab(gated["true"], gated["pred"]).reindex(index=list(REGIMES), columns=cols, fill_value=0)
    share = cm.div(cm.sum(axis=1), axis=0)
    fig = go.Figure(go.Heatmap(
        z=share.values, x=[REGIME_DISPLAY.get(c, c) for c in cols], y=[REGIME_DISPLAY[r] for r in REGIMES],
        colorscale=[[0, "#191919"], [0.5, "#1b64be"], [1, "#84b9f3"]], zmin=0, zmax=1,
        text=cm.values, texttemplate="%{text}", textfont=dict(color=TEXT),
        hovertemplate="true %{y} → predicted %{x}: %{z:.1%}<extra></extra>",
        colorbar=dict(title="row share", tickformat=".0%")))
    fig.update_xaxes(title="predicted (after gate)")
    fig.update_yaxes(title="true synthetic regime", autorange="reversed")
    return _layout(fig, "Regime confusion matrix — synthetic ground truth, out-of-sample", height=360)


def reliability_figure(acc: pd.DataFrame) -> go.Figure:
    bins = np.linspace(0.25, 1.0, 7)
    acc = acc.assign(bin=pd.cut(acc["p_max"], bins, include_lowest=True))
    g = acc.groupby("bin", observed=True).apply(
        lambda d: pd.Series({"conf": d["p_max"].mean(), "hit": (d["pred"] == d["true"]).mean(), "n": len(d)}),
        include_groups=False).reset_index()
    fig = go.Figure()
    fig.add_scatter(x=[0.25, 1], y=[0.25, 1], mode="lines", name="perfect calibration",
                    line=dict(color=TEXT2, dash="dot", width=1.5))
    fig.add_scatter(x=g["conf"], y=g["hit"], mode="lines+markers", name="model",
                    marker=dict(size=10, color=SERIES["system"], line=dict(color=SURFACE, width=2)),
                    line=dict(color=SERIES["system"], width=2), customdata=g["n"],
                    hovertemplate="mean max-posterior %{x:.2f}<br>hit rate %{y:.2f}<br>n=%{customdata}<extra></extra>")
    fig.update_xaxes(title="max regime posterior (binned)", range=[0.2, 1.02])
    fig.update_yaxes(title="fraction where top state == true regime", range=[0, 1.02])
    return _layout(fig, "Regime-posterior reliability (synthetic only)", height=360)


def playbook_calibration(result) -> pd.DataFrame:
    rows = []
    tr = result.trades
    for r, st in result.stats.items():
        sub = tr[tr["regime"] == r] if len(tr) else tr
        rows.append({"regime": r, "status": st.status, "est_p_win (validation)": st.p,
                     "est_net_EV_R (validation)": st.ev_r, "n_validation": st.n,
                     "realized_win_rate (test)": float((sub["net_pnl"] > 0).mean()) if len(sub) else np.nan,
                     "realized_avg_R (test)": float(sub["R"].mean()) if len(sub) else np.nan,
                     "n_test_trades": int(len(sub))})
    return pd.DataFrame(rows)


def playbook_figure(cal: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    x = [REGIME_DISPLAY[r] for r in cal["regime"]]
    fig.add_bar(x=x, y=cal["est_p_win (validation)"], name="estimated p(win), validation",
                marker=dict(color=SERIES["system"], line=dict(color=SURFACE, width=2)))
    fig.add_bar(x=x, y=cal["realized_win_rate (test)"], name="realized win rate, test",
                marker=dict(color=SERIES["buy_and_hold"], line=dict(color=SURFACE, width=2)))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1], title="win rate")
    return _layout(fig, "Playbook win-rate: estimated vs realized (test trades only)", height=340)
