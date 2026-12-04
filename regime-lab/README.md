# REGIME LAB

> **SIMULATED RESULTS — PAPER TRADING.** Educational quantitative research only. Not investment advice.
> No exchange order endpoints, no wallet signing, no real-money automation, no leverage.

REGIME LAB is a local Python + Streamlit dashboard. It:

1. Validates 15-minute OHLCV data (or generates **clearly labelled synthetic** demo data).
2. Builds causal features and fits a scaler and a 4-state Gaussian HMM on a **training window only**.
3. Names the states (TREND UP / TREND DOWN / CHOP / SQUEEZE) from their empirical properties, and shows the reasoning.
4. Runs a forward filter at every bar, with no future data.
5. Applies a configurable **0.80 posterior gate**. Below it, the asset is UNCLEAR and gets no entry.
6. Estimates each playbook's win-rate and net EV (after fees and slippage) on a separate **validation window**. If there are too few samples, the playbook is marked **UNESTIMATED** and is not traded.
7. Replays the **test window** bar by bar with a $250 virtual account. Limits: 1% max modeled loss per trade, a 3% daily drawdown shutdown, one position at a time, no leverage, and a KILL switch.
8. Logs every regime estimate, skip, entry, exit and cost. You can export everything to CSV.

### Attributed, unverified claim

X user [@SolSt1ne](https://x.com/SolSt1ne/status/2127795168103235831) reported a Claude-based Hyperliquid perp desk that turned $250 into $5,184.37 in 14 hours (148 trades, 101 W / 47 L, 64 skipped). The same post reports $126,341.22 all-time wallet P&L. **This project has not reproduced or verified any of it.** The post mentions 15x leverage, which can liquidate an account quickly.

## Setup

```bash
cd regime-lab
python3 -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -r requirements.txt
python -m pytest -q                                      # run the test suite
streamlit run app.py                                     # open http://localhost:8501
```

To run headless and export CSVs and validation plots (HTML):

```bash
python -m regime_lab.cli --demo --assets 4 --out results          # synthetic demo
python -m regime_lab.cli --csv my_15m_bars.csv --out results      # your own data
```

**CSV format** (long format, one row per bar per symbol, ascending UTC timestamps aligned to 15 minutes):
`timestamp,symbol,open,high,low,close,volume`. Gaps are detected and reported, and they are **never filled**. Features whose window spans a gap become NaN. The filter then only runs its prediction step, and the decision becomes `SKIP_NO_DATA`. To add another authorised source, implement `regime_lab.data.HistoricalDataAdapter`. It must return measured data only.

## How it works

| Stage | Window | What happens |
|---|---|---|
| Fit | train (first 50% of timestamps) | Z-score scaler + Baum-Welch HMM (diagonal Gaussian, 4 states, log-space, k-means++ restarts) |
| Estimate | validation (next 25%) | Each gated signal becomes one hypothetical trade. Records the R-multiple net of fees and slippage, win-rate with a Wilson 95% CI, payoff ratio, and Kelly / half-Kelly (display only) |
| Replay | test (last 25%) | Bar-by-bar paper replay with the Risk Manager. Ranking uses estimated net EV |

**Forward filter** (`regime_lab/hmm.py`): `alpha_t(j) = b_j(o_t) · Σ_i alpha_{t−1}(i)·a_ij`, normalised every step. Log emissions are shifted by their max, so the filter cannot underflow.

**State naming rule:**
- The lowest mean realized volatility → SQUEEZE.
- Of the remaining states, the highest `z(ret_n)+z(ma_dist)` → TREND UP, and the lowest → TREND DOWN.
- The last state → CHOP.

Weak separations raise visible warnings.

**Playbooks.** These are hypotheses, not rules. Entry is at the next bar's open. Stop and target are ATR levels fixed at the signal bar. If a bar touches both, the stop is assumed to fill first.

| Regime | Playbook | Signal | Stop / target / max hold |
|---|---|---|---|
| TREND UP | pullback-long | down bar while above SMA | 1.5 / 3.0 ATR, 24 bars |
| TREND DOWN | rally-fade-short | up bar while below SMA | 1.5 / 3.0 ATR, 24 bars |
| CHOP | range-edge-revert | bottom / top 20% of prior 20-bar range | 1.0 / 1.0 ATR, 12 bars |
| SQUEEZE | range-breakout | close beyond prior 20-bar range | 1.0 / 2.5 ATR, 24 bars |

**Costs:**
- Fee: 4.5 bps per side.
- Slippage: 5 bps per side, plus 50 bps × participation.
- Stop fills pay an extra 10 bps (gap scenario).
- If a bar opens beyond the stop, the position exits at the open, so the loss can exceed 1R.
- An entry is cancelled if the open gaps through a level.

**Sizing.**
- `risk_fraction = min(1%, half_kelly)`. The trade is rejected if half-Kelly ≤ 0.
- `qty = risk_fraction·equity / modeled_loss_per_unit`, capped by no-leverage (`notional ≤ equity`) and liquidity (`≤ 1%` of bar dollar volume).
- With the tutorial's example inputs (p=0.64, b=2.4), Kelly = 0.49 and half-Kelly = 0.245. These are shown for education and are **never** applied.
- The hard limits are constants in `regime_lab/config.py`. `RiskManager` re-clamps every configured value to them.

## Verification log

Run in this repository's cloud container on 2026-12-04 (Python 3.13, numpy 2.5.3, pandas 3.0.5, streamlit 1.68, plotly 7.2):

- `python -m pytest -q` → **37 passed**. The suite covers:
  - posterior normalisation;
  - the forward filter against **brute-force enumeration** of all state paths;
  - the single-step formula;
  - underflow;
  - missing observations;
  - data validation (missing columns, unsorted, duplicate, misaligned, inconsistent OHLC);
  - gap detection without filling;
  - causal features;
  - a train-only scaler;
  - the threshold veto, including an impossible threshold → zero trades;
  - **end-to-end time leakage**: corrupting data after a cutoff leaves every earlier decision identical;
  - hand-computed cost deductions;
  - stop-before-target;
  - gap losses above 1R;
  - Kelly arithmetic;
  - hard-limit clamping;
  - the daily drawdown shutdown and next-day reset;
  - the KILL switch;
  - one concurrent position;
  - UNESTIMATED → no trades;
  - the accounting identity (final equity = start + Σ net P&L);
  - the controlled up → range → down sequence.
- **Controlled sequence (STEP 8), recorded failure.** On 4 fixed seeds, the share of bars whose top state matched the intended regime was:
  - TREND UP: 0.66–0.87
  - CHOP: 0.74–0.90
  - TREND DOWN: **0.44**–0.79

  Downtrends are often confused with CHOP. On seed 3, TREND DOWN did not even win the plurality. The test asserts the 4-seed mean > 0.55 and every seed > chance (0.25).
- **Synthetic demo, 4 assets × 3000 bars, seed 42** (UI default), test window:

  | Strategy | Net return | Max drawdown |
  |---|---|---|
  | System | **−6.7%** (34 trades, 32% win) | −9.2% |
  | No-gate variant | −6.1% | −10.9% |
  | Random entries, same risk | −5.4% | — |
  | Buy & hold | +30.7% | −3.6% |

- **CLI demo, 4 assets × 4000 bars, seed 42:**

  | Strategy | Net return |
  |---|---|
  | System | +0.6% (74 trades) |
  | No-gate | **+8.8%** |
  | Buy & hold | −11.5% |
  | Random | −14.5% |

  The gate did not help in either run. The CHOP and SQUEEZE playbooks estimated negative EV and were skipped.
- **Streamlit UI** was launched headless and driven with Playwright:
  - the dashboard, threshold line, UNCLEAR panel, ranked table, equity chart, decision trace and Validation tab all rendered with no exceptions;
  - pressing **KILL** froze equity at $250.00 with entries halted.
- **Not verified:** behaviour on real market data (none was used), and hmmlearn cross-checks (not installed; not needed).

See [LIMITATIONS.md](LIMITATIONS.md) for limitations. Review all AI-generated code before any real-world use.
