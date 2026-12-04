### Limitations — read before trusting any number

- **Simulated only.** Every result is a replay on historical or synthetic bars with modeled costs. No order was ever sent anywhere. A replay is not live trading.
- **Regime labels are modeling choices.** The four states are fitted clusters named by a documented rule (lowest volatility → SQUEEZE; highest/lowest trend score → TREND UP/DOWN; the rest → CHOP). On synthetic data the model recovers controlled downtrends only 44–79 % of the time depending on seed; on real markets there is no ground truth at all.
- **The 0.80 gate is not a win probability.** It is the HMM's posterior confidence in its own classification. The reliability plot (synthetic data) shows it is not perfectly calibrated even when the data-generating process truly has four regimes.
- **Playbooks are untested hypotheses.** Win-rate and EV estimates come from a single validation window, overlap heavily (one sample per signal bar), and carry wide confidence intervals. In the shipped demo some playbooks are negative-EV and are skipped; in some seeds the system loses money, and in some seeds the ungated variant beats the gated one.
- **Costs are approximations.** Fixed bps fees/slippage plus a linear impact term and an extra stop-gap penalty. Real fills, funding rates, outages, partial fills and liquidations are not modeled. Gaps can make realized loss exceed the modeled 1 %.
- **Daily drawdown is checked at bar close**, so a single bar can overshoot 3 % before the shutdown flattens.
- **Within-bar ordering is unknown;** when a bar touches both stop and target, the stop is assumed first.
- **HMM fit is per asset, Gaussian, diagonal covariance,** a few random restarts, with no model selection over the number of states. Parameters are frozen after the training window (no re-fitting), so regime drift is not handled.
- **Kelly numbers are educational.** They assume i.i.d. binary outcomes with known p and b; estimation error alone can make full Kelly ruinous. They are displayed, never used directly.
- **Short positions** are modeled as unlevered paper shorts without borrow or funding costs.
- **No real-money path exists in this code base** — and adding one would require independent review, regulatory consideration and far more out-of-sample evidence than this tool produces.
