# Microtrading laboratory (paper only)

Independent from the EMA65 daily experiment. Initial simulated capital CAD 50 per policy; no authenticated trading, orders or real funds. Directional candidates on 1s, 5s, 15s, 60s, 5m, 15m, 60m horizons. Test long and short separately; spot cannot short. Historical execution proxies must not be represented as observed fills.

## Signal registry (hypotheses, not implemented signals)
| ID | Hypothesis | Family |
|---|---|---|
| M01 | cross-venue lead/lag | propagation |
| M02 | cross-asset lead/lag | propagation |
| M03 | order-book imbalance | microstructure |
| M04 | rebound after forced liquidation | shock |
| M05 | selective passive market making | microstructure |
| M06 | time-of-day / bar boundary effect | context |
| M07 | spot/perpetual dislocation | propagation |
| M08 | exhaustion of aggressive flow | shock |
| M09 | breakout after volatility compression | regime |
| M10 | conditional VWAP reversion | regime |
| M11 | residual reversion vs correlated basket | propagation |
| M12 | micro-regime transition | regime |

These are families, not automatically twelve directional votes. M05 is primarily an execution policy and M06/M12 can be contextual filters. Keep unavailable distinct from neutral. Only create a directional adapter when there is a prespecified, falsifiable direction. All 12 concordant is an exploratory extreme case, not an assumption that it occurs. Record conflicting votes, coverage, and number of independent families.

## Experiments
- Individual signal baselines; same candidate timestamps and comparable execution models.
- Same-direction quorum 1 through 12, both exact counts and >= thresholds; ties abstain. Report counts, net expectancy, win rate, exposure and drawdown, turnover. Zero occurrences is a valid result.
- Exact supporting masks (4096 possibilities for one direction), then subset intersections and walk-forward selection of weights. Full signed states have 3^12 possibilities, before missingness; do not confuse these with 4096 masks.
- Compare equally weighted, family-balanced and historically weighted rules. Do not reward redundant signals from one event. Learn weights only on chronological training data.
- Quorum may affect eligibility, position size (separate paper experiment), or execution aggressiveness; cap by available balance and venue minimum. Compare fixed sizes before sizing optimization; never multiply size just because signals agree.
- Separate event-study outcomes from portfolio simulation: overlapping forward labels are not independent trades. Use non-overlapping/embargoed splits, chronological out-of-sample, regime/time-block uncertainty and multiple-comparison adjustment. Compare matched random/control entries and shuffled signals with time dependence preserved. Lock final test before tuning.
- Execution: executable bid/ask after latency, commissions, slippage, funding when applicable, queue position/partial fills for makers. Missing depth or funding is not zero. Stress latency and fees. Starting CAD 50, no leverage in baseline. No actual orders.
- Data milestone: public Binance spot 1s and trades for BTC/ETH/SOL plus altcoins; verify coverage and time alignment. Hyperliquid trades/L2 needed for actual venue and maker simulations. Missing feeds disable affected votes; don't infer L2 or forced liquidations from candles.
- Report support distribution (0–12), gross and net forward returns, counts per mask and day, and whether incremental signals improve outcomes out of sample. Only then run independent CAD 50 paper portfolios.

Initial code: `krykry/micro_consensus.py` implements descriptive directional event-study counts from supplied, precomputed causal votes and executable net forward labels. It is not a trading engine or proof of profitability. No market data downloaded in this commit.
