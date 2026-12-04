# Two-year microtrading feature store and combinatorial search

Paper-only CAD 50 independent experiment. Target two years of coverage, explicitly report actual available data per instrument/venue/feed. Start with a pilot, then extend to full period. No orders or authenticated trading.

## Immutable source and causal feature layers (planned)
- Partition by venue, instrument, UTC day/month; source checksum, schema and detector version, actual availability timestamps. Raw trades, L2, liquidation, spot/perp and FX only where genuinely available; maintain a coverage manifest. Missing feeds are not neutral votes.
- Compute signal strengths, directions, event timestamps, validity, age and causal 12-bit long/short/availability masks once. Separate directional adapters from context and execution policies. Carry warmup across partitions, never use future observations.
- Store compact columnar compressed partitions; use uint16 masks, float32 strengths, timestamp integers; keep exact monetary/accounting precision in simulator. Sparse event records plus dense market timeline for execution. Avoid committing bulky historical data to main; benchmark storage and download budget first.
- Precompute executable entry and exit returns for 1s,5s,15s,60s,5m,15m,60m after defined latency, with size-specific fillability, costs, funding and conversion; no double-counting spread already in executable prices. Store gross and costs separately, missing labels as null. Keep ordered path/first barrier hit information for stop/target research; extrema alone cannot determine hit order. Fees on notional. CAD 50 capital separate from position size.
- Chronological train/validation/final holdout, embargo longer than label horizon, no tuning on final holdout; report coverage, time-block uncertainty, multiple testing, survivorship and correlated events.

## Fast search implemented
For each side, horizon, cost/size scenario and partition, accumulate 4096 exact-mask bins in a single streamed pass (counts, valid outcomes, net returns, wins, costs). A superset zeta transform computes all 4096 inclusive subset results in 12*2048 additions per statistic. Mask zero is the unconditional control. No need to scan the event table for each subset. Separate long/short masks, missing outcomes explicitly excluded. An unknown signal cannot count as required true; absence/negative constraints need availability-aware states, not yet implemented. Exact masks and inclusive subsets are different.

4,095 nonempty subsets * 2 sides * 7 horizons * 5 sizes * 4 cost scenarios = 1,146,600 descriptive candidates. The 12! temporal permutations are not the same as simultaneous subsets: use timestamped sequences, prefix pruning and minimum support on training data, and separate temporal search. Weighted voting, K-of-N rules, opposition, and stop/target policies are additional stages, not covered by this transform.

The event study is a screening tool, NOT a portfolio backtest: overlaps, competing assets, available cash, minimum orders, compounding, queue/latency/partial fills and position sizing require sequential replay of shortlisted policies, with realistic exits and risk. Never sum overlapping event returns as realized P&L. No claim of edge from synthetic performance tests.

## Implemented files
- krykry/micro_fast.py: NumPy streaming exact-mask statistics and subset transform
- tests/test_micro_fast.py: all 4096 masks compared to naive independent implementation; missing values, validation
- Next: feature schema and acquisition pilot, then causal detectors and executable label generation. Historical market dataset is not yet populated.
