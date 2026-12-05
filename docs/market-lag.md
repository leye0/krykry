# Lead/lag pilot

Hypothesis: a price innovation on one venue predicts subsequent repricing on another, with enough residual return after spread, commissions, latency and depth. Not established by the first discovery scan.

Run: python -m krykry.market_lag --symbol BTC --seconds 300 --interval 5
Replay: python -m krykry.market_lag --replay --raw lag-samples.jsonl --interval 5

Pairs: BTC, XRP, SOL, PEPE (CAD on NDAX and Kraken; BTC control). No Binance yet: same quote currency avoids USD/CAD or USDT/CAD confounds. Verify asset identity before further expansion. Public REST only, one request per venue per 5 seconds per job; respect rate limits and reject delayed/skewed samples. Raw depth and request start/end retained. These are observation timestamps, not exchange event timestamps.

Predeclared pilot: 5s grid, leader moves up by at least 10/25/50 bps and follower moves at least that much less, long-only at next grid sample, hold 5/10/15/30/60s after entry. Use depth, increments, minimum orders, existing venue fees plus 5 bps per side. Max CAD 50, no leverage or overlapping positions. Split each series 60/40, choose threshold/horizon on first segment only (at least 5 completed trades), then evaluate untouched second segment. Report both directions and correlations at lags 0/1/2/3/6/12; missing observations aren't forward filled. Missing exit waits for next executable sample; unresolved positions invalidate candidate. Small pilot cannot establish statistical significance; even positive pilot requires longer independent sessions, controls, multiple-testing correction, websocket exchange timestamps and execution modelling.

Artifacts contain raw snapshots and complete report. No real orders and no changes to existing portfolios.

References: https://apidoc.ndax.io/ ; https://support.kraken.com/articles/206548367-what-are-the-api-rate-limits-
