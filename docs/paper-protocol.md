# KryKry paper trading — protocol v2 — NDAX CAD

Strictly virtual, public GET only, no API keys, real orders or money. Two independent starting balances CAD 1000. Original research remains unchanged. Reference uses original Binance USDT daily signals (EMA65 asym +5/-2%; liquid severe 3-day shock, 10% sizing, 3-day expiry), intersected with currently online NDAX CAD spot markets. No leverage or shorts. Reuse frozen candles on initialization, append new closed bars; rolling 400-day warm-up approximates full historical EMA. No new historical source downloads except new/missing symbols. Venue/universe, fees, timing and CAD denomination differ from old backtest.

Snapshot every UTC day ~00:12. NDAX public GetInstruments catalog, orderbook market sweeps 50 levels, all-or-none, exact quantity increment, catalog minima when supplied, conservative assumed CAD 5 minimum (actual asset-specific minimum may differ) and cash. Flat 0.2% per side per NDAX published fee schedule. Bid-side liquidation marks net of fee; missing marks flagged stale. Observed depth is not guaranteed executable; latency, cancellations, taxes, funding costs and withdrawals not modeled. No fake past fills; no forced trades; late sessions use current prices only. Books stored for filled orders.

Agent: read results-store/paper.json; optionally research current news; decide independently buy/sell/hold with reasons. Only currently allowed Canadian CAD pairs with current signal data, no leverage or negative cash, sell whole positions, buy CAD amount, max 11 positions. Submit a main commit updating paper/agent-request.json:
```json
{"mode":"PAPER_ONLY","day":"YYYY-MM-DD","reason":"Decision and sources if used","orders":[{"symbol":"BTC","side":"buy","cad":100}]}
```
Use orders=[] for hold. Fresh books at execution; one decision per UTC day; errors and actual simulated fills recorded. Reference and agent timing differ, compare cautiously. Public repo contains only virtual balances, no personal financial or account data. Must validate live workflow before reporting fills. Sources: https://ndax.io/en/fees ; https://apidoc.ndax.io/ ; https://ndax.io/fr/support/trading_and_investing/minimum-trade-sizes-for-crypto-assets .


Migration: archive the exact prior Kraken state inside previous_venues only when both balances remain exactly 1000 CAD with no trades, fees or positions; otherwise fail closed. Start a new NDAX epoch, preserve candle cache, do not move or liquidate any asset. Every snapshot checks a nonpersisted 100 CAD BTC buy/sell probe using one observed book; this is a diagnostic only, not an actual market round trip or a portfolio trade. All books and trades identify venue. Agent and reference remain virtual. Kraken USD comparison remains research only.
