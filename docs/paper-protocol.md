# KryKry paper trading — protocol v1

Strictly virtual, public GET only, no API keys, real orders or money. Two independent starting balances CAD 1000. Original research remains unchanged. Reference uses original Binance USDT daily signals (EMA65 asym +5/-2%; liquid severe 3-day shock, 10% sizing, 3-day expiry), intersected with currently online Canadian Kraken CAD spot markets. No leverage or shorts. Reuse frozen candles on initialization, append new closed bars; rolling 400-day warm-up approximates full historical EMA. No new historical source downloads except new/missing symbols. Venue/universe, fees, timing and CAD denomination differ from old backtest.

Snapshot every UTC day ~00:12. Canadian pair catalog country_code=CA, orderbook market sweeps 50 levels, all-or-none, lot precision, order minimum and cash. Fixed conservative 0.8% taker fee each side (published 2026-12-04 Kraken Pro entry tier). Bid-side liquidation marks net of fee; missing marks flagged stale. Observed depth is not guaranteed executable; latency, cancellations, taxes, funding costs and withdrawals not modeled. No fake past fills; no forced trades; late sessions use current prices only. Books stored for filled orders.

Agent: read results-store/paper.json; optionally research current news; decide independently buy/sell/hold with reasons. Only currently allowed Canadian CAD pairs with current signal data, no leverage or negative cash, sell whole positions, buy CAD amount, max 11 positions. Submit a main commit updating paper/agent-request.json:
```json
{"mode":"PAPER_ONLY","day":"YYYY-MM-DD","reason":"Decision and sources if used","orders":[{"symbol":"BTC","side":"buy","cad":100}]}
```
Use orders=[] for hold. Fresh books at execution; one decision per UTC day; errors and actual simulated fills recorded. Reference and agent timing differ, compare cautiously. Public repo contains only virtual balances, no personal financial or account data. Must validate live workflow before reporting fills. Sources: https://www.kraken.com/ca/pro/fees ; https://docs.kraken.com/api-reference/market-data/get-tradable-asset-pairs .
