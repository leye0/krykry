# Market inefficiency research (paper only)

Objective: discover underserved markets with measurable, repeatable edges at CAD 50 total. Low volume does not prove low competition. No real orders, keys, leverage or transfers.

## Universe
| Venue / market | Data | Status |
|---|---|---|
| Kraken spot | AssetPairs filtered CA, Ticker, Depth | implemented; all quoted currencies in discovery, CAD only for depth |
| NDAX CAD | existing public instrument and L2 functions | implemented |
| Coinbase Advanced | public market data; account fee tier varies | next adapter |
| IBKR ForecastEx | API, eligible Canadian clients, initial listing duration at least 30 days | separate longer-horizon research |
| Steam / collectibles | marketplace terms, fees, actual cash withdrawal and sold-item evidence | feasibility only |
| Government surplus auctions | shipping, taxes, resale and realized prices | feasibility only |
| Triangular crypto arbitrage | synchronized depth, exact fees and increments across legs | planned |

Sources (checked 2026-12-04):
- https://lautorite.qc.ca/grand-public/registres/plateformes-de-negociation-de-cryptoactifs
- https://www.kraken.com/ca/pro/fees
- https://support.kraken.com/articles/cross-platform-fee-tier-changes
- https://support.kraken.com/articles/360000920306-api-symbols-and-tickers
- https://apidoc.ndax.io/
- https://ndax.io/fr/support/support/ways-to-trade
- https://help.coinbase.com/en-ca/coinbase/trading-and-funding/advanced-trade/advanced-trade-fees
- https://www.interactivebrokers.com/support/faq/content/trade-event-contracts-360429247

## Scanner
`python -m krykry.market_discovery --capital 50 --limit 25 --output market-discovery.json`

Kraken entry-tier maker/taker 0.40%/0.80%, NDAX 0.20%/0.20%. Conservative generic fees, verify per-market fees before modelling specific incentives. NDAX minimum is the existing estimated CAD 5 floor, not a verified venue rule for every pair. Kraken quote-volume in native units, not comparable across currencies. Catalog matching by normalized base symbol is provisional, not proof of asset/network identity.

Passive spread ceiling assumes both sides fill at current best prices, not a simulation. Crossing uses prefunded inventory, half capital at each venue, quantity rounding, minimum costs and depth, then fees. It excludes rebalancing and transfer costs; results are NOT executable arbitrage guarantees. Snapshots are sequential and flagged if skew >5 seconds. API failures remain explicit. Missing instruments/tickers aren't evidence of zero opportunities.

## Next experiment
Record synchronized trade and L2 streams for candidates, estimate queue ahead, cancellation and actual fill probability, markout after 5/30/60/300 seconds, volatility and inventory risk. Compare BTC/CAD as control. Reject candidates with insufficient sample size, unreliable quotes, excessive costs or adverse selection. Reconstruct maker fills conservatively from subsequent trades; no candle-only fills. Simulate rebalancing and measure out-of-sample P&L, not spread size. Test fee sensitivity, 50 CAD budgets and capacity.

Keep separate from main paper portfolios. No production integration until repeated observations and validation.
