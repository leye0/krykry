# 30-day acquisition phase (2026-11-04 to 2026-12-03 UTC inclusive)

Supersedes the two-year initial acquisition target in micro-feature-store.md; architecture remains. Paper-only CAD 50. 1m primary grid, 5m/15m/1h derived causally. Fixed 100 candidate bases (not point-in-time ranking, no claim of survivorship-free selection); actual spot/perp coverage reported separately. Binance USD-M and spot archives are research feeds, not an assertion of execution access or eligibility. No paid downloads.

Sources:
- https://data.binance.vision/ and https://github.com/binance/binance-public-data : OHLCV, aggressive taker volume, trade counts, spot 1m/1s and USD-M 1m. Monthly first, daily fallback for missing minutes; SHA256 sidecars checked. Spot microsecond and futures millisecond timestamps normalized. Missing rows remain NaN.
- https://hyperliquid.gitbook.io/hyperliquid-docs/historical-data : S3 L2 requester pays; no purchase authorized.
- https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint : candleSnapshot limited recent history; not a guaranteed 30-day minute source. Funding endpoint separate.
- https://docs.tardis.dev/downloadable-csv-files : free first day of month for supported datasets; potential L2/quotes/liquidation calibration on Dec 1 only. Not a complete 30-day feed.
- Binance mark/index/funding and metrics archives are follow-up investigations; availability unverified for our panel.

Signal mapping: M02/06/08/09/10/11/12 can start from OHLCV+taker flow (M08 is flow proxy, not book pressure); M07 spot/perp traded-price difference on Binance, not same as mark basis; M01 needs aligned independent venue prices, M03 needs book, M04 actual liquidation feed, M05 queue/execution data. Do not fabricate missing signals. M05 is a policy, not automatically a direction. Full 12-mask search requires those feeds and adapters.

Run workflow on research/microtrading only; artifact retention 7 days, not permanent storage. Download size, coverage and exact pair count measured by manifest; no claim of actual successful downloads before inspecting it. No large data on main. Run-local dense arrays compressed per symbol, timestamp axis implicit; no forward filling. Persist data later via separate storage decision. Dates fixed, no automatic daily job yet.
