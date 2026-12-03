# Research reset — evidence and hypotheses (2026-12-03)

Status: literature/community triage, not replication. Published summaries and accessible pages were inspected; some full texts were inaccessible. No returns asserted as independently verified. All existing 2023–2026 data are retrospective development data. Keep a prospective protocol separate. No new brute force, no provider downloads in this change.

## Academic evidence

| ID | Source | Mechanism / reported finding | Reproduction requirements |
| --- | --- | --- | --- |
| A01 | Liu, Tsyvinski, Wu (2022), [Common Risk Factors](https://doi.org/10.1111/jofi.13119) | Market, size, momentum | Point-in-time market cap, delisting-adjusted returns, weekly sorts; market cap not interchangeable with volume. |
| A02 | Zaremba et al. (2021), [Up or down?](https://doi.org/10.1016/j.irfa.2021.101908) | Daily reversal in illiquid coins; momentum in largest/liquid coins | Prior daily return, prior liquidity, separate groups; long legs vs matched group and cash. |
| A03 | Guo et al. (2024), [Cross-cryptocurrency return predictability](https://www.sciencedirect.com/science/article/pii/S0165188924000551) | Cross-asset lagged information; adaptive LASSO/PCA; minute-level long-short | Synchronized minute returns, exact timestamps, feasible spreads, long-short distinct from spot. |
| A04 | Jia et al. (2024), [A seesaw effect](https://doi.org/10.1016/j.jempfin.2023.101428) | Negative intraday lead-lag | Minute returns, separate directional effects, sparse rolling regression, compare A03. |
| A05 | Cakici et al. (2024), [Machine learning and the cross-section](https://doi.org/10.1016/j.irfa.2024.103244) | 40-characteristic ML study; limited benefit of complexity | Extract definitions and original protocol first; compare simple linear and nonlinear models. |
| A06 | Mercik et al. (2025), [Cross-sectional interactions](https://doi.org/10.1016/j.irfa.2024.103809) | Double sorts across 40 characteristics; long-short gains reported | Prespecified interactions; liquidity, costs, multiple comparisons. |
| A07 | Fieberg et al. (2024), [Economic constraints](https://doi.org/10.1016/j.irfa.2024.103218) | Long legs, trading costs, small coins, recent-period performance | Mandatory tradeability checks for all strategies. |
| A08 | [Survivorship and delisting bias](https://ssrn.com/abstract=4287573) | Working paper: momentum and beta may disappear after delisting adjustment | Build event ledger with effective and announcement dates; distinguish absence from terminal loss. |
| A09 | [Crypto Carry](https://www.bis.org/publications/working-paper-1087-crypto-carry) | Futures basis and crash risk | Funding/basis timestamps, margin, funding payments, collateral and venue risks. |
| A10 | [Cross-listings of blockchain-based tokens](https://doi.org/10.1007/s10203-021-00323-0) | Positive abnormal event returns, exchange heterogeneity | Announcement timestamp, prior listing venues, event-time returns after executable entry. |
| A11 | Silantyev (2019), [Order flow analysis](https://doi.org/10.1007/s42521-019-00007-w) | Trade flow explains contemporaneous price movement | Lagged trade flow, not contemporaneous regression mistaken for prediction. |
| A12 | Mercik et al. (2026), [Crypto Factor Zoo (.zip)](https://doi.org/10.1016/j.irfa.2026.105137) | Compress factor zoo | [Published anomaly portfolio returns, CC0](https://doi.org/10.18150/IIVQQE), benchmark before replicating. Dataset access not yet verified. |
| A13 | Wang/Pang (Oct 2026), [Predictability on the Move](https://ssrn.com/abstract=7556359) | Preprint: data snooping-adjusted tests do not establish positive expected performance for candidates at baseline | Treat as falsification protocol, not final consensus. |
| A14 | Wang/Pang (Oct 2026), [CTREND revisited](https://ssrn.com/abstract=7669458) | Preprint: timing and accounting problems and later net reversal | Compare [original CTREND](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/trend-factor-for-the-cross-section-of-cryptocurrency-returns/4C1509ACBA33D5DCAF0AC24379148178); inspect implementation and sample drift. |
| A15 | [Risks and Returns of Cryptocurrency](https://academic.oup.com/rfs/article-abstract/34/6/2689/5912024) | Time-series momentum and investor attention | Historical timestamped attention proxies, not generic news sentiment. |
| A16 | [Agentic AI Nowcasting](https://ssrn.com/abstract=7231679) | 2026 preprint: prospective web-enabled scores and short-horizon rank predictability | Only prospective frozen prompts/data, no retrospective LLM memory. |

## Community evidence (self-reported, not verified profits)

- C01 [Dual Signal Trend Sentinel](https://www.reddit.com/r/algotrading/comments/1qgcq2h/): claims 65.92% CAGR on BTC daily from May 2014 to Jan 2026, 53 trades, 65-day EMA/deviation hysteresis, protected code; exact thresholds unavailable. One trade reportedly contributes 28% of cumulative returns. Test a clearly labeled approximation, not an exact replication.
- C02 [400k strategies](https://www.reddit.com/r/Daytrading/comments/1xx3xkr/): directional tests and evolutionary search failed per author; volatility magnitude predictable, liquidity provision more promising. No independently verified returns.
- C03 [748 strategy graveyard](https://www.reddit.com/r/algotradingcrypto/comments/1xmtp8s/) / [code](https://github.com/CacheCarti/Crypto-Strategies): 416 prior strategies all failed stricter rerun; one survived lenient test; 332 additional failures released, 52 private candidates not proven. Useful negative-control corpus, not deployable library.
- C04 [Volume/OI/funding](https://www.reddit.com/r/algotradingcrypto/comments/1xhg9v3/): author reports predicting magnitude more than sign. Time-of-candle normalization, test on future dates not merely other correlated coins.
- C05 [Order book imbalance bot](https://www.reddit.com/r/algotrading/comments/1pgsphr/): limit orders and OFI regime; question/hypothesis, not proof. Queue position and adverse selection matter.
- C06 [Listing announcements](https://www.reddit.com/r/CryptoCurrency/comments/1irj4yy/): buy on already-listed venue after public Binance announcement; [earlier execution experiment](https://www.reddit.com/r/CryptoCurrency/comments/pf5008/) reports missed listing price even with subsecond execution. A10 is independent academic context, not validation of the bot.
- C07 [Funding carry measurement](https://www.reddit.com/r/CryptoMarkets/comments/1ve6jqg/): author reports zero of 435 one-day carry opportunities above 6% APR paid roundtrip costs in a 19-day sample. Short horizon and unverified; useful adversarial test.
- C08 [Systematic research](https://github.com/EstebanSP23/crypto_systematic_research), [funding carry notebooks](https://github.com/zwmjj/funding-rate-arb), [postmortem](https://github.com/francisx1999/crypto-trading-bot-postmortem): inspect code before any adoption; no returns verified.

## Prioritized test registry

1. R01: daily reversal vs momentum by lagged liquidity (A02, A08), quintile future return spreads, long-only legs, BTC and equal-weight eligible controls. Existing daily prices/volume; not exact original replication until methods verified. Separate market direction from relative rank.
2. R02: BTC and high-liquidity trend hysteresis (C01, A15), a fixed small grid predeclared, compare to buy-and-hold and moving average. Thresholds unknown; approximation. Report 2025 and 2026 separately and leave new observations untouched.
3. R03: cross-asset daily residual lead-lag as pilot (A03/A04); minute replication requires new historical data. Predict residual relative to market, then separate allocation gate. No inference about minute effects from daily failure.
4. R04: predict magnitude and downside risk instead of sign (C04, A08/A09). Existing daily features first; absolute returns and downside labels, calibration and baselines. A correct volatility forecast is not itself profitable.
5. R05: factor zoo benchmark (A12): retrieve dataset once, verify metadata, reproduce overlapping definitions, compare gross/net and historical periods; get point-in-time market cap only if needed.
6. R06: dated exchange events (A10/C06): use frozen news archive for coverage check; official dated listing/delisting ledger and other venue prices if missing. Event studies before strategy; account for actual execution and delays.
7. R07: futures basis/funding signal and separate carry book (A09/C07), only after synchronized spot/perp data and a proper margin/funding execution engine; no assumed risk-free return.
8. R08: order flow / market making (A11/C05/C02): separate microstructure experiment; trade data, quotes, fill/queue realism. Do not infer executable alpha from same-time correlation.
9. R09: prospective attention/LLM (A15/A16), archive predictions and timestamps before observing labels, compare baseline.
10. R10: replication and falsification suite (A07/A08/A13/A14): missing quote sensitivity, delisting proceeds where known, turnover/capacity, all trials logged, block bootstrap and multiple testing, independent future observation.

Acceptance: publish negative results; no retrospective winner promotion. A signal must show directionally consistent gross association, then net economic value vs feasible same-risk controls, then prospective evidence. Use same archived data, fetch new data only when needed for an explicitly identified hypothesis and cache once. No automatic real trading.
