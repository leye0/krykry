# Candidate oscillation audit

Same 30-day sample; not a fresh holdout. All 40 discovery candidates enter the joint max-statistic. Block permutation is approximate.

## spot — 96 assets

| Period min | Joint p | Daily phase | Phase ex largest day | Largest day energy | Power after BTC removal | Forecast R² |
|---:|---:|---:|---:|---:|---:|---:|
| 25.058 | 1.0000 | 0.369 | 0.421 | 23.4% | 13.7% | -1.8293% |

Candidates passing joint p<=0.05: 0.

| Forecast | R² vs zero | Daily bootstrap interval | Sign accuracy |
|---|---:|---:|---:|
| top3_discovery | -7.8021% | [-8.1848%, -7.2985%] | 50.93% |
| previously_recurrent | -1.8293% | [-2.1177%, -1.5886%] | 51.03% |
| last_return | -74.9460% | [-78.9892%, -68.9460%] | 56.28% |

## futures_um — 92 assets

| Period min | Joint p | Daily phase | Phase ex largest day | Largest day energy | Power after BTC removal | Forecast R² |
|---:|---:|---:|---:|---:|---:|---:|
| 6.362 | 1.0000 | 0.222 | 0.178 | 28.6% | 19.7% | -1.4684% |
| 6.979 | 1.0000 | 0.086 | 0.031 | 21.5% | 0.7% | -1.7280% |
| 4.083 | 0.9995 | 0.335 | 0.320 | 34.0% | 12.2% | -1.7869% |

Candidates passing joint p<=0.05: 0.

| Forecast | R² vs zero | Daily bootstrap interval | Sign accuracy |
|---|---:|---:|---:|
| top3_discovery | -7.3395% | [-7.6622%, -6.9332%] | 50.01% |
| previously_recurrent | -4.5859% | [-4.8432%, -4.3416%] | 50.34% |
| last_return | -92.1066% | [-96.7247%, -87.1740%] | 52.62% |
