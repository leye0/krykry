# Collective market precursor experiment

Retrospective targets; same month as earlier work. Zero delay next-open is optimistic. One-minute additional delay is the primary execution stress. Costs are hypothetical round-trip bps, not actual venue quotes.

| Market / target | Model | Delay / hold min | Incremental R² | Trades | Gross bps/trade | Net at 10 bps | Positive days at 10 bps |
|---|---|---:|---:|---:|---:|---:|---:|
| spot/NEOUSDT | btc_baseline | 0/1 | 0.000% | 712 | 2.160 | -7.840 | 0/15 |
| spot/NEOUSDT | combined | 0/1 | 0.685% | 371 | 2.129 | -7.871 | 1/15 |
| spot/NEOUSDT | btc_baseline | 1/1 | 0.000% | 482 | 0.444 | -9.556 | 0/15 |
| spot/NEOUSDT | combined | 1/1 | -0.154% | 341 | -1.830 | -11.830 | 0/15 |
| spot/LDOUSDT | btc_baseline | 0/1 | 0.000% | 608 | -1.645 | -11.645 | 0/15 |
| spot/LDOUSDT | combined | 0/1 | -0.641% | 599 | 0.100 | -9.900 | 0/15 |
| spot/LDOUSDT | btc_baseline | 1/1 | 0.000% | 680 | 0.330 | -9.670 | 0/15 |
| spot/LDOUSDT | combined | 1/1 | -0.244% | 454 | -0.336 | -10.336 | 0/15 |
| spot/OPUSDT | btc_baseline | 0/1 | 0.000% | 308 | 0.997 | -9.003 | 1/15 |
| spot/OPUSDT | combined | 0/1 | 0.100% | 551 | -0.306 | -10.306 | 0/15 |
| spot/OPUSDT | btc_baseline | 1/1 | 0.000% | 598 | 1.207 | -8.793 | 0/15 |
| spot/OPUSDT | combined | 1/1 | -0.014% | 473 | 0.672 | -9.328 | 1/15 |
| spot/WIFUSDT | btc_baseline | 0/1 | 0.000% | 557 | -0.092 | -10.092 | 0/15 |
| spot/WIFUSDT | combined | 0/1 | -0.421% | 636 | 0.094 | -9.906 | 0/15 |
| spot/WIFUSDT | btc_baseline | 1/1 | 0.000% | 452 | -0.097 | -10.097 | 0/15 |
| spot/WIFUSDT | combined | 1/1 | -0.383% | 446 | -0.183 | -10.183 | 0/15 |
| futures_um/BANDUSDT | btc_baseline | 0/1 | 0.000% | 1515 | 0.202 | -9.798 | 0/15 |
| futures_um/BANDUSDT | combined | 0/1 | -0.052% | 863 | 0.594 | -9.406 | 0/15 |
| futures_um/BANDUSDT | btc_baseline | 1/1 | 0.000% | 1414 | 0.418 | -9.582 | 0/15 |
| futures_um/BANDUSDT | combined | 1/1 | -0.085% | 1259 | 0.443 | -9.557 | 0/15 |
| futures_um/SUSHIUSDT | btc_baseline | 0/1 | 0.000% | 1391 | -0.264 | -10.264 | 0/15 |
| futures_um/SUSHIUSDT | combined | 0/1 | 0.429% | 1366 | 0.965 | -9.035 | 0/15 |
| futures_um/SUSHIUSDT | btc_baseline | 1/1 | 0.000% | 1350 | 0.080 | -9.920 | 0/15 |
| futures_um/SUSHIUSDT | combined | 1/1 | -0.204% | 931 | -1.220 | -11.220 | 0/15 |
| futures_um/NEOUSDT | btc_baseline | 0/1 | 0.000% | 1120 | -0.769 | -10.769 | 0/15 |
| futures_um/NEOUSDT | combined | 0/1 | -0.592% | 1023 | 0.359 | -9.641 | 0/15 |
| futures_um/NEOUSDT | btc_baseline | 1/1 | 0.000% | 1275 | -0.319 | -10.319 | 0/15 |
| futures_um/NEOUSDT | combined | 1/1 | -0.294% | 1092 | -0.932 | -10.932 | 0/15 |
| futures_um/ROSEUSDT | btc_baseline | 0/1 | 0.000% | 790 | 0.117 | -9.883 | 0/15 |
| futures_um/ROSEUSDT | combined | 0/1 | -1.116% | 864 | 0.249 | -9.751 | 0/15 |
| futures_um/ROSEUSDT | btc_baseline | 1/1 | 0.000% | 1196 | 0.130 | -9.870 | 0/15 |
| futures_um/ROSEUSDT | combined | 1/1 | -0.121% | 941 | 0.217 | -9.783 | 0/15 |

## Selected index constituents and liquidity diagnostics

| Target | Leaders (first 10 days) | Median quote volume/min | Zero returns (holdout) | Zero volume (holdout) |
|---|---|---:|---:|---:|
| spot/NEOUSDT | SUIUSDT, APTUSDT, DOGEUSDT, ENAUSDT, FILUSDT, LINKUSDT, WLDUSDT, NEARUSDT | 0 | 66.11% | 57.01% |
| spot/LDOUSDT | SUIUSDT, NEARUSDT, APTUSDT, DOGEUSDT, STRKUSDT, AAVEUSDT, UNIUSDT, ENAUSDT | 256 | 29.04% | 16.21% |
| spot/OPUSDT | SUIUSDT, APTUSDT, WLDUSDT, NEARUSDT, ENAUSDT, DOGEUSDT, TIAUSDT, FILUSDT | 437 | 51.75% | 14.38% |
| spot/WIFUSDT | SUIUSDT, DOGEUSDT, APTUSDT, NEARUSDT, ENAUSDT, SOLUSDT, WLDUSDT, STRKUSDT | 256 | 35.44% | 9.89% |
| futures_um/BANDUSDT | AXSUSDT, SUIUSDT, MANAUSDT, APTUSDT, OPUSDT, TAOUSDT, SEIUSDT, FILUSDT | 234 | 33.19% | 5.75% |
| futures_um/SUSHIUSDT | APTUSDT, SUIUSDT, AXSUSDT, ENAUSDT, OPUSDT, TAOUSDT, ONDOUSDT, FILUSDT | 678 | 30.45% | 1.74% |
| futures_um/NEOUSDT | SUIUSDT, APTUSDT, ENAUSDT, OPUSDT, TAOUSDT, AXSUSDT, SEIUSDT, FILUSDT | 719 | 32.25% | 2.68% |
| futures_um/ROSEUSDT | SUIUSDT, ENAUSDT, APTUSDT, OPUSDT, TAOUSDT, ONDOUSDT, AXSUSDT, NEARUSDT | 528 | 12.60% | 1.30% |