# Cross-asset lead/lag atlas

Apparent delays below one minute are spectral estimates only. Joint day sign-flip p-values rely on approximate day independence and symmetry. Links selected on first half; same historical month as previous research.

## spot_raw — 96 assets
Rank stability (Spearman): 0.875. Eligible: 68.

| Leader | Discovery lead s | Holdout lead s | Holdout rank |
|---|---:|---:|---:|
| ETHUSDT | 7.38 | 5.04 | 14 |
| DOGEUSDT | 6.29 | 7.26 | 3 |
| STRKUSDT | 5.83 | 11.88 | 1 |
| AAVEUSDT | 5.77 | 5.36 | 11 |
| LINKUSDT | 5.68 | 5.36 | 12 |
| INJUSDT | 5.39 | 5.37 | 10 |
| ZECUSDT | 5.27 | 6.36 | 6 |
| NEARUSDT | 5.23 | 8.20 | 2 |
| XRPUSDT | 5.15 | 4.36 | 19 |
| UNIUSDT | 5.07 | 5.86 | 8 |

| Leader → follower | Discovery asym | Holdout asym | Joint p | Incremental forecast R² | Positive days |
|---|---:|---:|---:|---:|---:|
| SUIUSDT → NEOUSDT | 0.2300 | 0.2206 | 0.0000 | 2.9345% | 15/15 |
| LINKUSDT → NEOUSDT | 0.2257 | 0.2124 | 0.0000 | 2.6234% | 13/15 |
| ONDOUSDT → NEOUSDT | 0.2195 | 0.2020 | 0.0000 | 2.4784% | 14/15 |
| DOGEUSDT → NEOUSDT | 0.2172 | 0.2140 | 0.0000 | 3.0171% | 14/15 |
| FILUSDT → NEOUSDT | 0.2123 | 0.2007 | 0.0000 | 1.9003% | 12/15 |
| APTUSDT → NEOUSDT | 0.2106 | 0.1868 | 0.0000 | 2.4485% | 13/15 |
| SOLUSDT → NEOUSDT | 0.2106 | 0.2013 | 0.0000 | 2.0490% | 13/15 |
| TAOUSDT → NEOUSDT | 0.2097 | 0.1996 | 0.0000 | 1.9715% | 15/15 |
| HBARUSDT → NEOUSDT | 0.2090 | 0.1923 | 0.0000 | 2.2933% | 13/15 |
| LTCUSDT → NEOUSDT | 0.2080 | 0.2037 | 0.0000 | 2.0383% | 12/15 |

## spot_ex_btc — 95 assets
Rank stability (Spearman): 0.248. Eligible: 17.

| Leader | Discovery lead s | Holdout lead s | Holdout rank |
|---|---:|---:|---:|
| TAOUSDT | 3.56 | 1.03 | 5 |
| WLDUSDT | 3.07 | 1.26 | 2 |
| DOGEUSDT | 2.71 | -1.06 | 14 |
| LTCUSDT | 2.37 | -3.00 | 17 |
| NEARUSDT | 2.20 | 0.70 | 7 |
| ONDOUSDT | 1.60 | 0.26 | 9 |
| HBARUSDT | 0.94 | 2.78 | 1 |
| LINKUSDT | 0.72 | 1.07 | 4 |
| FILUSDT | 0.54 | 0.26 | 10 |
| SUIUSDT | 0.17 | 0.04 | 11 |

| Leader → follower | Discovery asym | Holdout asym | Joint p | Incremental forecast R² | Positive days |
|---|---:|---:|---:|---:|---:|
| SUIUSDT → LDOUSDT | 0.0922 | 0.0379 | 0.0815 | 2.0679% | 13/15 |
| SUIUSDT → OPUSDT | 0.0905 | 0.0468 | 0.0029 | 1.5916% | 13/15 |
| SUIUSDT → WIFUSDT | 0.0796 | 0.0348 | 0.1412 | 0.8599% | 10/15 |
| ONDOUSDT → WIFUSDT | 0.0765 | 0.0298 | 0.1001 | 0.6686% | 10/15 |
| ONDOUSDT → LDOUSDT | 0.0757 | 0.0342 | 0.0486 | 1.7913% | 13/15 |
| LTCUSDT → LDOUSDT | 0.0707 | 0.0360 | 0.1036 | 1.4302% | 14/15 |
| WLDUSDT → WIFUSDT | 0.0677 | 0.0402 | 0.0274 | 1.0579% | 11/15 |
| APTUSDT → LDOUSDT | 0.0657 | 0.0220 | 0.3330 | 1.9230% | 14/15 |
| SUIUSDT → SEIUSDT | 0.0654 | -0.0079 | 0.9992 | -1.4420% | 9/15 |
| APTUSDT → WIFUSDT | 0.0632 | 0.0161 | 0.6065 | 0.6564% | 9/15 |

## futures_um_raw — 92 assets
Rank stability (Spearman): 0.522. Eligible: 88.

| Leader | Discovery lead s | Holdout lead s | Holdout rank |
|---|---:|---:|---:|
| ETHUSDT | 4.21 | 0.32 | 42 |
| INJUSDT | 3.38 | 2.51 | 9 |
| STRKUSDT | 3.31 | 8.81 | 2 |
| ZECUSDT | 3.16 | 3.01 | 7 |
| VETUSDT | 2.69 | -1.02 | 65 |
| XLMUSDT | 2.68 | -0.06 | 48 |
| AAVEUSDT | 2.66 | 1.84 | 13 |
| ATOMUSDT | 2.57 | 1.62 | 16 |
| ICPUSDT | 2.45 | 1.34 | 18 |
| GALAUSDT | 2.42 | -0.21 | 50 |

| Leader → follower | Discovery asym | Holdout asym | Joint p | Incremental forecast R² | Positive days |
|---|---:|---:|---:|---:|---:|
| ENAUSDT → BANDUSDT | 0.1137 | 0.0956 | 0.0008 | 1.3118% | 11/15 |
| WLDUSDT → BANDUSDT | 0.1132 | 0.1141 | 0.0003 | 1.6507% | 14/15 |
| NEARUSDT → BANDUSDT | 0.1097 | 0.1023 | 0.0008 | 0.8395% | 13/15 |
| TAOUSDT → BANDUSDT | 0.1094 | 0.1056 | 0.0006 | 1.4288% | 12/15 |
| FILUSDT → BANDUSDT | 0.1089 | 0.1001 | 0.0009 | 1.4729% | 12/15 |
| AAVEUSDT → BANDUSDT | 0.1083 | 0.1064 | 0.0004 | 1.2445% | 13/15 |
| INJUSDT → BANDUSDT | 0.1079 | 0.1038 | 0.0004 | 0.9719% | 13/15 |
| TIAUSDT → BANDUSDT | 0.1070 | 0.1020 | 0.0004 | 1.3042% | 13/15 |
| UNIUSDT → BANDUSDT | 0.1061 | 0.1018 | 0.0007 | 1.1729% | 13/15 |
| XRPUSDT → BANDUSDT | 0.1054 | 0.1026 | 0.0005 | 1.2375% | 13/15 |

## futures_um_ex_btc — 91 assets
Rank stability (Spearman): 0.341. Eligible: 47.

| Leader | Discovery lead s | Holdout lead s | Holdout rank |
|---|---:|---:|---:|
| AXSUSDT | 3.17 | 2.34 | 6 |
| VETUSDT | 3.15 | 4.89 | 4 |
| XLMUSDT | 3.03 | 1.02 | 14 |
| TAOUSDT | 3.02 | -0.01 | 24 |
| TIAUSDT | 2.54 | 5.09 | 2 |
| STRKUSDT | 2.50 | 13.26 | 1 |
| WLDUSDT | 2.15 | 1.40 | 12 |
| DOGEUSDT | 1.93 | -1.53 | 38 |
| ACHUSDT | 1.63 | -2.19 | 44 |
| ZKUSDT | 1.50 | 0.23 | 21 |

| Leader → follower | Discovery asym | Holdout asym | Joint p | Incremental forecast R² | Positive days |
|---|---:|---:|---:|---:|---:|
| ONDOUSDT → SUSHIUSDT | 0.0651 | 0.0385 | 0.0063 | 1.2597% | 12/15 |
| DOTUSDT → NEOUSDT | 0.0650 | 0.0223 | 0.2450 | 1.4268% | 13/15 |
| SUIUSDT → NEOUSDT | 0.0626 | 0.0033 | 0.9420 | 1.3727% | 12/15 |
| HBARUSDT → SUSHIUSDT | 0.0621 | 0.0356 | 0.0030 | 1.0288% | 11/15 |
| APTUSDT → ROSEUSDT | 0.0594 | 0.0118 | 0.6685 | 1.2186% | 14/15 |
| LTCUSDT → SUSHIUSDT | 0.0571 | 0.0258 | 0.1614 | 0.7950% | 10/15 |
| ENSUSDT → ROSEUSDT | 0.0570 | 0.0179 | 0.2951 | 0.6875% | 12/15 |
| APTUSDT → NEOUSDT | 0.0565 | 0.0175 | 0.5945 | 1.8730% | 12/15 |
| AXSUSDT → ROSEUSDT | 0.0563 | 0.0099 | 0.8014 | 0.9211% | 11/15 |
| ENSUSDT → NEOUSDT | 0.0560 | 0.0293 | 0.0990 | 1.4024% | 12/15 |
