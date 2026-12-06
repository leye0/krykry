# Market dissonance atlas

Positive incremental QLIKE or Brier gain means improvement over the volatility baseline. Day bootstrap intervals descriptive. Primary: 60-minute common-factor volatility; other rows exploratory.

| Market / target | Horizon | Baseline QLIKE | Dissonance QLIKE | Gain [95% interval] | AUC base / dissonance | Brier gain | Positive days |
|---|---:|---:|---:|---:|---:|---:|---:|
| spot/factor | 15 | 0.0631 | 0.0693 | -0.0063 [-0.0178, 0.0041] | 0.879 / 0.878 | -0.00202 | 7/15 |
| spot/factor | 60 | 0.1531 | 0.1670 | -0.0139 [-0.0309, 0.0015] | 0.816 / 0.808 | -0.00335 | 6/15 |
| spot/cross_section | 15 | 1.2911 | 1.2855 | 0.0056 [-0.0099, 0.0172] | 0.878 / 0.875 | -0.00225 | 11/15 |
| spot/cross_section | 60 | 1.3092 | 1.3279 | -0.0186 [-0.0242, -0.0136] | 0.820 / 0.806 | -0.00964 | 0/15 |
| futures_um/factor | 15 | 0.4612 | 0.4662 | -0.0050 [-0.0140, 0.0030] | 0.891 / 0.886 | -0.00232 | 7/15 |
| futures_um/factor | 60 | 0.5312 | 0.5365 | -0.0053 [-0.0247, 0.0122] | 0.818 / 0.798 | -0.00627 | 9/15 |
| futures_um/cross_section | 15 | 1.2692 | 1.2877 | -0.0186 [-0.0345, -0.0047] | 0.879 / 0.874 | -0.00141 | 4/15 |
| futures_um/cross_section | 60 | 1.3027 | 1.3161 | -0.0134 [-0.0209, -0.0066] | 0.817 / 0.794 | -0.00554 | 1/15 |