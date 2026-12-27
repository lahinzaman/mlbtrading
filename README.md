# MLB trading on Kalshi: research

Status: **no proven edge. Not ready for real money.** No order-placing code exists.

## Reproduce

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python collect.py      # July 2026; about an hour, resumable
    .venv/bin/python feasibility.py
    .venv/bin/python collect.py --start 2026-03-20 --end 2026-06-30   # about 2 hours
    .venv/bin/python edge_test.py    # about 2 minutes
    .venv/bin/python -m pytest

Data is cached in `data/` (not committed). August 2026 onward is locked for a
final test: do not load, plot or tune on it.

## July 2026 feasibility test

The model trains on play-by-play before July. It buys after a play when it sees
a 3c edge after fees and 1c slippage, 10 contracts, once per game, held to
settlement. Settings were fixed before the run.
Delay counts from MLB's play-end timestamp, not from when its feed published.

    train: 3711 games, 276,926 states
    test:  361 games, 27,008 states, 3,522,246 trades
    
    PRICE REACTION to scoring plays (0 = MLB play end time; full move 0.096)
     seconds  move    n  share
         -30 0.004 2343  0.045
         -20 0.032 2339  0.336
         -15 0.045 2341  0.469
         -10 0.060 2341  0.626
          -5 0.079 2340  0.824
          -2 0.085 2339  0.886
           0 0.088 2340  0.917
           2 0.090 2341  0.934
           5 0.091 2342  0.948
          10 0.093 2341  0.969
          20 0.095 2340  0.987
          30 0.095 2342  0.992
          60 0.096 2337  1.004
    
    DOES THE MODEL KNOW ANYTHING THE PRICE DOESN'T?
     delay     n  brier_market  brier_model  model_weight      lo     hi
         0 26465        0.1573       0.1576        0.4976  0.1072 0.9688
         5 26465        0.1570       0.1576        0.4120 -0.0022 0.9011
        10 26462        0.1568       0.1575        0.3461 -0.0820 0.8425
        30 26448        0.1567       0.1575        0.3328 -0.1039 0.8441
    
    PRIMARY BACKTEST (3c edge, 1c slippage, 10 contracts, one entry per game)
     delay  games    pnl    roi     lo    hi  max_drawdown
         0    306  26.80  0.021 -0.083 0.121         80.51
         1    300  14.03  0.011 -0.090 0.108         75.25
         2    298  30.28  0.024 -0.074 0.122         79.57
         5    287 -41.43 -0.034 -0.136 0.070        109.67
        10    272 -91.84 -0.074 -0.173 0.027        142.66
        20    268 -88.49 -0.074 -0.179 0.032        158.15
        30    281 -84.05 -0.069 -0.174 0.035        102.89
    
    SENSITIVITY at 5 s delay (exploratory: picking the best row is overfitting)
     min_edge  slippage  games     pnl    roi     lo     hi  max_drawdown
         0.02      0.00    350 -178.08 -0.110 -0.200 -0.020        199.33
         0.02      0.01    327 -105.45 -0.070 -0.159  0.020        183.94
         0.03      0.00    325  -71.89 -0.049 -0.141  0.045        160.22
         0.03      0.01    287  -41.43 -0.034 -0.136  0.070        109.67
         0.05      0.00    244  -34.16 -0.035 -0.144  0.080         92.25
         0.05      0.01    216  -80.62 -0.097 -0.227  0.028        110.77
         0.08      0.00    162   13.38  0.026 -0.146  0.188         37.93
         0.08      0.01    137   49.69  0.120 -0.063  0.302         26.54

Reading: no delay gives a return distinguishable from zero, and the baseline
model is no more accurate than Kalshi's price. The model may add a little to the
price at zero delay (weight interval excludes 0); from 5 s on it does not clearly.

Limits: first later trade stands in for the ask, order book depth is unknown,
the MLB feed's publishing delay is unmeasured, and one month cannot detect an
edge of a few percent.

## Walk-forward test, April-July 2026

Two models start from Kalshi's price and predict May, June and July using only
earlier months. Rules were committed (c2a5a52) before the run. Main rule: 5 s
delay, 1c edge after fees and 1c slippage, one entry per game.

**Both failed the main rule**: outcome model -5.9% (95% -12.2 to +0.4), drift
model -5.4% (-12.5 to +1.6), 1,169 games, negative in all three months. The
positive rows at 2 s and 10 s are inside the noise; do not pick them.

What did hold up:
* The drift model predicts price moves (follow-through 0.58, 0.31 to 0.86), but
  its average predicted edge is 0.5c, below the cost of taking.
* No overreaction to scoring plays. Prices drift about 0.4c further over 5 min.
* Live takers lost 2.4c per contract after fees (1.3 to 3.5). Makers averaged
  +1.0c (-0.1 to +2.1), before allowing for our worse speed and queue position.

    matched 1631 games, 1631 downloaded
    month
    2026-04    462
    2026-05    416
    2026-06    392
    2026-07    361 
    11,277,517 trades
    
    ===== OUTCOME MODEL, 1169 unseen games =====
    accuracy gain over price (Brier x1000): 0.102  [-0.076, 0.279]
    10-min price follow-through per unit of predicted edge: 0.20 [-0.02, 0.42]
    average predicted edge: 0.36c, 99th percentile 2.94c
    
    weights (last fit)
     disagree    bats  starter    pen   tired  move60  move300  since_open   level    park   month  shrink
       0.0000  0.0000  -0.0001 0.0000 -0.0001  0.0000   0.0000      0.0000 -0.0000 -0.0000 2026-05   0.003
       0.0020 -0.0006  -0.0039 0.0035 -0.0059  0.0039   0.0042      0.0063  0.0049 -0.0062 2026-06   0.030
       0.0344  0.0116  -0.0275 0.0172 -0.0334  0.0173   0.0131      0.0376  0.0249 -0.0731 2026-07   0.100
    
    DELAY SWEEP, main rule
     delay  games     pnl     roi      lo     hi  max_drawdown
         0   1066    5.61  0.0012 -0.0547 0.0584        128.40
         2   1009 -102.84 -0.0248 -0.0839 0.0326        167.83
         5    897 -210.40 -0.0593 -0.1222 0.0038        248.83
        10    678   33.27  0.0131 -0.0647 0.0888        129.76
        30    578  -88.09 -0.0446 -0.1350 0.0434        172.97
    
    main rule by month
      month  games     pnl     roi      lo     hi  max_drawdown
    2026-05    339  -30.52 -0.0241 -0.1369 0.0895         76.05
    2026-06    289 -117.13 -0.1037 -0.2202 0.0192        185.23
    2026-07    269  -62.75 -0.0544 -0.1581 0.0561         97.78
    
    other edge thresholds at 5 s (exploratory)
     min_edge  games     pnl     roi      lo     hi  max_drawdown
         0.00   1103 -173.03 -0.0383 -0.0938 0.0185        263.82
         0.02    646 -123.90 -0.0512 -0.1338 0.0310        164.81
         0.03    426 -132.59 -0.0878 -0.1911 0.0162        191.68
    
    ===== DRIFT MODEL, 1169 unseen games =====
    accuracy gain over price (Brier x1000): 0.123  [-0.004, 0.248]
    10-min price follow-through per unit of predicted edge: 0.58 [0.31, 0.86]
    average predicted edge: 0.49c, 99th percentile 2.38c
    
    weights (last fit)
     disagree   bats  starter     pen   tired  move60  move300  since_open   level    park   month  shrink
       0.0495 0.0116  -0.0095 -0.0045 -0.0159  0.0178   0.0043      0.0135 -0.0112 -0.0072 2026-05     0.1
       0.0398 0.0066  -0.0063 -0.0008 -0.0088  0.0209  -0.0033      0.0189 -0.0025 -0.0060 2026-06     0.1
       0.0432 0.0091  -0.0037 -0.0031 -0.0070  0.0212  -0.0038      0.0140 -0.0083 -0.0073 2026-07     0.1
    
    DELAY SWEEP, main rule
     delay  games     pnl     roi      lo     hi  max_drawdown
         0    979   -2.98 -0.0008 -0.0592 0.0588        155.38
         2    919   81.06  0.0220 -0.0416 0.0811         98.51
         5    774 -164.28 -0.0538 -0.1246 0.0159        204.04
        10    580   49.64  0.0237 -0.0606 0.1075        104.53
        30    581  -57.10 -0.0290 -0.1204 0.0642        135.41
    
    main rule by month
      month  games     pnl     roi      lo     hi  max_drawdown
    2026-05    306  -13.73 -0.0115 -0.1231 0.0983         72.05
    2026-06    269 -113.70 -0.0976 -0.2101 0.0162        176.40
    2026-07    199  -36.85 -0.0533 -0.2025 0.1012         81.44
    
    other edge thresholds at 5 s (exploratory)
     min_edge  games     pnl     roi      lo     hi  max_drawdown
         0.00   1036 -159.82 -0.0379 -0.0957 0.0209        238.17
         0.02    531  -66.89 -0.0339 -0.1280 0.0566        147.73
         0.03    346  -76.50 -0.0632 -0.1759 0.0477        148.25
    
    OVERREACTION: further move in the same direction after 30 s (negative = overreaction)
                plays  minutes_later     n  cents      lo     hi
    all scoring plays              5 10904 0.3559  0.2152 0.5003
    all scoring plays             10 10614 0.3510  0.1322 0.5822
    all scoring plays             20  9839 0.2622 -0.0474 0.5710
     price moved 10c+              5  4269 0.4478  0.1689 0.7325
     price moved 10c+             10  4226 0.3420 -0.0858 0.7454
     price moved 10c+             20  4021 0.3989 -0.1881 0.9680
    
    WHO MAKES MONEY after fees, held to settlement
      phase      price   who  contracts_m  cents_per_contract       lo      hi
       live (0.0, 0.1] taker     367.3099             -1.1149  -2.1410  0.0495
       live (0.0, 0.1] maker     367.3099              0.7470  -0.4149  1.7714
       live (0.1, 0.3] taker     379.6043             -2.7055  -4.7897 -0.4682
       live (0.1, 0.3] maker     379.6043              1.3398  -0.8989  3.4255
       live (0.3, 0.5] taker     444.7277             -4.4336  -6.6179 -2.2722
       live (0.3, 0.5] maker     444.7277              2.3368   0.1735  4.5226
       live (0.5, 0.7] taker     541.7279             -2.9373  -5.2939 -0.3855
       live (0.5, 0.7] maker     541.7279              0.8497  -1.7014  3.2064
       live (0.7, 0.9] taker     359.6460             -1.8896  -3.9499  0.0441
       live (0.7, 0.9] maker     359.6460              0.5790  -1.3504  2.6407
       live (0.9, 1.0] taker     275.3186             -0.0933  -1.2737  0.9435
       live (0.9, 1.0] maker     275.3186             -0.2812  -1.3207  0.8962
    pregame (0.1, 0.3] taker       0.2942              0.6226 -22.9144 35.5667
    pregame (0.1, 0.3] maker       0.2942             -2.3804 -37.3174 21.1802
    pregame (0.3, 0.5] taker      37.1474             -2.9526  -8.8744  2.9781
    pregame (0.3, 0.5] maker      37.1474              0.7902  -5.1405  6.7123
    pregame (0.5, 0.7] taker     122.0259             -3.1886  -7.5066  0.9821
    pregame (0.5, 0.7] maker     122.0259              1.0670  -3.1044  5.3873
    pregame (0.7, 0.9] taker       3.6494             -5.9217 -26.9202 10.4003
    pregame (0.7, 0.9] maker       3.6494              4.2067 -12.1141 25.1970
       live        ALL taker    2368.3343             -2.4088  -3.5059 -1.3370
       live        ALL maker    2368.3343              1.0190  -0.0601  2.1193
    pregame        ALL taker     163.1168             -3.1891  -6.5174  0.0981
    pregame        ALL maker     163.1168              1.0680  -2.2213  4.3966
