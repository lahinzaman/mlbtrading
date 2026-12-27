# MLB trading on Kalshi: research

Status: **no proven edge. Not ready for real money.** No order-placing code exists.

## Reproduce

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python collect.py      # July 2026; about an hour, resumable
    .venv/bin/python feasibility.py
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
