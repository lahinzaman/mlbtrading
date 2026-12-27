"""Kalshi trading fees. Rates come from secondary sources; confirm against Kalshi."""
import math

TAKER = 0.07
MAKER = 0.0175


def fee(price, contracts, rate=TAKER, multiplier=1.0):
    """Total fee in dollars for one fill, rounded up to the cent."""
    raw = multiplier * rate * contracts * price * (1 - price)
    return math.ceil(round(raw * 100, 8)) / 100
