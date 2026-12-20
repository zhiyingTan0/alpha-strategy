"""Leveraged & Inverse ETF (2x / 3x) Strategy Subpackage (`strategies/leveraged/`).

All strategies in this folder compute trend signals on the unleveraged index (`QQQ`)
to avoid leveraged volatility-decay distortion, and execute rotations across leveraged
or inverse ETFs (`TQQQ`, `SQQQ`, etc.) vs. `SGOV` T-bills.
"""
from strategies.leveraged.sqqq_sma200 import sqqq_sma200_weights
from strategies.leveraged.tqqq_sma200 import tqqq_sma200_weights
from strategies.leveraged.tqqq_sqqq_sma200 import tqqq_sqqq_sma200_weights

__all__ = [
    "sqqq_sma200_weights",
    "tqqq_sma200_weights",
    "tqqq_sqqq_sma200_weights",
]
