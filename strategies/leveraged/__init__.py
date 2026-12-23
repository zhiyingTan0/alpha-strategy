"""Leveraged ETF (3x TQQQ) & Hybrid Strategy Subpackage (`strategies/leveraged/`)."""
from strategies.leveraged.hybrid_rs_tqqq import hybrid_rs_tqqq_weights
from strategies.leveraged.macd_dip_tqqq import macd_dip_tqqq_weights
from strategies.leveraged.tqqq_sma200 import tqqq_sma200_weights

__all__ = [
    "hybrid_rs_tqqq_weights",
    "macd_dip_tqqq_weights",
    "tqqq_sma200_weights",
]
