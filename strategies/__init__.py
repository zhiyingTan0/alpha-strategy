"""Strategy registry exporting 1x strategies and `strategies/leveraged/` (3x / Hybrid) strategies."""
from strategies.buy_and_hold import buy_and_hold_weights
from strategies.laddered_dip import laddered_dip_weights
from strategies.leveraged import (
    hybrid_rs_tqqq_weights,
    macd_dip_tqqq_weights,
    tqqq_sma200_weights,
)
from strategies.right_side_ladder import right_side_ladder_weights

STRATEGY_REGISTRY = {
    "Hybrid MACD-Dip -> TQQQ": macd_dip_tqqq_weights,
    "Hybrid Right-Side -> TQQQ": hybrid_rs_tqqq_weights,
    # "Right-Side Rebound Ladder": right_side_ladder_weights,
    # "Laddered Dip & ATH-Exit": laddered_dip_weights,
    "TQQQ 200d-SMA (3x Bull)": tqqq_sma200_weights,
    "QQQ Buy & Hold": buy_and_hold_weights,
}

__all__ = [
    "STRATEGY_REGISTRY",
    "buy_and_hold_weights",
    "hybrid_rs_tqqq_weights",
    "laddered_dip_weights",
    "macd_dip_tqqq_weights",
    "right_side_ladder_weights",
    "tqqq_sma200_weights",
]
