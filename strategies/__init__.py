"""Strategy registry exporting 1x strategies and `strategies/leveraged/` (2x / 3x) strategies."""
from strategies.buy_and_hold import buy_and_hold_weights
from strategies.laddered_dip import laddered_dip_weights
from strategies.leveraged import (
    sqqq_sma200_weights,
    tqqq_sma200_weights,
    tqqq_sqqq_sma200_weights,
)
from strategies.right_side_ladder import right_side_ladder_weights

STRATEGY_REGISTRY = {
    "Right-Side Rebound Ladder": right_side_ladder_weights,
    "Laddered Dip & ATH-Exit": laddered_dip_weights,
    "TQQQ 200d-SMA (3x Bull)": tqqq_sma200_weights,
    "SQQQ 200d-SMA (3x Bear)": sqqq_sma200_weights,
    "TQQQ/SQQQ 200d-SMA Switch": tqqq_sqqq_sma200_weights,
    "QQQ Buy & Hold": buy_and_hold_weights,
}

__all__ = [
    "STRATEGY_REGISTRY",
    "buy_and_hold_weights",
    "laddered_dip_weights",
    "right_side_ladder_weights",
    "sqqq_sma200_weights",
    "tqqq_sma200_weights",
    "tqqq_sqqq_sma200_weights",
]
