"""Strategy registry exporting each standalone strategy module."""
from strategies.buy_and_hold import buy_and_hold_weights
from strategies.laddered_dip import laddered_dip_weights
from strategies.right_side_ladder import right_side_ladder_weights

STRATEGY_REGISTRY = {
    "Right-Side Rebound Ladder": right_side_ladder_weights,
    "Laddered Dip & ATH-Exit": laddered_dip_weights,
    "QQQ Buy & Hold": buy_and_hold_weights,
}

__all__ = [
    "STRATEGY_REGISTRY",
    "buy_and_hold_weights",
    "laddered_dip_weights",
    "right_side_ladder_weights",
]
