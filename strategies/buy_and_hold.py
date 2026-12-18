"""Standalone Strategy 1: 100% QQQ Buy & Hold benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import ASSETS, RISK_IDX


def buy_and_hold_weights(full_df: pd.DataFrame, pre_df: pd.DataFrame,
                         eval_df: pd.DataFrame) -> np.ndarray:
    """Allocate 100% to QQQ and 0% to SGOV on every trading day."""
    _ = (full_df, pre_df)
    w = np.zeros((len(eval_df), len(ASSETS)), dtype=float)
    w[:, RISK_IDX] = 1.0
    return w
