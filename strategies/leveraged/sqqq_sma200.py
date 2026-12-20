"""3x Inverse Bear Strategy: QQQ 200-Day SMA Breakdown -> 100% SQQQ / 100% SGOV.
Concluson: not really a good strtategy, below sma200 -> dip -> rebounce back to sma200, already lost some money

Execution & Signal Alignment (Zero Look-Ahead):
  - Signal is observed at day t's close (`QQQ_close[t]` vs. `QQQ_SMA200[t]`).
  - Rebalance executes at day t's close (Market-On-Close, `SQQQ_close[t]`) and earns
    day t+1's return (`log(Close[t+1] / Close[t])`), net of 2 bps turnover fee.

Rules:
  - Buy 100% SQQQ: QQQ crosses from above to below its 200-day SMA.
  - Sell 100% SQQQ (into 100% SGOV): QQQ crosses from below to above its 200-day SMA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    ASSETS,
    CASH_IDX,
    INV_ASSET,
    INV_IDX,
    LEV_MA_WINDOW,
    LEV_WAIT_FIRST_CROSS,
    RISK_ASSET,
)


def sqqq_sma200_weights(
    full_df: pd.DataFrame,
    pre_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    window: int = LEV_MA_WINDOW,
    wait_first_cross: bool = LEV_WAIT_FIRST_CROSS,
    return_trades: bool = False,
) -> np.ndarray | tuple[np.ndarray, pd.DataFrame]:
    """Generate daily target weights [w_QQQ, w_SGOV, w_TQQQ, w_SQQQ] across `eval_df`."""
    q_close_col = f"{RISK_ASSET}_close"
    s_close_col = f"{INV_ASSET}_close"
    has_q_close = q_close_col in full_df.columns
    has_s_close = s_close_col in full_df.columns

    q_all = full_df[q_close_col] if has_q_close else np.exp(full_df[f"{RISK_ASSET}_ret"].cumsum())
    s_all = full_df[s_close_col] if has_s_close else np.exp(full_df[f"{INV_ASSET}_ret"].cumsum())
    sma_all = q_all.rolling(window, min_periods=1).mean()

    fmt_q = (lambda v: f"${v:.2f}") if has_q_close else (lambda v: f"{v:.4f}x")
    fmt_s = (lambda v: f"${v:.2f}") if has_s_close else (lambda v: f"{v:.4f}x")
    ma_label = f"SMA{window}"

    q_eval = q_all.loc[eval_df.index].to_numpy(dtype=float)
    s_eval = s_all.loc[eval_df.index].to_numpy(dtype=float)
    sma_eval = sma_all.loc[eval_df.index].to_numpy(dtype=float)

    if len(pre_df) > 0:
        prev_q0 = float(q_all.loc[pre_df.index].iloc[-1])
        prev_sma0 = float(sma_all.loc[pre_df.index].iloc[-1])
    else:
        prev_q0 = float(q_eval[0])
        prev_sma0 = float(sma_eval[0])

    in_sqqq = False
    armed_above = (not wait_first_cross) or (prev_q0 >= prev_sma0)
    entry_sqqq_p = 0.0

    out = np.zeros((len(eval_df), len(ASSETS)), dtype=float)
    trades: list[dict] = []

    for t in range(len(eval_df)):
        dt = eval_df.index[t]
        q_now = q_eval[t]
        s_now = s_eval[t]
        sma_now = sma_eval[t]

        if not in_sqqq:
            if q_now >= sma_now:
                armed_above = True
            elif armed_above and q_now < sma_now:
                in_sqqq = True
                armed_above = False
                entry_sqqq_p = s_now
                action_label = (
                    f"BUY 100% {INV_ASSET}"
                    if (wait_first_cross or t > 0 or prev_q0 >= prev_sma0)
                    else f"INIT 100% {INV_ASSET}"
                )
                trades.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "action": action_label,
                    "price": fmt_s(s_now),
                    "avg_buy_price": fmt_s(entry_sqqq_p),
                    "new_position": f"100% {INV_ASSET}",
                    "trigger": f"{RISK_ASSET} {fmt_q(q_now)} crossed below {ma_label} {fmt_q(sma_now)}",
                })
        else:
            if q_now > sma_now:
                in_sqqq = False
                armed_above = True
                pnl = (s_now / entry_sqqq_p - 1.0) if entry_sqqq_p > 0.0 else 0.0
                trades.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "action": f"SELL 100% {INV_ASSET}",
                    "price": fmt_s(s_now),
                    "avg_buy_price": fmt_s(entry_sqqq_p),
                    "new_position": "100% SGOV",
                    "trigger": (
                        f"{RISK_ASSET} {fmt_q(q_now)} crossed above {ma_label} {fmt_q(sma_now)} "
                        f"({pnl:+.1%} vs buy)"
                    ),
                })
                entry_sqqq_p = 0.0

        w_inv = 1.0 if in_sqqq else 0.0
        out[t, INV_IDX] = w_inv
        out[t, CASH_IDX] = 1.0 - w_inv

    if return_trades:
        cols = ["date", "action", "price", "avg_buy_price", "new_position", "trigger"]
        return out, pd.DataFrame(trades, columns=cols)
    return out
