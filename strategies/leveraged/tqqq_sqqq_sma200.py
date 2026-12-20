"""Combined 3x Bull/Bear Strategy: QQQ 200-Day SMA Switch (`100% TQQQ <-> 100% SQQQ`).

Execution & Signal Alignment (Zero Look-Ahead):
  - Signal is observed at day t's close (`QQQ_close[t]` vs. `QQQ_SMA200[t]`).
  - Rebalance executes at day t's close (Market-On-Close) and earns day t+1's return,
    net of 2 bps turnover fee per leg (4 bps total on a full 100% TQQQ <-> 100% SQQQ flip).

Rules:
  - QQQ crosses from below to above its 200-day SMA:
      Sell all SQQQ (if held) and Buy 100% TQQQ.
  - QQQ crosses from above to below its 200-day SMA:
      Sell all TQQQ (if held) and Buy 100% SQQQ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    ASSETS,
    CASH_IDX,
    INV_ASSET,
    INV_IDX,
    LEV_ASSET,
    LEV_IDX,
    LEV_MA_WINDOW,
    LEV_WAIT_FIRST_CROSS,
    RISK_ASSET,
)


def tqqq_sqqq_sma200_weights(
    full_df: pd.DataFrame,
    pre_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    window: int = LEV_MA_WINDOW,
    wait_first_cross: bool = LEV_WAIT_FIRST_CROSS,
    return_trades: bool = False,
) -> np.ndarray | tuple[np.ndarray, pd.DataFrame]:
    """Generate daily target weights [w_QQQ, w_SGOV, w_TQQQ, w_SQQQ] across `eval_df`."""
    q_close_col = f"{RISK_ASSET}_close"
    t_close_col = f"{LEV_ASSET}_close"
    s_close_col = f"{INV_ASSET}_close"
    has_q_close = q_close_col in full_df.columns
    has_t_close = t_close_col in full_df.columns
    has_s_close = s_close_col in full_df.columns

    q_all = full_df[q_close_col] if has_q_close else np.exp(full_df[f"{RISK_ASSET}_ret"].cumsum())
    t_all = full_df[t_close_col] if has_t_close else np.exp(full_df[f"{LEV_ASSET}_ret"].cumsum())
    s_all = full_df[s_close_col] if has_s_close else np.exp(full_df[f"{INV_ASSET}_ret"].cumsum())
    sma_all = q_all.rolling(window, min_periods=1).mean()

    fmt_q = (lambda v: f"${v:.2f}") if has_q_close else (lambda v: f"{v:.4f}x")
    fmt_t = (lambda v: f"${v:.2f}") if has_t_close else (lambda v: f"{v:.4f}x")
    fmt_s = (lambda v: f"${v:.2f}") if has_s_close else (lambda v: f"{v:.4f}x")
    ma_label = f"SMA{window}"

    q_eval = q_all.loc[eval_df.index].to_numpy(dtype=float)
    t_eval = t_all.loc[eval_df.index].to_numpy(dtype=float)
    s_eval = s_all.loc[eval_df.index].to_numpy(dtype=float)
    sma_eval = sma_all.loc[eval_df.index].to_numpy(dtype=float)

    if len(pre_df) > 0:
        prev_q0 = float(q_all.loc[pre_df.index].iloc[-1])
        prev_sma0 = float(sma_all.loc[pre_df.index].iloc[-1])
    else:
        prev_q0 = float(q_eval[0])
        prev_sma0 = float(sma_eval[0])

    # State is one of: "CASH", "TQQQ", "SQQQ"
    state = "CASH"
    armed_below = (not wait_first_cross) or (prev_q0 <= prev_sma0)
    armed_above = (not wait_first_cross) or (prev_q0 >= prev_sma0)
    entry_p = 0.0

    out = np.zeros((len(eval_df), len(ASSETS)), dtype=float)
    trades: list[dict] = []

    for t in range(len(eval_df)):
        dt = eval_df.index[t]
        date_str = dt.strftime("%Y-%m-%d")
        q_now = q_eval[t]
        t_now = t_eval[t]
        s_now = s_eval[t]
        sma_now = sma_eval[t]

        if state == "CASH":
            if q_now > sma_now and armed_below:
                state = "TQQQ"
                entry_p = t_now
                trades.append({
                    "date": date_str,
                    "action": f"BUY 100% {LEV_ASSET}",
                    "price": fmt_t(t_now),
                    "avg_buy_price": fmt_t(entry_p),
                    "new_position": f"100% {LEV_ASSET}",
                    "trigger": f"{RISK_ASSET} {fmt_q(q_now)} crossed above {ma_label} {fmt_q(sma_now)}",
                })
            elif q_now < sma_now and armed_above:
                state = "SQQQ"
                entry_p = s_now
                trades.append({
                    "date": date_str,
                    "action": f"BUY 100% {INV_ASSET}",
                    "price": fmt_s(s_now),
                    "avg_buy_price": fmt_s(entry_p),
                    "new_position": f"100% {INV_ASSET}",
                    "trigger": f"{RISK_ASSET} {fmt_q(q_now)} crossed below {ma_label} {fmt_q(sma_now)}",
                })
            else:
                if q_now <= sma_now:
                    armed_below = True
                if q_now >= sma_now:
                    armed_above = True

        elif state == "TQQQ":
            if q_now < sma_now:
                pnl = (t_now / entry_p - 1.0) if entry_p > 0.0 else 0.0
                trades.append({
                    "date": date_str,
                    "action": f"SELL 100% {LEV_ASSET}",
                    "price": fmt_t(t_now),
                    "avg_buy_price": fmt_t(entry_p),
                    "new_position": "0% (Flip)",
                    "trigger": (
                        f"{RISK_ASSET} {fmt_q(q_now)} crossed below {ma_label} {fmt_q(sma_now)} "
                        f"({pnl:+.1%} vs buy)"
                    ),
                })
                state = "SQQQ"
                entry_p = s_now
                trades.append({
                    "date": date_str,
                    "action": f"BUY 100% {INV_ASSET}",
                    "price": fmt_s(s_now),
                    "avg_buy_price": fmt_s(entry_p),
                    "new_position": f"100% {INV_ASSET}",
                    "trigger": f"{RISK_ASSET} {fmt_q(q_now)} crossed below {ma_label} {fmt_q(sma_now)} -> All-in {INV_ASSET}",
                })

        elif state == "SQQQ":
            if q_now > sma_now:
                pnl = (s_now / entry_p - 1.0) if entry_p > 0.0 else 0.0
                trades.append({
                    "date": date_str,
                    "action": f"SELL 100% {INV_ASSET}",
                    "price": fmt_s(s_now),
                    "avg_buy_price": fmt_s(entry_p),
                    "new_position": "0% (Flip)",
                    "trigger": (
                        f"{RISK_ASSET} {fmt_q(q_now)} crossed above {ma_label} {fmt_q(sma_now)} "
                        f"({pnl:+.1%} vs buy)"
                    ),
                })
                state = "TQQQ"
                entry_p = t_now
                trades.append({
                    "date": date_str,
                    "action": f"BUY 100% {LEV_ASSET}",
                    "price": fmt_t(t_now),
                    "avg_buy_price": fmt_t(entry_p),
                    "new_position": f"100% {LEV_ASSET}",
                    "trigger": f"{RISK_ASSET} {fmt_q(q_now)} crossed above {ma_label} {fmt_q(sma_now)} -> All-in {LEV_ASSET}",
                })

        if state == "TQQQ":
            out[t, LEV_IDX] = 1.0
        elif state == "SQQQ":
            out[t, INV_IDX] = 1.0
        else:
            out[t, CASH_IDX] = 1.0

    if return_trades:
        cols = ["date", "action", "price", "avg_buy_price", "new_position", "trigger"]
        return out, pd.DataFrame(trades, columns=cols)
    return out
