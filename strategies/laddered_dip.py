"""Standalone Strategy 2: Laddered Dip-Buy & ATH+5% / MACD-Crossover Profit-Take.

Rules (zero look-ahead: weights decided after day t close, applied to day t+1 returns):
  1. Buy Ladder (drawdown measured from pre-dip All-Time High `prior_ath`):
     - Drop >=  5% : +15% QQQ (15% cumulative)
     - Drop >= 10% : +20% QQQ (35% cumulative)
     - Drop >= 15% : +20% QQQ (55% cumulative)
     - Drop >= 20% : +25% QQQ (80% cumulative)
     - Drop >= 30% : All-in   (100% QQQ)
     Uninvested balance (1 - w_QQQ) is parked in SGOV earning T-bill yield.

  2. Sell Rule (profit cushion + momentum rollover):
     - Once QQQ rebounds >= prior_ath * (1 + PROFIT_BUFFER) (default +5% above old ATH),
       is near the latest running ATH (>= 95% of running ATH), and experiences a
       bearish MACD crossover (MACD histogram crosses from > 0 to <= 0):
       reduce QQQ weight by -50% (moving proceeds into SGOV).
     - Re-arms if running ATH subsequently climbs >= +4% above the previous sell high.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    ALL_IN_DD,
    ASSETS,
    BUY_RUNGS,
    CASH_IDX,
    NEAR_ATH_TOL,
    PROFIT_BUFFER,
    REARM_GAIN,
    RISK_ASSET,
    RISK_IDX,
    SELL_STEP,
)


def laddered_dip_weights(
    full_df: pd.DataFrame,
    pre_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    return_trades: bool = False,
) -> np.ndarray | tuple[np.ndarray, pd.DataFrame]:
    """Generate daily target weights [w_QQQ, w_SGOV] across `eval_df`."""
    close_col = f"{RISK_ASSET}_close"
    ret_col = f"{RISK_ASSET}_ret"
    macd_col = f"{RISK_ASSET}_macd"

    has_close = close_col in full_df.columns
    p_all = full_df[close_col] if has_close else np.exp(full_df[ret_col].cumsum())
    fmt_p = (lambda v: f"${v:.2f}") if has_close else (lambda v: f"{v:.4f}x")
    pre_ath = float(p_all.loc[pre_df.index].max()) if len(pre_df) > 0 else float(p_all.loc[eval_df.index[0]])

    p_eval = p_all.loc[eval_df.index].to_numpy(dtype=float)
    macd_eval = eval_df[macd_col].to_numpy(dtype=float)
    prev_pre_macd = float(pre_df[macd_col].iloc[-1]) if len(pre_df) > 0 else float(macd_eval[0])

    w_mkt = 0.0
    avg_cost = 0.0
    running_ath = pre_ath
    prior_ath = pre_ath
    reclaimed_ath = True
    first_rung_dd = BUY_RUNGS[0][0]
    bought = {th: False for th, _ in BUY_RUNGS}
    bought[ALL_IN_DD] = False
    sold_macd = False
    last_sell_ath = 0.0

    out = np.zeros((len(eval_df), len(ASSETS)), dtype=float)
    trades: list[dict] = []

    for t, price in enumerate(p_eval):
        dt = eval_df.index[t]
        macd_now = macd_eval[t]
        macd_prev = macd_eval[t - 1] if t > 0 else prev_pre_macd

        if price > running_ath:
            running_ath = price
            if sold_macd and running_ath >= (1.0 + REARM_GAIN) * last_sell_ath:
                sold_macd = False

        # Start a new drawdown cycle once price drops >= first_rung_dd below running ATH
        if reclaimed_ath and (1.0 - price / running_ath) >= first_rung_dd:
            prior_ath = running_ath
            reclaimed_ath = False
            bought = {k: False for k in bought}
            sold_macd = False

        if not reclaimed_ath:
            dd_cycle = 1.0 - price / prior_ath
            for th, add_w in BUY_RUNGS:
                if dd_cycle >= th and not bought[th]:
                    prev_w = w_mkt
                    w_mkt = min(1.0, w_mkt + add_w)
                    bought[th] = True
                    if w_mkt > prev_w:
                        added = w_mkt - prev_w
                        avg_cost = (prev_w * avg_cost + added * price) / w_mkt
                        trades.append({
                            "date": dt.strftime("%Y-%m-%d"),
                            "action": f"BUY +{added:.0%}",
                            "price": fmt_p(price),
                            "avg_buy_price": fmt_p(avg_cost),
                            "new_qqq_weight": f"{w_mkt:.0%}",
                            "trigger": f"P1={fmt_p(prior_ath)} (DD {dd_cycle:.1%} >= {th:.0%})",
                        })
            if dd_cycle >= ALL_IN_DD and not bought[ALL_IN_DD]:
                prev_w = w_mkt
                w_mkt = 1.0
                bought[ALL_IN_DD] = True
                if w_mkt > prev_w:
                    added = w_mkt - prev_w
                    avg_cost = (prev_w * avg_cost + added * price) / w_mkt
                    trades.append({
                        "date": dt.strftime("%Y-%m-%d"),
                        "action": f"BUY ALL-IN (+{added:.0%})",
                        "price": fmt_p(price),
                        "avg_buy_price": fmt_p(avg_cost),
                        "new_qqq_weight": "100%",
                        "trigger": f"P1={fmt_p(prior_ath)} (DD {dd_cycle:.1%} >= {ALL_IN_DD:.0%})",
                    })
            if price >= prior_ath:
                reclaimed_ath = True

        # Sell -50% only after +5% breakout cushion above prior ATH + near running ATH + MACD cross
        if (reclaimed_ath and w_mkt > 0.0 and not sold_macd
                and price >= (1.0 + PROFIT_BUFFER) * prior_ath
                and price >= NEAR_ATH_TOL * running_ath
                and macd_prev > 0.0 and macd_now <= 0.0):
            prev_w = w_mkt
            w_mkt = max(0.0, w_mkt - SELL_STEP)
            sold_w = prev_w - w_mkt
            pnl_vs_avg = (price / avg_cost - 1.0) if avg_cost > 0.0 else 0.0
            sold_macd = True
            last_sell_ath = running_ath
            trades.append({
                "date": dt.strftime("%Y-%m-%d"),
                "action": f"SELL -{sold_w:.0%}",
                "price": fmt_p(price),
                "avg_buy_price": fmt_p(avg_cost),
                "new_qqq_weight": f"{w_mkt:.0%}",
                "trigger": f"ATH+{PROFIT_BUFFER:.0%} & MACD cross ({pnl_vs_avg:+.1%} vs avg buy)",
            })
            if w_mkt <= 1e-9:
                w_mkt = 0.0
                avg_cost = 0.0

        out[t, RISK_IDX] = w_mkt
        out[t, CASH_IDX] = 1.0 - w_mkt

    if return_trades:
        cols = ["date", "action", "price", "avg_buy_price", "new_qqq_weight", "trigger"]
        return out, pd.DataFrame(trades, columns=cols)
    return out
