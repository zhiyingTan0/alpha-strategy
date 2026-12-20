"""Standalone Strategy 3: Right-Side Rebound Ladder & ATH+5% / MACD-Crossover Exit.

Right-Side Trading Logic (右侧交易, zero look-ahead: decided after day t close, applied to day t+1):
  1. Peak-to-Trough Tracking (P1 -> P2):
     - Track running All-Time High `running_ath`.
     - Once QQQ drops below `RS_ENTRY_CEILING * running_ath` (default 0.95 * P1, i.e., >= 5% dip),
       enter a dip cycle with peak `P1 = running_ath` and running local minimum `P2 = price`.
     - While price continues making new lows (`price < P2`): do NOT buy on the way down.
       Update `P2 = price`, expand `delta = P1 - P2`, and reset the rebound anchor (`anchor_p = None`).

  2. Right-Side Rebound Buying:
     - First confirmation buy off local trough `P2`: once price rebounds to
       `price >= P2 + RS_FIRST_REBOUND * delta` (default `P2 + 0.05 * delta`) while
       `price <= RS_ENTRY_CEILING * P1` (`0.95 * P1`), buy `+15% QQQ` (`RS_ADD_WEIGHT`, 15% of total fund)
       and set `anchor_p = price`.
     - Continued bounce: on each subsequent trading day where price climbs at least another
       `RS_NEXT_REBOUND * delta` (`+0.05 * delta`) above `anchor_p` and remains `<= 0.95 * P1`,
       add another `+15% QQQ` (at most one `+15%` step per day to avoid over-committing on
       single-day bear-market short squeezes) and update `anchor_p = price`.
     - Continued drop: if price rolls over below `P2`, `P2` updates to the new lower trough
       and the exact same rebound algorithm resumes from the new `P2` and larger `delta`.
     - Drawdown-depth exposure budget (`RS_DD_CAPS`): caps cumulative QQQ weight by how deep
       `delta / P1` has reached (e.g., 40% for 5-10% dips, 60% for 10-15%, 80% for 15-20%,
       100% for >= 20% crashes) so shallow sideways chop does not exhaust dry powder early.
     - Ceiling: buying stops above `0.95 * P1`; once `price >= P1`, the dip cycle completes.

  3. Profit-Taking Exit (identical to `laddered_dip.py` for apples-to-apples entry comparison):
     - Sell `-50% QQQ` into SGOV when `price >= 1.05 * P1`, `price >= 0.95 * running_ath`,
       and daily MACD histogram crosses from `> 0` to `<= 0` (re-arming after +4% higher ATH).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    ASSETS,
    CASH_IDX,
    NEAR_ATH_TOL,
    PROFIT_BUFFER,
    REARM_GAIN,
    RISK_ASSET,
    RISK_IDX,
    RS_ADD_WEIGHT,
    RS_DD_CAPS,
    RS_ENTRY_CEILING,
    RS_FIRST_REBOUND,
    RS_NEXT_REBOUND,
    SELL_STEP,
)


def _dd_weight_cap(dd_frac: float) -> float:
    """Return maximum cumulative QQQ allocation allowed for peak-to-trough drawdown `dd_frac`."""
    if not RS_DD_CAPS:
        return 1.0
    cap = 0.0
    for min_dd, max_w in RS_DD_CAPS:
        if dd_frac >= min_dd:
            cap = max_w
    return cap


def right_side_ladder_weights(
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
    p1_ath = pre_ath
    p2_min = pre_ath
    in_dip = False
    anchor_p: float | None = None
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

        # Activate dip cycle once price falls below P1 * 0.95
        if not in_dip and price <= RS_ENTRY_CEILING * running_ath:
            in_dip = True
            p1_ath = running_ath
            p2_min = price
            anchor_p = None
            sold_macd = False

        if in_dip:
            if price < p2_min:
                # Continued drop: update local min P2 and wait for a fresh right-side rebound
                p2_min = price
                anchor_p = None
            else:
                delta = p1_ath - p2_min
                ceiling_p = RS_ENTRY_CEILING * p1_ath
                if delta > 0.0 and price <= ceiling_p and w_mkt < 1.0 - 1e-9:
                    trigger_p = (
                        p2_min + RS_FIRST_REBOUND * delta
                        if anchor_p is None
                        else anchor_p + RS_NEXT_REBOUND * delta
                    )
                    if price >= trigger_p:
                        dd_frac = delta / p1_ath
                        max_w = max(w_mkt, _dd_weight_cap(dd_frac))
                        new_w = min(max_w, w_mkt + RS_ADD_WEIGHT)
                        if new_w > w_mkt + 1e-9:
                            prev_w = w_mkt
                            added = new_w - prev_w
                            avg_cost = (prev_w * avg_cost + added * price) / new_w
                            w_mkt = new_w
                            anchor_p = price
                            reb_frac = (price - p2_min) / delta
                            trades.append({
                                "date": dt.strftime("%Y-%m-%d"),
                                "action": f"BUY +{added:.0%}",
                                "price": fmt_p(price),
                                "avg_buy_price": fmt_p(avg_cost),
                                "new_qqq_weight": f"{w_mkt:.0%}",
                                "trigger": (
                                    f"P1={fmt_p(p1_ath)}, P2={fmt_p(p2_min)} "
                                    f"(DD {dd_frac:.1%}, Reb +{reb_frac:.1%} of delta)"
                                ),
                            })

            if price >= p1_ath:
                in_dip = False

        # Profit-taking rule: ATH + 5% cushion + near running ATH + bearish MACD crossover
        if (not in_dip and w_mkt > 0.0 and not sold_macd
                and price >= (1.0 + PROFIT_BUFFER) * p1_ath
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
