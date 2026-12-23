"""Hybrid B Strategy: Right-Side Rebound Ladder (1x QQQ) <-> Stepped 3x TQQQ Rotation.

Architecture (Two Decoupled Layers — Zero Look-Ahead):
  Layer 1 — Total Equity Risk Budget `w_rs` (`0% .. 100%`, remainder `1 - w_rs` in SGOV):
    - Controlled by the Right-Side Rebound Ladder (`right_side_ladder.py` logic):
      * Enters a dip cycle once `QQQ <= 0.95 * running_ath` (`P1 = running_ath`, `P2 = local trough`).
      * Never buys falling knives (`price < P2`); adds `+15%` (`RS_ADD_WEIGHT`) per confirmed
        `+5% * (P1 - P2)` rebound step off `P2`, capped by drawdown depth (`RS_DD_CAPS`).
      * Profit-Taking at Extended Highs: once `QQQ >= 1.05 * P1`, `QQQ >= 0.95 * running_ath`,
        and daily MACD histogram crosses bearish (`> 0 -> <= 0`), trims `-50%` into `SGOV`.

  Layer 2 — Stepped `1x QQQ <-> 3x TQQQ` Leverage Ratio `alpha` (`0% .. 100%` of `w_rs`):
    - Below 200d SMA (`QQQ < SMA200`):
      * `alpha = 0%` -> `w_TQQQ = 0%`, `w_QQQ = w_rs`.
      * All equity exposure sits in unleveraged `1x QQQ` (zero 3x bear decay, while Right-Side
        Ladder accumulates cheap QQQ shares off the confirmed bottom `P2`).
    - At / Above 200d SMA (`QQQ >= SMA200`):
      * As `QQQ` climbs from `SMA200` back toward `P1` (prior ATH), `alpha` ratchets upward in
        `HYBRID_TQQQ_STEPS = 4` discrete rungs (`25% -> 50% -> 75% -> 100%` of `w_rs`):
        `w_TQQQ = alpha * w_rs`, `w_QQQ = (1 - alpha) * w_rs`.
      * Monotonic ratchet while `QQQ >= SMA200` prevents daily back-and-forth churn above the
        moving average; dropping back below `SMA200` resets `alpha = 0%`, immediately converting
        all `TQQQ` back to `1x QQQ`.
"""

#1 tiny gradually switch from qqq to tqqq is better when above sma200 than switch all position at once 
#reasonL avoid fake signal: Tiny Exposure on the 2020-03-10 1-Day Whipsaw: On the 2020-03-10 fake bounce 
# (QQQ = $196.28 > SMA200 $191.26), because QQQ was barely above SMA200 and far below P1 = $227.89, Hybrid B was only at Rung 1 (25% of w_rs = 15% TQQQ + 45% QQQ + 40% SGOV) instead of 100% TQQQ, 
# and flipped that 15% TQQQ back to 1x QQQ the next day instead of eating a -12.9% portfolio loss.
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from config import (
    ASSETS,
    CASH_IDX,
    HYBRID_TQQQ_STEPS,
    LEV_ASSET,
    LEV_IDX,
    LEV_MA_WINDOW,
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
    if not RS_DD_CAPS:
        return 1.0
    cap = 0.0
    for min_dd, max_w in RS_DD_CAPS:
        if dd_frac >= min_dd:
            cap = max_w
    return cap


def hybrid_rs_tqqq_weights(
    full_df: pd.DataFrame,
    pre_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    ma_window: int = LEV_MA_WINDOW,
    n_steps: int = HYBRID_TQQQ_STEPS,
    return_trades: bool = False,
) -> np.ndarray | tuple[np.ndarray, pd.DataFrame]:
    """Generate daily target weights [w_QQQ, w_SGOV, w_TQQQ] across `eval_df`."""
    q_close_col = f"{RISK_ASSET}_close"
    t_close_col = f"{LEV_ASSET}_close"
    ret_col = f"{RISK_ASSET}_ret"
    macd_col = f"{RISK_ASSET}_macd"

    has_q_close = q_close_col in full_df.columns
    has_t_close = t_close_col in full_df.columns

    q_all = full_df[q_close_col] if has_q_close else np.exp(full_df[ret_col].cumsum())
    t_all = full_df[t_close_col] if has_t_close else np.exp(full_df[f"{LEV_ASSET}_ret"].cumsum())
    sma_all = q_all.rolling(ma_window, min_periods=1).mean()

    fmt_q = (lambda v: f"${v:.2f}") if has_q_close else (lambda v: f"{v:.4f}x")
    fmt_t = (lambda v: f"${v:.2f}") if has_t_close else (lambda v: f"{v:.4f}x")

    pre_ath = float(q_all.loc[pre_df.index].max()) if len(pre_df) > 0 else float(q_all.loc[eval_df.index[0]])
    prev_pre_macd = float(pre_df[macd_col].iloc[-1]) if len(pre_df) > 0 else float(eval_df[macd_col].iloc[0])

    q_eval = q_all.loc[eval_df.index].to_numpy(dtype=float)
    t_eval = t_all.loc[eval_df.index].to_numpy(dtype=float)
    sma_eval = sma_all.loc[eval_df.index].to_numpy(dtype=float)
    macd_eval = eval_df[macd_col].to_numpy(dtype=float)

    # Layer 1 state (Right-Side Rebound Ladder)
    w_rs = 0.0
    running_ath = pre_ath
    p1_ath = pre_ath
    p2_min = pre_ath
    in_dip = False
    anchor_p: float | None = None
    sold_macd = False
    last_sell_ath = 0.0

    # Layer 2 state (Stepped QQQ -> TQQQ ratchet above SMA200)
    max_alpha_cycle = 0.0

    # Cost-basis tracking for trade log
    prev_wq = 0.0
    prev_wt = 0.0
    avg_q_cost = 0.0
    avg_t_cost = 0.0

    out = np.zeros((len(eval_df), len(ASSETS)), dtype=float)
    trades: list[dict] = []

    for t in range(len(eval_df)):
        dt = eval_df.index[t]
        q_now = q_eval[t]
        t_now = t_eval[t]
        sma_now = sma_eval[t]
        macd_now = macd_eval[t]
        macd_prev = macd_eval[t - 1] if t > 0 else prev_pre_macd

        rs_added = 0.0
        rs_sold = 0.0
        dd_frac_evt = 0.0
        reb_frac_evt = 0.0

        # ---- Layer 1: Right-Side Rebound Ladder Risk Budget (`w_rs`) ----
        if q_now > running_ath:
            running_ath = q_now
            if sold_macd and running_ath >= (1.0 + REARM_GAIN) * last_sell_ath:
                sold_macd = False

        if not in_dip and q_now <= RS_ENTRY_CEILING * running_ath:
            in_dip = True
            p1_ath = running_ath
            p2_min = q_now
            anchor_p = None
            sold_macd = False

        if in_dip:
            if q_now < p2_min:
                p2_min = q_now
                anchor_p = None
            else:
                delta = p1_ath - p2_min
                ceiling_p = RS_ENTRY_CEILING * p1_ath
                if delta > 0.0 and q_now <= ceiling_p and w_rs < 1.0 - 1e-9:
                    trigger_p = (
                        p2_min + RS_FIRST_REBOUND * delta
                        if anchor_p is None
                        else anchor_p + RS_NEXT_REBOUND * delta
                    )
                    if q_now >= trigger_p:
                        dd_frac_evt = delta / p1_ath
                        max_w = max(w_rs, _dd_weight_cap(dd_frac_evt))
                        new_w_rs = min(max_w, w_rs + RS_ADD_WEIGHT)
                        if new_w_rs > w_rs + 1e-9:
                            rs_added = new_w_rs - w_rs
                            w_rs = new_w_rs
                            anchor_p = q_now
                            reb_frac_evt = (q_now - p2_min) / delta

            if q_now >= p1_ath:
                in_dip = False

        if (not in_dip and w_rs > 0.0 and not sold_macd
                and q_now >= (1.0 + PROFIT_BUFFER) * p1_ath
                and q_now >= NEAR_ATH_TOL * running_ath
                and macd_prev > 0.0 and macd_now <= 0.0):
            old_w_rs = w_rs
            w_rs = max(0.0, w_rs - SELL_STEP)
            rs_sold = old_w_rs - w_rs
            sold_macd = True
            last_sell_ath = running_ath

        # ---- Layer 2: Stepped `QQQ <-> TQQQ` Conversion (`alpha`) ----
        prev_alpha = max_alpha_cycle
        if q_now < sma_now:
            max_alpha_cycle = 0.0
            alpha = 0.0
        else:
            if p1_ath > sma_now * 1.005:
                raw_a = min(1.0, max(0.0, (q_now - sma_now) / (p1_ath - sma_now)))
            else:
                raw_a = 1.0
            if n_steps > 0:
                step_a = min(1.0, (math.floor(raw_a * n_steps) + 1) / n_steps) if raw_a < 1.0 else 1.0
                max_alpha_cycle = max(max_alpha_cycle, step_a)
                alpha = max_alpha_cycle
            else:
                alpha = raw_a

        wq = (1.0 - alpha) * w_rs
        wt = alpha * w_rs
        ws = max(0.0, 1.0 - wq - wt)

        out[t, RISK_IDX] = wq
        out[t, CASH_IDX] = ws
        out[t, LEV_IDX] = wt

        # ---- Trade Log & Average Buy-In Price Tracking ----
        dw_q = wq - prev_wq
        dw_t = wt - prev_wt
        if abs(dw_q) > 1e-6 or abs(dw_t) > 1e-6:
            pre_trade_t_cost = avg_t_cost
            pre_trade_q_cost = avg_q_cost

            if dw_q > 1e-9:
                avg_q_cost = (prev_wq * avg_q_cost + dw_q * q_now) / wq
            elif wq <= 1e-9:
                avg_q_cost = 0.0

            if dw_t > 1e-9:
                avg_t_cost = (prev_wt * avg_t_cost + dw_t * t_now) / wt
            elif wt <= 1e-9:
                avg_t_cost = 0.0

            if rs_sold > 1e-9:
                action = f"PROFIT-TAKE -{rs_sold:.0%} -> SGOV"
                if prev_wt > 1e-9 and pre_trade_t_cost > 0.0:
                    pnl_t = t_now / pre_trade_t_cost - 1.0
                    trig = f"ATH+{PROFIT_BUFFER:.0%} & MACD cross ({LEV_ASSET} {pnl_t:+.1%} vs avg buy)"
                else:
                    pnl_q = (q_now / pre_trade_q_cost - 1.0) if pre_trade_q_cost > 0.0 else 0.0
                    trig = f"ATH+{PROFIT_BUFFER:.0%} & MACD cross ({RISK_ASSET} {pnl_q:+.1%} vs avg buy)"
            elif q_now < sma_now and prev_wt > 1e-9:
                pnl_t = (t_now / pre_trade_t_cost - 1.0) if pre_trade_t_cost > 0.0 else 0.0
                action = f"SWITCH {LEV_ASSET}->{RISK_ASSET} (<SMA{ma_window})"
                trig = (
                    f"{RISK_ASSET} {fmt_q(q_now)} < SMA{ma_window} {fmt_q(sma_now)} "
                    f"({LEV_ASSET} {pnl_t:+.1%} vs avg buy)"
                )
            elif rs_added > 1e-9 and alpha > prev_alpha + 1e-9:
                action = f"RS BUY +{rs_added:.0%} & ->{LEV_ASSET} ({alpha:.0%})"
                trig = (
                    f"DD {dd_frac_evt:.1%}, Reb +{reb_frac_evt:.1%} & "
                    f"SMA{ma_window} {fmt_q(sma_now)} -> P1 {fmt_q(p1_ath)}"
                )
            elif rs_added > 1e-9:
                tgt_asset = LEV_ASSET if alpha >= 1.0 - 1e-9 else (RISK_ASSET if alpha <= 1e-9 else f"{RISK_ASSET}/{LEV_ASSET}")
                action = f"RS BUY +{rs_added:.0%} ({tgt_asset})"
                trig = (
                    f"P1={fmt_q(p1_ath)}, P2={fmt_q(p2_min)} "
                    f"(DD {dd_frac_evt:.1%}, Reb +{reb_frac_evt:.1%} of delta)"
                )
            else:
                action = f"ROTATE {RISK_ASSET}->{LEV_ASSET} ({alpha:.0%} rung)"
                trig = f"Climb SMA{ma_window} {fmt_q(sma_now)} -> P1 {fmt_q(p1_ath)}"

            shown_t_avg = fmt_t(avg_t_cost) if wt > 1e-9 else (fmt_t(pre_trade_t_cost) if prev_wt > 1e-9 else "—")
            trades.append({
                "date": dt.strftime("%Y-%m-%d"),
                "action": action,
                "qqq_price": fmt_q(q_now),
                "tqqq_price": fmt_t(t_now),
                "avg_tqqq_buy": shown_t_avg,
                "allocation": f"{wq:.0%} {RISK_ASSET} / {wt:.0%} {LEV_ASSET} / {ws:.0%} SGOV",
                "trigger": trig,
            })
            prev_wq, prev_wt = wq, wt

    if return_trades:
        cols = ["date", "action", "qqq_price", "tqqq_price", "avg_tqqq_buy", "allocation", "trigger"]
        return out, pd.DataFrame(trades, columns=cols)
    return out
