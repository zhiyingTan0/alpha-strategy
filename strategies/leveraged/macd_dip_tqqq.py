"""Hybrid MACD-Dip -> TQQQ Strategy: MACD Bullish-Cross Dip Entry + Stepped 3x TQQQ Rotation.

Architecture (Two Decoupled Layers — Zero Look-Ahead):
  Layer 1 — Total Equity Risk Budget `w_rs` (`0% .. 100%`, remainder `1 - w_rs` in SGOV):
    1. Dip Cycle & Trough Tracking (`P1 -> P2`):
       - Once `QQQ <= 0.95 * running_ath` (-5.0% ≈ 3.5 * sigma_d), enter `in_dip = True`, freeze
         pre-dip resistance peak `P1 = running_ath`, and track local trough `P2 = min(QQQ)`.
       - Never buy while `QQQ` makes new lows (`QQQ < P2`).
    2. Re-Entry (`MACD Bullish Cross -> Deploy to Dip Cap`, Volatility-Calibrated Ceiling):
       - While `in_dip` and `QQQ <= 0.965 * P1` (`MACD_DIP_BUY_CEILING`, -3.5% ≈ 2.5 * sigma_d,
         allowing `MACD(12,26,9)` ~1 * sigma_d of rebound room off `P2` on moderate 5–8.5% dips),
         wait for daily `QQQ` MACD histogram to cross bullish from `<= 0` to `> 0`.
       - On that close, scale `w_rs` up to the drawdown-depth cap (`RS_DD_CAPS`) for
         `dd_frac = (P1 - P2) / P1`:
           *  5% ~ 10% dip ->  40% equity budget (60% SGOV)
           * 10% ~ 15% dip ->  60% equity budget (40% SGOV)
           * 15% ~ 20% dip ->  80% equity budget (20% SGOV)
           * >= 20% dip    -> 100% equity budget ( 0% SGOV)
       - If a bear market makes a deeper second leg into a higher drawdown tier, the next
         bullish MACD crossover tops `w_rs` up to the new cap.
       - Once `QQQ >= P1`, the dip cycle completes (`in_dip = False`).
    3. Profit-Take Exit (`1.07 * P1` Breakout + Bearish MACD Cross):
       - When `not in_dip`, `QQQ >= 1.07 * P1` (`MACD_PROFIT_BUFFER = +7%` ≈ 5.0 * sigma_d),
         `QQQ >= 0.95 * running_ath`, and daily MACD histogram crosses bearish (`> 0` to `<= 0`),
         trim `-50%` of total fund into `SGOV` (re-arming after `+5%` higher ATH, `MACD_REARM_GAIN`).

  Layer 2 — Stepped `1x QQQ <-> 3x TQQQ` Leverage Ratchet `alpha` (`0% .. 100%` of `w_rs`):
    - Below 200d SMA (`QQQ < SMA200`): `alpha = 0%` -> `w_QQQ = w_rs`, `w_TQQQ = 0%`.
      All equity sits in `1x QQQ` (zero 3x bear decay; any TQQQ held above SMA200 immediately
      de-levers into 1x QQQ upon dropping below SMA200).
    - At / Above 200d SMA (`QQQ >= SMA200`): as `QQQ` climbs from `SMA200` toward `P1`,
      `alpha` ratchets upward in `HYBRID_TQQQ_STEPS = 4` rungs (`25% -> 50% -> 75% -> 100%`):
      `w_TQQQ = alpha * w_rs`, `w_QQQ = (1 - alpha) * w_rs`.
"""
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
    MACD_DIP_BUY_CEILING,
    MACD_PROFIT_BUFFER,
    MACD_REARM_GAIN,
    NEAR_ATH_TOL,
    RISK_ASSET,
    RISK_IDX,
    RS_DD_CAPS,
    RS_ENTRY_CEILING,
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


def macd_dip_tqqq_weights(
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

    # Layer 1 state (MACD Bullish-Cross Dip Risk Budget `w_rs`)
    w_rs = 0.0
    running_ath = pre_ath
    p1_ath = pre_ath
    p2_min = pre_ath
    in_dip = False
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

        macd_bull_cross = macd_prev <= 0.0 and macd_now > 0.0
        macd_bear_cross = macd_prev > 0.0 and macd_now <= 0.0

        dip_added = 0.0
        profit_sold = 0.0
        dd_frac_evt = 0.0
        cap_evt = 0.0

        # ---- Layer 1: MACD-Confirmed Dip Entry & ATH+7% MACD Profit-Take ----
        if q_now > running_ath:
            running_ath = q_now
            if sold_macd and running_ath >= (1.0 + MACD_REARM_GAIN) * last_sell_ath:
                sold_macd = False

        if not in_dip and q_now <= RS_ENTRY_CEILING * running_ath:
            in_dip = True
            p1_ath = running_ath
            p2_min = q_now
            sold_macd = False

        if in_dip:
            if q_now < p2_min:
                p2_min = q_now
            else:
                delta = p1_ath - p2_min
                ceiling_p = MACD_DIP_BUY_CEILING * p1_ath
                if delta > 0.0 and q_now <= ceiling_p and w_rs < 1.0 - 1e-9 and macd_bull_cross:
                    dd_frac_evt = delta / p1_ath
                    cap_evt = _dd_weight_cap(dd_frac_evt)
                    new_w_rs = max(w_rs, cap_evt)
                    if new_w_rs > w_rs + 1e-9:
                        dip_added = new_w_rs - w_rs
                        w_rs = new_w_rs

            if q_now >= p1_ath:
                in_dip = False

        if (not in_dip and w_rs > 0.0 and not sold_macd
                and q_now >= (1.0 + MACD_PROFIT_BUFFER) * p1_ath
                and q_now >= NEAR_ATH_TOL * running_ath
                and macd_bear_cross):
            old_w_rs = w_rs
            w_rs = max(0.0, w_rs - SELL_STEP)
            profit_sold = old_w_rs - w_rs
            sold_macd = True
            last_sell_ath = running_ath

        # ---- Layer 2: Stepped `1x QQQ <-> 3x TQQQ` Conversion (`alpha`) ----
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

            if profit_sold > 1e-9:
                action = f"PROFIT-TAKE -{profit_sold:.0%} -> SGOV"
                if prev_wt > 1e-9 and pre_trade_t_cost > 0.0:
                    pnl_t = t_now / pre_trade_t_cost - 1.0
                    trig = f"ATH+{MACD_PROFIT_BUFFER:.0%} & MACD bear cross ({LEV_ASSET} {pnl_t:+.1%} vs avg buy)"
                else:
                    pnl_q = (q_now / pre_trade_q_cost - 1.0) if pre_trade_q_cost > 0.0 else 0.0
                    trig = f"ATH+{MACD_PROFIT_BUFFER:.0%} & MACD bear cross ({RISK_ASSET} {pnl_q:+.1%} vs avg buy)"
            elif q_now < sma_now and prev_wt > 1e-9:
                pnl_t = (t_now / pre_trade_t_cost - 1.0) if pre_trade_t_cost > 0.0 else 0.0
                action = f"SWITCH {LEV_ASSET}->{RISK_ASSET} (<SMA{ma_window})"
                trig = (
                    f"{RISK_ASSET} {fmt_q(q_now)} < SMA{ma_window} {fmt_q(sma_now)} "
                    f"({LEV_ASSET} {pnl_t:+.1%} vs avg buy)"
                )
            elif dip_added > 1e-9 and alpha > prev_alpha + 1e-9:
                action = f"MACD BUY +{dip_added:.0%} -> {w_rs:.0%} ({alpha:.0%} {LEV_ASSET})"
                trig = (
                    f"MACD bull cross, DD {dd_frac_evt:.1%} (P1={fmt_q(p1_ath)}, P2={fmt_q(p2_min)}) "
                    f"-> {cap_evt:.0%} cap"
                )
            elif dip_added > 1e-9:
                tgt_asset = LEV_ASSET if alpha >= 1.0 - 1e-9 else (RISK_ASSET if alpha <= 1e-9 else f"{RISK_ASSET}/{LEV_ASSET}")
                action = f"MACD BUY +{dip_added:.0%} -> {w_rs:.0%} ({tgt_asset})"
                trig = (
                    f"MACD bull cross, DD {dd_frac_evt:.1%} (P1={fmt_q(p1_ath)}, P2={fmt_q(p2_min)}) "
                    f"-> {cap_evt:.0%} cap"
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
