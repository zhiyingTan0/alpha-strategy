"""Main backtest entrypoint comparing Laddered Dip & ATH-Exit vs. QQQ Buy & Hold.

Usage examples:
    python backtest.py                              # default: 2018-01-01 ~ latest
    python backtest.py --start 2020-01-01           # custom start date
    python backtest.py --start 2025-01-01 --show-trades
    python backtest.py --refresh-data               # re-download latest Yahoo data
    python backtest.py --synthetic                  # offline pipeline test
"""
from __future__ import annotations

import argparse
import inspect

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    ASSETS,
    CASH_ASSET,
    CASH_IDX,
    DEFAULT_BACKTEST_START,
    FEE,
    LEV_ASSET,
    LEV_IDX,
    LEV_MA_WINDOW,
    MACD_PROFIT_BUFFER,
    PROFIT_BUFFER,
    RESULTS_DIR,
    RISK_ASSET,
    RISK_IDX,
    RS_ADD_WEIGHT,
)
from data import load_dataset
from strategies import STRATEGY_REGISTRY


def run_weights(rets: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Simulate daily target weights (T, N) after transaction costs (no look-ahead):
    weights[t] are decided after day t's close and applied to day t+1's return.
    """
    w = np.zeros(rets.shape[1], dtype=float)
    w[CASH_IDX] = 1.0
    vals, tos = [1.0], []
    for t in range(len(rets) - 1):
        w_new = weights[t]
        to = float(np.abs(w_new - w).sum())
        tos.append(to)
        vals.append(vals[-1] * np.exp(float(w_new @ rets[t + 1]) - to * FEE))
        w = w_new
    return np.asarray(vals, dtype=float), float(np.mean(tos))


def perf_stats(equity: np.ndarray, weights: np.ndarray, avg_to: float) -> dict[str, str]:
    equity = np.asarray(equity, dtype=float)
    r = np.diff(np.log(equity))
    ann = 252.0
    mu = float(r.mean() * ann)
    vol = float(r.std() * np.sqrt(ann) + 1e-12)
    downside = float(np.sqrt(np.mean(np.minimum(0.0, r) ** 2)) * np.sqrt(ann) + 1e-12)
    peak = np.maximum.accumulate(equity)
    mdd = float(np.max(1.0 - equity / peak))
    return {
        "Total Ret": f"{equity[-1] / equity[0] - 1.0:+.1%}",
        "Ann Ret": f"{mu:+.1%}",
        "Ann Vol": f"{vol:.1%}",
        "Sharpe": f"{mu / vol:+.2f}",
        "Sortino": f"{mu / downside:+.2f}",
        "Max DD": f"{mdd:.1%}",
        "Turnover": f"{avg_to:.2%}",
        "Avg Risk Wt": f"{(1.0 - weights[:, CASH_IDX]).mean():.1%}",
    }


SHORT_NAMES = {
    "Hybrid MACD-Dip -> TQQQ": "MACD-Dip->TQQQ",
    "Hybrid Right-Side -> TQQQ": "Hybrid RS->TQQQ",
    "Right-Side Rebound Ladder": "Right-Side 1x",
    "Laddered Dip & ATH-Exit": "Left-Side Dip",
    "TQQQ 200d-SMA (3x Bull)": "TQQQ 200d-SMA",
    f"{RISK_ASSET} Buy & Hold": f"{RISK_ASSET} Buy&Hold",
}


def _short_name(name: str) -> str:
    return SHORT_NAMES.get(name, name if len(name) <= 16 else name[:15] + "…")


def _format_ascii_table(headers: list[str], table_rows: list[list[str]], left_align_first: bool = True) -> str:
    """Render a compact, non-wrapping ASCII table with column dividers."""
    widths = [len(h) for h in headers]
    for row in table_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            if i == 0 and left_align_first:
                parts.append(cell.ljust(widths[i]))
            else:
                parts.append(cell.rjust(widths[i]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    for row in table_rows:
        lines.append(fmt_row(row))
    return "\n".join(lines)


def plot_position_vs_price(
    full_df: pd.DataFrame,
    pre_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    strat_w: np.ndarray,
    strat_eq: np.ndarray,
    bh_eq: np.ndarray,
    out_path,
    strat_name: str = "Laddered Dip & ATH-Exit",
    strat_color: str = "#d97706",
    buy_label: str = "Ladder Buy",
    sell_label: str = "ATH+5% & MACD Sell (-50%)",
    pos_idx: int = RISK_IDX,
    pos_asset: str = RISK_ASSET,
    ma_window: int | None = None,
    ma_type: str = "SMA",
) -> None:
    """Save 2-panel QQQ price/equity vs. strategy daily position-weight chart."""
    close_col = f"{RISK_ASSET}_close"
    has_close = close_col in full_df.columns
    p_all = full_df[close_col] if has_close else np.exp(full_df[f"{RISK_ASSET}_ret"].cumsum())
    p_eval_raw = p_all.loc[eval_df.index].to_numpy(dtype=float)
    q0 = float(p_eval_raw[0])
    q_sub = p_eval_raw / q0
    pre_max = float(p_all.loc[pre_df.index].max()) if len(pre_df) > 0 else q0
    ath_sub = np.maximum(pre_max / q0, np.maximum.accumulate(q_sub))

    pos_close_col = f"{pos_asset}_close"
    has_pos_close = pos_close_col in full_df.columns
    pos_eval_raw = full_df[pos_close_col].loc[eval_df.index].to_numpy(dtype=float) if has_pos_close else p_eval_raw

    w_pct = strat_w[:, pos_idx] * 100.0
    dw = np.diff(w_pct, prepend=0.0)
    buy_idx = np.where(dw > 1e-6)[0]
    sell_idx = np.where(dw < -1e-6)[0]
    dates = eval_df.index
    use_log = len(eval_df) > 750

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.75, 1.0]}
    )
    ax1.plot(dates, bh_eq, label=f"{RISK_ASSET} Buy & Hold", color="#dc2626", linewidth=1.7)
    if ma_window is not None:
        if ma_type.upper() == "BOTH":
            ema_sub = p_all.ewm(span=ma_window, adjust=False).mean().loc[eval_df.index].to_numpy(dtype=float) / q0
            sma_sub = p_all.rolling(ma_window, min_periods=1).mean().loc[eval_df.index].to_numpy(dtype=float) / q0
            ax1.plot(dates, ema_sub, label=f"{RISK_ASSET} {ma_window}d EMA (50%)", color="#7c3aed", linestyle="--", linewidth=1.25)
            ax1.plot(dates, sma_sub, label=f"{RISK_ASSET} {ma_window}d SMA (50%)", color="#64748b", linestyle="-.", linewidth=1.35)
        else:
            ma_series = (
                p_all.rolling(ma_window, min_periods=1).mean()
                if ma_type.upper() == "SMA"
                else p_all.ewm(span=ma_window, adjust=False).mean()
            )
            ma_sub = ma_series.loc[eval_df.index].to_numpy(dtype=float) / q0
            ax1.plot(dates, ma_sub, label=f"{RISK_ASSET} {ma_window}d {ma_type.upper()}", color="#64748b", linestyle="--", linewidth=1.3)
    else:
        ax1.plot(dates, ath_sub, label=f"{RISK_ASSET} Running ATH", color="#94a3b8", linestyle=":", linewidth=1.2)
    ax1.plot(dates, strat_eq, label=strat_name, color=strat_color, linewidth=2.2)
    if len(buy_idx) > 0:
        ax1.scatter(dates[buy_idx], q_sub[buy_idx], marker="^", s=48, color="#16a34a", zorder=6, label=buy_label)
        if has_pos_close and len(buy_idx) <= 25:
            for idx in buy_idx:
                ax1.annotate(
                    f"${pos_eval_raw[idx]:.1f}",
                    (dates[idx], q_sub[idx]),
                    textcoords="offset points",
                    xytext=(0, -13),
                    ha="center",
                    fontsize=7,
                    color="#15803d",
                )
    if len(sell_idx) > 0:
        ax1.scatter(dates[sell_idx], q_sub[sell_idx], marker="v", s=58, color="#2563eb", zorder=6, label=sell_label)
        if has_pos_close and len(sell_idx) <= 25:
            for idx in sell_idx:
                ax1.annotate(
                    f"${pos_eval_raw[idx]:.1f}",
                    (dates[idx], q_sub[idx]),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#1d4ed8",
                )
    if use_log:
        ax1.set_yscale("log")
    if has_close:
        secax = ax1.secondary_yaxis("right", functions=(lambda y: np.asarray(y) * q0, lambda p: np.asarray(p) / q0))
        secax.set_ylabel(f"{RISK_ASSET} Price ($)")
    ax1.set_ylabel("Equity / Price" + (" (log scale)" if use_log else ""))
    ax1.set_title(f"{strat_name} vs. {RISK_ASSET} ({dates[0].date()} ~ {dates[-1].date()})")
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)
    ax1.grid(True, alpha=0.25, which="both")

    ax2.step(dates, w_pct, where="post", color=strat_color, linewidth=1.6, label=f"{pos_asset} Position Weight (%)")
    ax2.fill_between(dates, 0, w_pct, step="post", color=strat_color, alpha=0.22)
    ax2.set_ylim(-3, 105)
    ax2.set_ylabel(f"{pos_asset} Position (%)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] Saved {strat_name} position vs. {RISK_ASSET} chart -> {out_path}")


def plot_hybrid_vs_price(
    full_df: pd.DataFrame,
    pre_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    strat_w: np.ndarray,
    strat_eq: np.ndarray,
    bh_eq: np.ndarray,
    out_path,
    strat_name: str = "Hybrid Right-Side -> TQQQ",
    strat_color: str = "#7c3aed",
    buy_label: str = "Right-Side Add",
    profit_buf: float = PROFIT_BUFFER,
) -> None:
    """Save 2-panel chart showing Hybrid Right-Side <-> TQQQ equity and stacked QQQ + TQQQ weights."""
    close_col = f"{RISK_ASSET}_close"
    has_close = close_col in full_df.columns
    p_all = full_df[close_col] if has_close else np.exp(full_df[f"{RISK_ASSET}_ret"].cumsum())
    p_eval_raw = p_all.loc[eval_df.index].to_numpy(dtype=float)
    q0 = float(p_eval_raw[0])
    q_sub = p_eval_raw / q0
    pre_max = float(p_all.loc[pre_df.index].max()) if len(pre_df) > 0 else q0
    ath_sub = np.maximum(pre_max / q0, np.maximum.accumulate(q_sub))
    sma_sub = p_all.rolling(LEV_MA_WINDOW, min_periods=1).mean().loc[eval_df.index].to_numpy(dtype=float) / q0

    w_qqq = strat_w[:, RISK_IDX] * 100.0
    w_tqqq = strat_w[:, LEV_IDX] * 100.0
    w_tot = w_qqq + w_tqqq

    dw_tot = np.diff(w_tot, prepend=0.0)
    dw_tqqq = np.diff(w_tqqq, prepend=0.0)
    rs_buy_idx = np.where(dw_tot > 1e-6)[0]
    rot_tqqq_idx = np.where((dw_tot <= 1e-6) & (dw_tqqq > 1e-6))[0]
    profit_sell_idx = np.where(dw_tot < -1e-6)[0]

    dates = eval_df.index
    use_log = len(eval_df) > 750
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.0), sharex=True, gridspec_kw={"height_ratios": [1.75, 1.0]}
    )
    ax1.plot(dates, bh_eq, label=f"{RISK_ASSET} Buy & Hold", color="#dc2626", linewidth=1.6)
    ax1.plot(dates, ath_sub, label=f"{RISK_ASSET} Running ATH", color="#94a3b8", linestyle=":", linewidth=1.1)
    ax1.plot(dates, sma_sub, label=f"{RISK_ASSET} {LEV_MA_WINDOW}d SMA", color="#64748b", linestyle="--", linewidth=1.25)
    ax1.plot(dates, strat_eq, label=strat_name, color=strat_color, linewidth=2.3)

    if len(rs_buy_idx) > 0:
        ax1.scatter(dates[rs_buy_idx], q_sub[rs_buy_idx], marker="^", s=46, color="#2563eb", zorder=6, label=buy_label)
    if len(rot_tqqq_idx) > 0:
        ax1.scatter(dates[rot_tqqq_idx], q_sub[rot_tqqq_idx], marker="^", s=44, color="#16a34a", zorder=6, label=f"Step Rotate {RISK_ASSET}->{LEV_ASSET}")
    if len(profit_sell_idx) > 0:
        ax1.scatter(dates[profit_sell_idx], q_sub[profit_sell_idx], marker="v", s=58, color="#db2777", zorder=7, label=f"ATH+{profit_buf:.0%} & MACD Trim (-50%)")

    if use_log:
        ax1.set_yscale("log")
    if has_close:
        secax = ax1.secondary_yaxis("right", functions=(lambda y: np.asarray(y) * q0, lambda p: np.asarray(p) / q0))
        secax.set_ylabel(f"{RISK_ASSET} Price ($)")
    ax1.set_ylabel("Equity / Price" + (" (log scale)" if use_log else ""))
    ax1.set_title(f"{strat_name} vs. {RISK_ASSET} ({dates[0].date()} ~ {dates[-1].date()})")
    ax1.legend(loc="upper left", fontsize=8.3, ncol=2)
    ax1.grid(True, alpha=0.25, which="both")

    ax2.fill_between(dates, 0, w_qqq, step="post", color="#2563eb", alpha=0.35, label=f"1x {RISK_ASSET} Weight (%)")
    ax2.fill_between(dates, w_qqq, w_tot, step="post", color="#16a34a", alpha=0.38, label=f"3x {LEV_ASSET} Weight (%)")
    ax2.step(dates, w_tot, where="post", color="#4c1d95", linewidth=1.4, label="Total Equity Budget (100% - SGOV)")
    ax2.set_ylim(-3, 105)
    ax2.set_ylabel("Stacked Allocation (%)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left", fontsize=8.3, ncol=3)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] Saved {strat_name} stacked allocation chart -> {out_path}")


def plot_equity_and_drawdown(
    eval_df: pd.DataFrame,
    curves: dict[str, np.ndarray],
    out_path,
) -> None:
    """Save 2-panel Equity Curve & Underwater Drawdown comparison chart."""
    dates = eval_df.index
    use_log = len(eval_df) > 750
    colors = {
        "Hybrid MACD-Dip -> TQQQ": "#0891b2",
        "Hybrid Right-Side -> TQQQ": "#7c3aed",
        "Right-Side Rebound Ladder": "#2563eb",
        "Laddered Dip & ATH-Exit": "#d97706",
        "TQQQ 200d-SMA (3x Bull)": "#16a34a",
        f"{RISK_ASSET} Buy & Hold": "#dc2626",
    }
    palette = ["#16a34a", "#7c3aed", "#0891b2", "#db2777", "#4b5563"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.6, 1.0]}
    )
    extra_idx = 0
    for name, eq in curves.items():
        if name in colors:
            c = colors[name]
        else:
            c = palette[extra_idx % len(palette)]
            extra_idx += 1
        ax1.plot(dates, eq, label=name, linewidth=2.0, color=c)
        peak = np.maximum.accumulate(eq)
        dd_pct = (eq / peak - 1.0) * 100.0
        ax2.plot(dates, dd_pct, label=name, linewidth=1.6, color=c)
        ax2.fill_between(dates, dd_pct, 0, alpha=0.14, color=c)

    if use_log:
        ax1.set_yscale("log")
    ax1.set_ylabel("Cumulative Equity" + (" (log)" if use_log else ""))
    ax1.set_title(f"Strategy Equity & Drawdown Comparison ({dates[0].date()} ~ {dates[-1].date()})")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.25, which="both")

    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] Saved equity & drawdown comparison -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest Laddered Dip & ATH-Exit vs. QQQ Buy & Hold")
    ap.add_argument("--start", type=str, default=DEFAULT_BACKTEST_START,
                    help=f"Backtest start date YYYY-MM-DD (default: {DEFAULT_BACKTEST_START})")
    ap.add_argument("--end", type=str, default=None,
                    help="Optional backtest end date YYYY-MM-DD (default: latest available)")
    ap.add_argument("--show-trades", action="store_true",
                    help="Print every buy/sell ladder event during the backtest")
    ap.add_argument("--refresh-data", action="store_true",
                    help="Re-download fresh market data from Yahoo Finance")
    ap.add_argument("--synthetic", action="store_true",
                    help="Run offline smoke test on synthetic GBM data")
    args = ap.parse_args()

    full_df = load_dataset(refresh=args.refresh_data, synthetic=args.synthetic)
    start_ts = pd.Timestamp(args.start)
    pre_df = full_df[full_df.index < start_ts]
    eval_df = full_df[full_df.index >= start_ts]
    if args.end:
        eval_df = eval_df[eval_df.index <= pd.Timestamp(args.end)]
    if len(eval_df) < 10:
        raise ValueError(f"Too few trading days ({len(eval_df)}) in selected date range.")

    ret_cols = [f"{a}_ret" for a in ASSETS]
    rets = eval_df[ret_cols].to_numpy(dtype=float)

    rows = []
    curves: dict[str, np.ndarray] = {}
    weights_map: dict[str, np.ndarray] = {}
    trades_map: dict[str, pd.DataFrame] = {}

    for name, strat_fn in STRATEGY_REGISTRY.items():
        if "return_trades" in inspect.signature(strat_fn).parameters:
            w, trades_df = strat_fn(full_df, pre_df, eval_df, return_trades=True)
            trades_map[name] = trades_df
        else:
            w = strat_fn(full_df, pre_df, eval_df)
        eq, avg_to = run_weights(rets, w)
        curves[name] = eq
        weights_map[name] = w
        rows.append(pd.Series(perf_stats(eq, w, avg_to), name=name))

    d0, d1 = eval_df.index[0].date(), eval_df.index[-1].date()
    perf_df = pd.DataFrame(rows)
    perf_headers = ["Strategy", *perf_df.columns.tolist()]
    perf_rows = [[str(idx), *[str(v) for v in perf_df.loc[idx]]] for idx in perf_df.index]
    print(f"\n===== Overall Backtest Performance ({d0} ~ {d1}, {len(eval_df)} trading days) =====")
    print(_format_ascii_table(perf_headers, perf_rows, left_align_first=True))

    # Year-by-year breakdown split into two compact, readable tables (Return & Avg Risk Weight)
    strat_names = list(curves.keys())
    short_headers = ["Year", *[_short_name(n) for n in strat_names]]
    yr_ret_rows: list[list[str]] = []
    yr_wt_rows: list[list[str]] = []

    idx_years = eval_df.index.year
    for yr in sorted(idx_years.unique()):
        mask = np.asarray(idx_years == yr)
        pos = np.where(mask)[0]
        i0, i1 = int(pos[0]), int(pos[-1])
        base_idx = max(0, i0 - 1) if i0 > 0 else 0

        ret_cells = [str(yr)]
        wt_cells = [str(yr)]
        for name in strat_names:
            eq = curves[name]
            r_yr = eq[i1] / eq[base_idx] - 1.0
            ret_cells.append(f"{r_yr:+.1%}")

            w_arr = weights_map[name]
            tot_risk = float((1.0 - w_arr[mask, CASH_IDX]).mean())
            q_wt = float(w_arr[mask, RISK_IDX].mean())
            t_wt = float(w_arr[mask, LEV_IDX].mean())
            # If strategy mixes both 1x QQQ and 3x TQQQ, show breakdown `Tot% (Q/T)`
            if q_wt > 1e-4 and t_wt > 1e-4:
                wt_cells.append(f"{tot_risk:5.1%} ({q_wt:2.0%}/{t_wt:2.0%})")
            else:
                wt_cells.append(f"{tot_risk:.1%}")

        yr_ret_rows.append(ret_cells)
        yr_wt_rows.append(wt_cells)

    print("\n===== Year-by-Year Annual Return =====")
    print(_format_ascii_table(short_headers, yr_ret_rows, left_align_first=False))

    print("\n===== Year-by-Year Average Risk Weight (Non-Cash %; Hybrid shows Total (QQQ/TQQQ)) =====")
    print(_format_ascii_table(short_headers, yr_wt_rows, left_align_first=False))

    for name, trades_df in trades_map.items():
        slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")
        while "__" in slug:
            slug = slug.replace("__", "_")
        csv_path = RESULTS_DIR / f"trades_{slug}.csv"
        trades_df.to_csv(csv_path, index=False)
        if args.show_trades:
            print(f"\n===== {name} Trade Log ({len(trades_df)} events -> {csv_path.name}) =====")
            if len(trades_df) > 0:
                print(trades_df.to_string(index=False))
        elif len(trades_df) > 0:
            preview_n = 12
            shown = trades_df.tail(preview_n)
            header_note = (
                f"last {len(shown)} of {len(trades_df)} events; pass --show-trades for all, full CSV -> {csv_path.name}"
                if len(trades_df) > preview_n
                else f"all {len(trades_df)} events -> {csv_path.name}"
            )
            print(f"\n===== {name} Buy / Sell Prices ({header_note}) =====")
            print(shown.to_string(index=False))

    bh_name = f"{RISK_ASSET} Buy & Hold"
    if "Hybrid MACD-Dip -> TQQQ" in weights_map and bh_name in curves:
        plot_hybrid_vs_price(
            full_df, pre_df, eval_df,
            weights_map["Hybrid MACD-Dip -> TQQQ"],
            curves["Hybrid MACD-Dip -> TQQQ"],
            curves[bh_name],
            RESULTS_DIR / "macd_dip_tqqq_vs_qqq.png",
            strat_name="Hybrid MACD-Dip -> TQQQ",
            strat_color="#0891b2",
            buy_label="MACD Bull Cross -> Dip Cap",
            profit_buf=MACD_PROFIT_BUFFER,
        )
    if "Hybrid Right-Side -> TQQQ" in weights_map and bh_name in curves:
        plot_hybrid_vs_price(
            full_df, pre_df, eval_df,
            weights_map["Hybrid Right-Side -> TQQQ"],
            curves["Hybrid Right-Side -> TQQQ"],
            curves[bh_name],
            RESULTS_DIR / "hybrid_rs_tqqq_vs_qqq.png",
            strat_name="Hybrid Right-Side -> TQQQ",
            strat_color="#7c3aed",
            buy_label=f"Right-Side Add (+{RS_ADD_WEIGHT:.0%})",
        )
    if "Right-Side Rebound Ladder" in weights_map and bh_name in curves:
        plot_position_vs_price(
            full_df, pre_df, eval_df,
            weights_map["Right-Side Rebound Ladder"],
            curves["Right-Side Rebound Ladder"],
            curves[bh_name],
            RESULTS_DIR / "right_side_position_vs_qqq.png",
            strat_name="Right-Side Rebound Ladder",
            strat_color="#2563eb",
            buy_label=f"Right-Side Rebound Buy (+{RS_ADD_WEIGHT:.0%})",
        )
    if "Laddered Dip & ATH-Exit" in weights_map and bh_name in curves:
        plot_position_vs_price(
            full_df, pre_df, eval_df,
            weights_map["Laddered Dip & ATH-Exit"],
            curves["Laddered Dip & ATH-Exit"],
            curves[bh_name],
            RESULTS_DIR / "ladder_position_vs_qqq.png",
            strat_name="Laddered Dip & ATH-Exit",
            strat_color="#d97706",
            buy_label="Left-Side Dip Buy",
        )
    if "TQQQ 200d-SMA (3x Bull)" in weights_map and bh_name in curves:
        plot_position_vs_price(
            full_df, pre_df, eval_df,
            weights_map["TQQQ 200d-SMA (3x Bull)"],
            curves["TQQQ 200d-SMA (3x Bull)"],
            curves[bh_name],
            RESULTS_DIR / "tqqq_sma200_position_vs_qqq.png",
            strat_name="TQQQ 200d-SMA (3x Bull)",
            strat_color="#16a34a",
            buy_label=f"QQQ > 200d SMA -> Buy 100% {LEV_ASSET}",
            sell_label=f"QQQ < 200d SMA -> Sell 100% {LEV_ASSET}",
            pos_idx=LEV_IDX,
            pos_asset=LEV_ASSET,
            ma_window=LEV_MA_WINDOW,
            ma_type="SMA",
        )
    plot_equity_and_drawdown(
        eval_df,
        curves,
        RESULTS_DIR / "equity_comparison.png",
    )


if __name__ == "__main__":
    main()
