"""Market data loader: Yahoo Finance dividend-adjusted total-return prices
(with BIL backfill for SGOV prior to its 2020-05-26 inception), MACD histogram,
local CSV cache, and offline synthetic mode.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import requests

from config import ASSETS, CACHE_DIR, CASH_ASSET, LEV_ASSET, RISK_ASSET, WARMUP_START

UA = {"User-Agent": "Mozilla/5.0 (alpha-strategy)"}


def macd_hist(close: pd.Series) -> pd.Series:
    """Normalized MACD histogram: (MACD_12_26 - Signal_9) / Close * 100."""
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    return ((macd_line - signal_line) / close * 100.0).clip(-2.0, 2.0)


def _yf_closes(tickers: list[str], start: str = WARMUP_START) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=True)
    if raw.empty:
        raise RuntimeError("yfinance returned empty DataFrame")
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
    return closes


def _nasdaq_close(sym: str, start: str = WARMUP_START) -> pd.Series:
    url = f"https://api.nasdaq.com/api/quote/{sym}/historical"
    r = requests.get(url, params={"assetclass": "etf", "fromdate": start, "limit": 9999},
                     headers=UA, timeout=25)
    r.raise_for_status()
    rows = r.json()["data"]["tradesTable"]["rows"] or []
    return pd.Series({
        pd.to_datetime(row["date"]).normalize(): float(row["close"].replace(",", ""))
        for row in rows
    }).sort_index()


def _backfill_sgov(closes: pd.DataFrame, bil: pd.Series | None) -> None:
    """SGOV launched 2020-05-26; splice scaled BIL (1-3M T-bill ETF) prior to launch."""
    if CASH_ASSET not in closes.columns:
        return
    first_valid = closes[CASH_ASSET].first_valid_index()
    if first_valid is None:
        return
    pre = closes.index < first_valid
    if not pre.any():
        return
    if bil is not None and bil.notna().any():
        bc = bil.reindex(closes.index).ffill().bfill()
        anchor = bc.loc[first_valid]
        if pd.notna(anchor) and anchor > 0:
            closes.loc[pre, CASH_ASSET] = bc.loc[pre] * (closes.loc[first_valid, CASH_ASSET] / anchor)
            return
    closes.loc[pre, CASH_ASSET] = closes.loc[first_valid, CASH_ASSET]


def _backfill_tqqq(closes: pd.DataFrame) -> None:
    """TQQQ launched 2010-02-11; splice 3x daily QQQ net of 2x T-bill financing & 0.95% fee prior to launch."""
    if LEV_ASSET not in closes.columns or RISK_ASSET not in closes.columns:
        return
    first_valid = closes[LEV_ASSET].first_valid_index()
    if first_valid is None:
        return
    pre_loc = closes.index.get_loc(first_valid)
    if not isinstance(pre_loc, int) or pre_loc <= 0:
        return

    q_close = closes[RISK_ASSET].ffill().bfill()
    q_ret = q_close.pct_change().fillna(0.0)
    if CASH_ASSET in closes.columns and closes[CASH_ASSET].notna().any():
        c_ret = closes[CASH_ASSET].ffill().bfill().pct_change().fillna(0.0)
    else:
        c_ret = pd.Series(0.0, index=closes.index)

    # 3x daily QQQ total return - 2x overnight cash financing - 0.95% annual expense/swap spread
    synth_ret = (3.0 * q_ret - 2.0 * c_ret - 0.0095 / 252.0).clip(lower=-0.95)
    anchor_price = float(closes.loc[first_valid, LEV_ASSET])
    # Chain backwards from `first_valid` so TQQQ price is seamless across 2010-02-11
    sub_rets = synth_ret.iloc[1 : pre_loc + 1].to_numpy(dtype=float)
    rev_factors = np.cumprod((1.0 + sub_rets)[::-1])[::-1]
    pre_prices = anchor_price / rev_factors
    closes.iloc[:pre_loc, closes.columns.get_loc(LEV_ASSET)] = pre_prices


def fetch_prices(start: str = WARMUP_START) -> pd.DataFrame:
    tickers = ASSETS + (["BIL"] if CASH_ASSET == "SGOV" else [])
    try:
        closes = _yf_closes(tickers, start=start)
        if all(a in closes.columns and closes[a].notna().sum() > 200 for a in ASSETS):
            etf = closes[ASSETS].copy()
            _backfill_sgov(etf, closes["BIL"] if "BIL" in closes.columns else None)
            _backfill_tqqq(etf)
            print(f"[data] Downloaded dividend-adjusted ETF prices from Yahoo ({len(etf)} days)")
            return etf
    except Exception as exc:  # noqa: BLE001
        print(f"[data] Yahoo fetch failed ({str(exc)[:60]}), falling back to Nasdaq API")

    cols = {}
    for sym in ASSETS:
        cols[sym] = _nasdaq_close(sym, start=start)
        time.sleep(0.25)
    bil = None
    if CASH_ASSET == "SGOV":
        try:
            bil = _nasdaq_close("BIL", start=start)
        except Exception:  # noqa: BLE001
            bil = None
    etf = pd.DataFrame(cols).sort_index()
    _backfill_sgov(etf, bil)
    _backfill_tqqq(etf)
    return etf


def build_from_closes(closes: pd.DataFrame) -> pd.DataFrame:
    closes = closes.ffill()
    log_rets = np.log(closes / closes.shift(1))
    cols: dict[str, pd.Series] = {
        f"{RISK_ASSET}_close": closes[RISK_ASSET],
        f"{LEV_ASSET}_close": closes[LEV_ASSET],
        f"{RISK_ASSET}_macd": macd_hist(closes[RISK_ASSET]),
    }
    for asset in ASSETS:
        cols[f"{asset}_ret"] = log_rets[asset]
    df = pd.DataFrame(cols).dropna()
    df.index.name = "date"
    return df


def make_synthetic(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(WARMUP_START, "2026-12-16")
    n = len(dates)
    regime = np.repeat(rng.integers(0, 3, n // 70 + 1), 70)[:n]
    drifts = np.array([0.0009, -0.0014, 0.0003])[regime]
    vols = np.array([0.009, 0.022, 0.012])[regime]
    q_lr = drifts + vols * rng.standard_normal(n)
    s_lr = np.full(n, 0.00012)
    t_simple = np.clip(3.0 * np.expm1(q_lr) - 2.0 * np.expm1(s_lr) - 0.0088 / 252.0, -0.95, None)
    qqq = pd.Series(100.0 * np.exp(np.cumsum(q_lr)), index=dates)
    sgov = pd.Series(100.0 * np.exp(np.cumsum(s_lr)), index=dates)
    tqqq = pd.Series(50.0 * np.exp(np.cumsum(np.log1p(t_simple))), index=dates)
    return build_from_closes(pd.DataFrame({
        RISK_ASSET: qqq,
        CASH_ASSET: sgov,
        LEV_ASSET: tqqq,
    }))


def load_dataset(refresh: bool = False, synthetic: bool = False) -> pd.DataFrame:
    if synthetic:
        print("[data] Running in offline synthetic-data mode")
        return make_synthetic()
    cache_file = CACHE_DIR / "market_data.csv"
    expected_cols = [
        f"{RISK_ASSET}_close",
        f"{LEV_ASSET}_close",
        f"{RISK_ASSET}_macd",
        *[f"{a}_ret" for a in ASSETS],
    ]
    legacy_cols = [f"{RISK_ASSET}_macd", f"{RISK_ASSET}_ret", f"{CASH_ASSET}_ret"]
    if cache_file.exists() and not refresh:
        df = pd.read_csv(cache_file, parse_dates=["date"], index_col="date")
        warmup_cutoff = pd.Timestamp(WARMUP_START) + pd.Timedelta(days=45)
        if all(c in df.columns for c in expected_cols) and len(df) > 200 and df.index[0] <= warmup_cutoff:
            print(f"[data] Loaded cached dataset: {cache_file} ({df.index[0].date()} ~ {df.index[-1].date()})")
            return df[expected_cols]
        print(f"[data] Refreshing cache to cover start={WARMUP_START} and columns={expected_cols}...")
    try:
        closes = fetch_prices()
        df = build_from_closes(closes)
        df.to_csv(cache_file)
        print(f"[data] Cached dataset to {cache_file} ({df.shape[0]} trading days)")
        return df
    except Exception as exc:  # noqa: BLE001
        if cache_file.exists() and not refresh:
            df = pd.read_csv(cache_file, parse_dates=["date"], index_col="date")
            if all(c in df.columns for c in legacy_cols) and len(df) > 200:
                print(f"[data] Price refresh unavailable ({str(exc)[:60]}); approximating {LEV_ASSET} from legacy cache")
                if f"{LEV_ASSET}_ret" not in df.columns:
                    r_q = np.expm1(df[f"{RISK_ASSET}_ret"])
                    r_s = np.expm1(df[f"{CASH_ASSET}_ret"])
                    df[f"{LEV_ASSET}_ret"] = np.log1p(np.clip(3.0 * r_q - 2.0 * r_s - 0.0088 / 252.0, -0.95, None))
                return df
        raise
