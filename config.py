"""Central configuration for QQQ Laddered Dip & ATH-Exit vs. Buy-and-Hold."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data" / "cache"
RESULTS_DIR = BASE_DIR / "results"
for _d in (CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- Universe ----------------
# QQQ  = Nasdaq-100 ETF (risky growth asset)
# SGOV = 0-3 Month US Treasury Bill ETF (cash leg earning T-bill dividend yield)
ASSETS = ["QQQ", "SGOV"]
RISK_ASSET = "QQQ"
CASH_ASSET = "SGOV"
RISK_IDX = ASSETS.index(RISK_ASSET)
CASH_IDX = ASSETS.index(CASH_ASSET)

# ---------------- Date Range & Trading Costs ----------------
WARMUP_START = "2015-06-01"       # Pre-history so prior ATH & MACD are warmed up
DEFAULT_BACKTEST_START = "2018-01-01"
FEE = 0.0002                      # ~2 bps transaction cost per unit turnover

# ---------------- Laddered Dip & ATH-Exit Parameters ----------------
# Drawdown rungs from pre-dip All-Time High: (drawdown_threshold, added_qqq_weight)
BUY_RUNGS = [
    (0.05, 0.15),  # Drop >=  5% -> +15% QQQ (15% cumulative)
    (0.10, 0.20),  # Drop >= 10% -> +20% QQQ (35% cumulative)
    (0.15, 0.20),  # Drop >= 15% -> +20% QQQ (55% cumulative)
    (0.20, 0.25),  # Drop >= 20% -> +25% QQQ (80% cumulative)
]
ALL_IN_DD = 0.30                  # Drop >= 30% -> 100% QQQ (All-in)

# Sell rule parameters
PROFIT_BUFFER = 0.05              # Require >= +5% breakout above prior ATH before selling
NEAR_ATH_TOL = 0.95               # Must be within 5% of latest running ATH
SELL_STEP = 0.50                  # Reduce QQQ weight by -50% on bearish MACD crossover
REARM_GAIN = 0.04                 # Re-arm MACD sell if running ATH climbs >= +4% higher
