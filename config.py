"""Central configuration for QQQ Laddered Dip & ATH-Exit vs. Buy-and-Hold."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data" / "cache"
RESULTS_DIR = BASE_DIR / "results"
for _d in (CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- Universe ----------------
# QQQ  = Nasdaq-100 ETF (1x underlying signal & core growth asset)
# SGOV = 0-3 Month US Treasury Bill ETF (cash leg earning T-bill dividend yield)
# TQQQ = ProShares UltraPro QQQ (+3x daily leveraged Nasdaq-100 ETF)
# SQQQ = ProShares UltraPro Short QQQ (-3x daily inverse leveraged Nasdaq-100 ETF)
ASSETS = ["QQQ", "SGOV", "TQQQ", "SQQQ"]
RISK_ASSET = "QQQ"
CASH_ASSET = "SGOV"
LEV_ASSET = "TQQQ"
INV_ASSET = "SQQQ"
RISK_IDX = ASSETS.index(RISK_ASSET)
CASH_IDX = ASSETS.index(CASH_ASSET)
LEV_IDX = ASSETS.index(LEV_ASSET)
INV_IDX = ASSETS.index(INV_ASSET)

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

# Sell rule parameters (shared by Left-Side and Right-Side Ladder strategies)
PROFIT_BUFFER = 0.05              # Require >= +5% breakout above prior ATH before selling
NEAR_ATH_TOL = 0.95               # Must be within 5% of latest running ATH
SELL_STEP = 0.50                  # Reduce QQQ weight by -50% on bearish MACD crossover
REARM_GAIN = 0.04                 # Re-arm MACD sell if running ATH climbs >= +4% higher

# ---------------- Right-Side Rebound Ladder Parameters ----------------
RS_ENTRY_CEILING = 0.95           # Stop buying once price > 0.95 * P1 (also min 5% dip from P1)
RS_FIRST_REBOUND = 0.05           # First buy triggers at P2 + 0.05 * (P1 - P2)
RS_NEXT_REBOUND = 0.05            # Subsequent daily buys trigger every +0.05 * (P1 - P2) above last buy
RS_ADD_WEIGHT = 0.15              # Add +15% of total fund to QQQ per confirmed rebound step (max 1 add per day)
# Max cumulative QQQ weight budget by peak-to-trough drawdown (delta / P1):
RS_DD_CAPS = [
    (0.05, 0.40),  #  5% ~ 10% dip -> cap cumulative QQQ at 40%
    (0.10, 0.60),  # 10% ~ 15% dip -> cap cumulative QQQ at 60%
    (0.15, 0.80),  # 15% ~ 20% dip -> cap cumulative QQQ at 80%
    (0.20, 1.00),  # >= 20% dip    -> allow up to 100% QQQ
]

# ---------------- Leveraged (2x / 3x) QQQ 200d-SMA Parameters ----------------
LEV_MA_WINDOW = 200               # 200-trading-day Simple Moving Average computed on QQQ
LEV_WAIT_FIRST_CROSS = True       # True = start in SGOV cash and enter on first SMA crossover event
                                  # False = enter immediately on day 0 based on QQQ vs. 200d SMA regime
