# Alpha Strategy Backtest Framework (`alpha-strategy`)

一个轻量、模块化、零未来函数（Zero Look-Ahead Bias）的多策略量化回测与对比仓库。每个策略放在 `strategies/` 下的独立文件中，方便持续新增策略并统一对比长期收益、夏普比率、回撤与年度表现。

目前已内置两个策略：
1. **`Laddered Dip & ATH-Exit`**：`QQQ` 阶梯抄底 + 新高突破 MACD 死叉止盈策略
2. **`QQQ Buy & Hold`**：`100% QQQ` 买入并持有基准策略

闲置现金仓位自动配置于 **`SGOV`**（0–3 个月美国国债 ETF，使用 Yahoo Finance 分红复权总收益价格，自动计入每月国债利息收益；2020-05-26 `SGOV` 上市前自动用同类型 1–3 月国债 ETF `BIL` 等比拼接）。

---

## 目录结构（每个策略独立一个文件）

```text
alpha-strategy/
├── config.py                     # 全局参数配置（标的、手续费、抄底阶梯阈值、止盈参数）
├── data.py                       # 行情下载（Yahoo 分红复权 + Nasdaq 备用）、MACD 计算与本地缓存
├── backtest.py                   # 主回测入口：多策略绩效表、逐年收益表、交易日志、自动画图
├── strategies/
│   ├── __init__.py               # 策略注册表 STRATEGY_REGISTRY（新增策略在此注册即可自动对比）
│   ├── laddered_dip.py           # 策略 1（独立文件）：阶梯抄底 + ATH+5% & MACD 死叉止盈
│   └── buy_and_hold.py           # 策略 2（独立文件）：100% QQQ Buy & Hold 基准
├── requirements.txt              # Python 依赖（仅需 numpy / pandas / matplotlib / yfinance / requests）
├── data/cache/                   # 本地行情缓存目录（首次运行后秒开）
└── results/                      # 自动生成的对比图输出目录
    ├── ladder_position_vs_qqq.png
    └── equity_comparison.png
```

---

## 快速开始（How to Run）

### 1. 创建虚拟环境并安装依赖

```bash
cd /Users/winnietan/Desktop/investment/alpha-strategy

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(或者如果你使用 `uv`：`uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt`)*

### 2. 运行默认回测（2018-01-01 至今）

```bash
python backtest.py
```
运行后终端会自动输出：
1. **整体回测指标对比表**（总收益、年化收益、年化波动率、Sharpe、Sortino、最大回撤、日均换手率、`QQQ` 平均仓位）
2. **逐年（Year-by-Year）收益与平均仓位对比表**
3. 自动保存两张高清图表到 `results/`：
   * `results/ladder_position_vs_qqq.png`：`QQQ` 价格/历史最高点 + 策略净值 + 买卖触发点（▲/▼）+ 每日 `QQQ` 仓位阶梯图
   * `results/equity_comparison.png`：策略净值曲线与水下回撤（Underwater Drawdown）对比图

### 3. 常用命令行参数

```bash
# 查看每一次阶梯加仓与高位止盈的具体触发日期和仓位明细
python backtest.py --show-trades

# 自定义回测起止时间（例如只测 2025-2026 样本外区间，并打印每笔交易）
python backtest.py --start 2025-01-01 --show-trades

# 指定回测区间（例如 2020-01-01 到 2024-12-31）
python backtest.py --start 2020-01-01 --end 2024-12-31

# 强制从 Yahoo Finance 重新拉取最新行情更新本地缓存
python backtest.py --refresh-data

# 离线冒烟测试（无网络环境下用随机合成 GBM 数据验证代码流水线）
python backtest.py --synthetic
```

---

## 策略规则说明

### 1. `strategies/laddered_dip.py` — 阶梯抄底 & 新高 MACD 止盈
* **无未来函数对齐规则：** 第 `t` 日收盘后根据当日收盘价与 MACD 决定目标仓位 `[w_QQQ, w_SGOV]`，作用于第 `t + 1` 日的收益率，每次调仓扣除单边 `2 bps`（`FEE = 0.0002`）交易成本。
* **五档抄底加仓阶梯**（按距离本轮下跌前历史最高点 `prior_ath` 的回撤计算，每轮下跌每档仅触发一次）：
  * 回撤 $\ge 5\%$：买入 `+15% QQQ`（累计 `15%`）
  * 回撤 $\ge 10\%$：买入 `+20% QQQ`（累计 `35%`）
  * 回撤 $\ge 15\%$：买入 `+20% QQQ`（累计 `55%`）
  * 回撤 $\ge 20\%$：买入 `+25% QQQ`（累计 `80%`）
  * 回撤 $\ge 30\%$：**All-in**（满仓 `100% QQQ`）
  * 其余未买入仓位 `1 - w_QQQ` 全部持有 `SGOV` 赚取国债无风险收益。
* **高位突破 + MACD 死叉止盈规则**：
  * 当 `QQQ` 反弹突破前高 **`+5%` 利润垫**（`price >= 1.05 * prior_ath`）、处于最新历史高点附近（`price >= 0.95 * running_ath`），且出现 **日线 MACD 柱状图死叉**（从 `> 0` 跌破至 `<= 0`）时，减仓 **`-50% QQQ`** 转入 `SGOV`。
  * 若减仓后仍有剩余仓位且 `QQQ` 继续创新高涨超上次止盈高点 `+4%`，止盈信号自动重新激活；一旦从最新历史高点再次回撤 $\ge 5\%$，开启新一轮抄底周期。

### 2. `strategies/buy_and_hold.py` — `QQQ Buy & Hold`
* 全程 `100%` 持有 `QQQ`（分红复权总收益），作为市场基准。

---

## 如何修改参数或新增你自己的策略

* **调整阶梯比例或止盈阈值：** 直接修改 `config.py` 中的 `BUY_RUNGS`、`ALL_IN_DD`、`PROFIT_BUFFER`、`SELL_STEP`。
* **新增更多策略进行横向对比（只需两步）：**
  1. 在 `strategies/` 下新建独立策略文件（例如 `strategies/ma_trend.py`），实现统一签名的权重函数：
     ```python
     import numpy as np
     import pandas as pd

     def ma_trend_weights(full_df: pd.DataFrame, pre_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
         # 返回 shape 为 (len(eval_df), 2) 的每日目标权重 [w_QQQ, w_SGOV]
         ...
     ```
  2. 在 `strategies/__init__.py` 的 `STRATEGY_REGISTRY` 字典中加入一行注册，运行 `python backtest.py` 即可自动将新策略纳入绩效汇总表、逐年收益表及 `results/equity_comparison.png` 净值与回撤对比图。
