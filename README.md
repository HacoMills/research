<a id="quant-research"></a>

# 回测夏普 1.35 · 跨资产三策略组合 D

**中文** | [English](#english)

**2019.03–2026.09** · 算术年化收益 **10.77%** · 年化波动率 **7.96%** · 最大回撤 **6.03%**

组合 D 在 21 个国内股指、国债和商品期货品种上运行趋势跟踪和买入持有，另以 5 个货币对构建外汇利差策略。三条策略按前一日估计的波动率倒数加权。

D 的全样本回测夏普在五种配置中最高。根据历史表现剔除趋势策略中的外汇后，夏普由事前对照组合 E 的 1.22 升至 D 的 1.35。[五种配置的回测对照](reports/turtle/combo_bh_report.md)

---

## 主要结果

### 趋势跟踪、买入持有与外汇利差组合

![组合净值、回撤与滚动夏普](figures/turtle/combo_bh.png)

| 2019.03–2026.09 | 夏普比率 | 算术年化收益 | 年化波动率 | 最大回撤 |
|---|---:|---:|---:|---:|
| **D · 三策略组合** | **1.35** | **10.77%** | **7.96%** | **−6.03%** |
| 趋势跟踪（仅期货，60 日入场 / 20 日出场） | 0.85 | 8.25% | 9.67% | −9.60% |
| 买入持有（仅期货，单独展示时以 10% 为波动率目标） | 0.83 | 8.33% | 10.01% | −13.11% |
| 外汇利差 | 0.53 | 5.22% | 9.87% | −12.00% |
| E · 事前设定的对照组合（趋势策略也交易外汇） | 1.22 | 9.85% | 8.09% | −6.19% |

- **组合规则**　每日按前一日估计的波动率倒数分配资金。波动率使用指数加权估计（质心 250 个交易日），组合目标波动率为 10%，组合层杠杆上限为 1.5 倍。
- **分散效果**　D 的三组月度收益相关系数分别为 0.02（趋势与买入持有）、0.03（趋势与外汇利差）和 −0.41（买入持有与外汇利差）。
- **分段表现**　D 的夏普比率在 2019.03–2022.06 为 1.76，在 2022.07–2026.09 为 1.03。两个子区间均参与了版本比较。[五个版本的完整回测](reports/turtle/combo_bh_report.md)

回测从 2019 年 3 月 1 日开始估计波动率。D 的首个有效日收益为 2019 年 5 月 24 日，末日为 2026 年 9 月 30 日，共 1,918 条日收益。年化收益按日均收益乘以 252 计算。夏普比率按日均收益除以日收益标准差，再乘以 √252 计算，无风险利率取零。

### 单一趋势策略

趋势研究用 Python 复现并扩展 Moskowitz、Ooi 与 Pedersen（2012）的时间序列动量方法。

回测区间 2015-07 ~ 2026-09，日线，唐奇安通道 60/20，组合按类别两层等权并缩放到 10% 年化波动。

![策略净值与回撤](figures/turtle/cross_asset_portfolio.png)

| | 年化收益 | 年化波动 | 夏普 | 最大回撤 | Calmar |
|---|---:|---:|---:|---:|---:|
| **趋势策略组合** | **+5.9%** | 10.0% | **0.62** | **-13.3%** | 0.44 |
| 同品种等权买入持有 | +4.3% | 6.4% | 0.68 | -9.4% | 0.45 |

| 资产类别 | 夏普 | 最大回撤 |
|---|---:|---:|
| 国债 | 0.73 | -13.4% |
| 商品 | 0.53 | -7.5% |
| 股指 | 0.31 | -12.5% |
| 外汇 | -0.18 | -15.0% |

- **α 显著**：相对买入持有的 CAPM α 为月均 0.51%（Newey-West t = 2.39），β ≈ 0
- **危机中赚钱**：对基准收益平方项回归 t = 3.50（TSMOM 的 "smile"）；2020 年疫情 +11%、2022 年加息 +12%，同期买入持有分别 -9%、-5%
- **分散化**：跨类别品种两两相关性平均 0.02
- **统计显著性**：20 天分块自助法，夏普 95% 置信区间 [0.04, 1.20]

### 单一趋势策略与沪深 300 的配置效果

![沪深300 与策略组合](figures/turtle/cross_asset_mix_csi300.png)

| 组合 | 年化收益 | 夏普 | 最大回撤 |
|---|---:|---:|---:|
| 沪深300 100% | +0.5% | 0.13 | -45.6% |
| 沪深300 80% + 策略 20% | +2.0% | 0.20 | -35.7% |
| 沪深300 70% + 策略 30% | +2.6% | 0.25 | -30.7% |
| 沪深300 50% + 策略 50% | +3.8% | 0.39 | -20.3% |

策略与沪深300 月度相关性 -0.01。加入策略后夏普上升、最大回撤减半，这是趋势策略的主要价值。（沪深300 为价格指数，未含约 2%/年的分红。）

### 稳定性检验

![参数网格](figures/turtle/cross_asset_grid.png)

- **过拟合识别**：样本内（2015–2021）最优参数 60/10 夏普 0.73，到样本外（2022–）只剩 0.30；入场 150 天、出场 30–50 天的组合在样本内外都排在前列，出场窗口越短样本外衰减越多
- **成本修正**：统一按 3 个基点计滑点会把国债期货成本高估约十倍；改为按最小变动价位计算后，组合夏普从 0.50 升至 0.62，滑点放大 4 倍夏普仍有 0.48
- **信号对比**：唐奇安、TSMOM、均线交叉夏普都在 0.5–0.7，相互相关 0.5–0.7；多周期混合样本外夏普 0.70
- **过滤器**：GARCH 和 VIX 过滤都略微提高夏普，但二者逻辑相反，更可能是噪音，未纳入正式策略
- **外汇失效**：2000–2014 年外汇趋势组合夏普 0.62，2015 年后接近 0；方差比显示非人民币货币对转为均值回复

---

## 回测框架

```
backtest/
├── markets.py      第 1 层 数据接口: "市场:代码" → K线; 各市场交易规则 (手续费、按最小变动价位的滑点、合约乘数、涨跌停)
├── signals.py      第 2 层 信号: donchian / tsmom / ma / 多周期混合, 字符串切换; 可加载自定义信号
├── filters.py      第 3 层 过滤: GARCH (滚动估计) / VIX (中国 QVIX、美国 VIX 滞后一天)
├── engine.py       执行: 1% 风险 / ATR 定仓位、止损跳空、滑点、逐根盯市
├── portfolio.py    第 4 层 组合: 跨资产 / 跨周期, 两层等权, 事前波动率目标化
├── robustness.py   第 5 层 稳定性: 信号 / 过滤器对比、参数网格、样本内外、分块自助法、成本敏感性
├── overlay.py      与沪深300 组合分析
└── report.py       第 6 层 报告: Markdown + 图表
```

**处理过的偏差**

- 期货连续合约：用前一天收盘的持仓量决定换月；信号用复权价，手数、手续费、盈亏用当时真实价格
- 股票：后复权（未来分红不改写历史）
- GARCH 滚动重估、VIX 按时区对齐、目标波动率用前一天的估计 —— 均通过截断测试验证无前视
- 权益逐根盯市（只在平仓时记账会把 BTC 4h 策略的回撤从 24% 低估成 12%）

**运行**

在仓库根目录执行。第一条 Python 命令生成五个版本的回测报告和组合对照图，并把默认组合 D 的日收益写入本地 `reports/turtle/combo_bh_returns.csv`。后两条命令用于单独研究趋势信号。

```bash
pip install -r requirements.txt
python strategies/turtle/combo_bh.py
python -m backtest strategies/turtle/configs/cross_asset.toml
python -m backtest strategies/turtle/configs/cross_asset.toml --signal tsmom:252 --filter vix:low,80
```

新策略只需写一个信号类和一份配置文件，见 [`backtest/README.md`](backtest/README.md) 和 [`strategies/_template/`](strategies/_template/)。

数据来源：新浪期货单月合约、东方财富外汇（AKShare）、OECD 三个月利率、CSMAR（A股，因版权不随仓库提供）、OKX（加密货币）、FRED（VIX）。

---

## 目录

| 路径 | 内容 |
|---|---|
| `backtest/` | 分层回测框架 |
| `data/` | 取数、缓存、复权 |
| `strategies/turtle/` | 三策略组合回测、趋势策略配置、信号与看盘工具 |
| `strategies/_template/` | 新策略模板 |
| `strategies/15min_garch/` | BTC 15 分钟 GARCH + XGBoost 方向预测（结论：方向 alpha 不成立） |
| `strategies/ff3/` | A股 Fama-French 三因子 |
| `reports/`, `figures/` | 回测报告和图表 |

## 局限

- 国内期货数据只有 2018 年以后（新浪保留的到期合约），样本约 8 年
- 外汇利差策略计入汇率变动、应计利差和调仓成本。外汇趋势及买入持有对照只计现货价格变动。
- 各品种独立本金，未模拟共用保证金账户；未计期货换月成本和加密货币资金费率
- 策略参数和品种池的选择本身存在一定的事后选择

---
---

<a id="english"></a>

<a id="quant-research-english"></a>

# Backtest Sharpe 1.35 · Cross-asset portfolio D

[中文](#quant-research) | **English**

**Mar 2019–Sep 2026** · Annualized arithmetic return **10.77%** · Annualized volatility **7.96%** · Maximum drawdown **6.03%**

Portfolio D combines trend following and buy-and-hold across 21 Chinese equity-index, government-bond and commodity futures instruments with a separate carry strategy across five currency pairs. Each strategy is weighted by the inverse of its volatility estimated through the previous trading day.

D ranked first by full-sample Sharpe among five configurations. Removing FX from trend following after reviewing historical performance raised the backtest Sharpe from 1.22 for the pre-specified portfolio E to 1.35 for D. [Compare the five backtests](reports/turtle/combo_bh_report.md)

---

## Key Results

### Trend following, buy-and-hold and FX carry

![Portfolio equity, drawdown and rolling Sharpe](figures/turtle/combo_bh.png)

| March 2019 – September 2026 | Sharpe | Ann. arithmetic return | Ann. volatility | Max drawdown |
|---|---:|---:|---:|---:|
| **D · Three-strategy portfolio** | **1.35** | **10.77%** | **7.96%** | **−6.03%** |
| Trend (futures only, 60-day entry / 20-day exit) | 0.85 | 8.25% | 9.67% | −9.60% |
| Buy-and-hold (futures only, 10% standalone volatility target) | 0.83 | 8.33% | 10.01% | −13.11% |
| FX carry | 0.53 | 5.22% | 9.87% | −12.00% |
| E · Pre-specified comparison portfolio (trend also trades FX) | 1.22 | 9.85% | 8.09% | −6.19% |

- **Allocation.** Daily weights are inversely proportional to each strategy’s volatility estimated through the prior day. The portfolio uses exponentially weighted estimates with a center of mass of 250 trading days, a 10% volatility target and a portfolio leverage cap of 1.5×.
- **Diversification.** Monthly return correlations were 0.02 for trend and buy-and-hold, 0.03 for trend and FX carry, and −0.41 for buy-and-hold and FX carry.
- **Subperiods.** D’s Sharpe was 1.76 in March 2019–June 2022 and 1.03 in July 2022–September 2026. Both periods contributed to the choice of variant. [Full comparison of all five variants](reports/turtle/combo_bh_report.md)

Volatility estimation starts on March 1, 2019. After the warm-up period, D has 1,918 daily return observations from May 24, 2019 through September 30, 2026. Arithmetic annualized return equals the mean daily return times 252. The Sharpe ratio divides mean daily return by its daily standard deviation and multiplies by √252, using a zero risk-free rate.

### Single trend strategy

The Python implementation replicates and extends the time-series momentum research of Moskowitz, Ooi and Pedersen (2012).

Backtest period Jul 2015 – Sep 2026, daily bars, Donchian channel 60/20. Instruments are equal-weighted within each asset class, classes are equal-weighted, and the portfolio is scaled to 10% annualized volatility.

![Strategy equity curve and drawdown](figures/turtle/cross_asset_portfolio.png)

| | Annual return | Volatility | Sharpe | Max drawdown | Calmar |
|---|---:|---:|---:|---:|---:|
| **Trend portfolio** | **+5.9%** | 10.0% | **0.62** | **-13.3%** | 0.44 |
| Equal-weight buy & hold (same instruments) | +4.3% | 6.4% | 0.68 | -9.4% | 0.45 |

| Asset class | Sharpe | Max drawdown |
|---|---:|---:|
| Government bonds | 0.73 | -13.4% |
| Commodities | 0.53 | -7.5% |
| Equity indices | 0.31 | -12.5% |
| FX | -0.18 | -15.0% |

- **Significant alpha**: CAPM alpha versus buy & hold of 0.51% per month (Newey-West t = 2.39), with beta ≈ 0
- **Crisis alpha**: the squared-market-return term is significant (t = 3.50), i.e. the TSMOM "smile"; +11% during the 2020 COVID shock and +12% during the 2022 rate-hike cycle, while buy & hold lost 9% and 5%
- **Diversification**: average pairwise correlation across asset classes is 0.02
- **Statistical significance**: block bootstrap (20-day blocks) 95% confidence interval for the Sharpe ratio is [0.04, 1.20]

### Combining the single trend strategy with the CSI 300

![CSI 300 combined with the strategy](figures/turtle/cross_asset_mix_csi300.png)

| Portfolio | Annual return | Sharpe | Max drawdown |
|---|---:|---:|---:|
| CSI 300 100% | +0.5% | 0.13 | -45.6% |
| CSI 300 80% + strategy 20% | +2.0% | 0.20 | -35.7% |
| CSI 300 70% + strategy 30% | +2.6% | 0.25 | -30.7% |
| CSI 300 50% + strategy 50% | +3.8% | 0.39 | -20.3% |

The monthly correlation between the strategy and the CSI 300 is -0.01. Adding the strategy raises the Sharpe ratio and cuts the maximum drawdown in half, which is the main value of a trend-following sleeve. (The CSI 300 here is the price index and excludes roughly 2% per year of dividends.)

### Robustness checks

![Parameter grid](figures/turtle/cross_asset_grid.png)

- **Overfitting detection**: the best in-sample (2015–2021) parameter set, 60/10, has a Sharpe of 0.73 in sample but only 0.30 out of sample (2022 onward). A 150-day entry with a 30–50-day exit ranks near the top both in and out of sample; the shorter the exit window, the larger the out-of-sample decay
- **Cost correction**: a flat 3 bp slippage assumption overstates bond-futures costs by roughly 10x. Modelling slippage in exchange tick sizes raises the portfolio Sharpe from 0.50 to 0.62, and the Sharpe is still 0.48 with slippage quadrupled
- **Signal comparison**: Donchian, TSMOM and moving-average crossover all have Sharpe ratios of 0.5–0.7 with mutual correlations of 0.5–0.7; a multi-speed blend has an out-of-sample Sharpe of 0.70
- **Filters**: GARCH and VIX filters both nudge the Sharpe up, but their logic points in opposite directions, so the improvement is more likely noise; neither is used in the final strategy
- **FX breakdown**: the FX trend portfolio had a Sharpe of 0.62 in 2000–2014 but close to zero after 2015; variance ratios show the non-CNH pairs turning mean-reverting

---

## Backtesting framework

```
backtest/
├── markets.py      Layer 1 data interface: "market:symbol" -> bars; per-market rules (fees, tick-size slippage, contract multipliers, price limits)
├── signals.py      Layer 2 signals: donchian / tsmom / ma / multi-speed blends, switched by a string; custom signals can be plugged in
├── filters.py      Layer 3 filters: GARCH (rolling re-estimation) / VIX (China QVIX, US VIX lagged one day)
├── engine.py       Execution: 1% risk / ATR position sizing, gap-aware stops, slippage, bar-by-bar mark-to-market
├── portfolio.py    Layer 4 portfolio: cross-asset / cross-timeframe, two-level equal weighting, ex-ante volatility targeting
├── robustness.py   Layer 5 robustness: signal / filter comparison, parameter grid, in- vs out-of-sample, block bootstrap, cost sensitivity
├── overlay.py      Combination analysis with the CSI 300
└── report.py       Layer 6 reporting: Markdown + charts
```

**Biases handled**

- Futures continuous contracts: rolls are decided with the previous close's open interest; signals use adjusted prices while lot sizes, fees and PnL use the actual contract prices at the time
- Equities: backward-adjusted prices, so future dividends never rewrite history
- Rolling GARCH re-estimation, time-zone alignment of the VIX, and volatility targeting based on the previous day's estimate are all verified free of look-ahead with truncation tests
- Bar-by-bar mark-to-market equity (booking PnL only at exit understated the drawdown of a BTC 4h strategy as 12% instead of 24%)

**Usage**

Run these commands from the repository root. The first Python command generates the five-variant report and comparison chart. It also writes daily returns for the default portfolio D to the local file `reports/turtle/combo_bh_returns.csv`. The next two run standalone trend experiments.

```bash
pip install -r requirements.txt
python strategies/turtle/combo_bh.py
python -m backtest strategies/turtle/configs/cross_asset.toml
python -m backtest strategies/turtle/configs/cross_asset.toml --signal tsmom:252 --filter vix:low,80
```

A new strategy only needs one signal class and one config file; see [`backtest/README.md`](backtest/README.md) and [`strategies/_template/`](strategies/_template/) (documentation in Chinese).

Data sources: Sina single-contract futures and Eastmoney FX (via AKShare), OECD three-month interest rates, CSMAR (A-shares; not included for licensing reasons), OKX (crypto), FRED (VIX).

---

## Repository layout

| Path | Contents |
|---|---|
| `backtest/` | Layered backtesting framework |
| `data/` | Data download, caching and price adjustment |
| `strategies/turtle/` | Three-strategy portfolio backtest, trend configs, trading signals and dashboard |
| `strategies/_template/` | Template for new strategies |
| `strategies/15min_garch/` | BTC 15-minute GARCH + XGBoost direction forecasting (conclusion: no directional alpha) |
| `strategies/ff3/` | Fama-French three-factor model on A-shares |
| `reports/`, `figures/` | Backtest reports and charts |

## Limitations

- Chinese futures data only starts in 2018 (the expired contracts Sina keeps), about 8 years of history
- The FX carry strategy includes spot returns, accrued interest differentials and turnover costs. The FX trend and buy-and-hold comparisons use spot price changes.
- Each instrument has its own capital; a shared margin account is not modelled, nor are futures roll costs or crypto funding rates
- The choice of parameters and instrument universe itself involves some degree of hindsight
