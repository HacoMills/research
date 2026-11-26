"""
跨资产趋势、买入持有与外汇利差组合
================================
主方案 D 在国内股指、国债和商品期货上运行趋势与买入持有策略，另配外汇利差。
三条策略按滞后一日的 EWMA 波动率倒数加权，组合目标波动率为 10%，杠杆上限为 1.5 倍。
主方案由五种组合的全区间回测比较选出，保留各候选与分段结果以供核对。

运行 (在 quant 根目录):
    python strategies/turtle/combo_bh.py
"""

import io
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # 同目录的 fx_carry

from backtest.__main__ import load_config                         # noqa: E402
from backtest.portfolio import Runner, combine, price_returns, vol_scale  # noqa: E402
from backtest.report import md_table                              # noqa: E402
from backtest.signals import parse_signal                         # noqa: E402
from data.paths import REPORTS_DIR                                # noqa: E402

CONFIG = "strategies/turtle/configs/cross_asset.toml"
TARGET_VOL, COM, MAX_LEV = 0.10, 250, 1.5
START = "2019-03-01"                       # 四类资产都有数据以后，各方案从同一日期开始估计权重
PERIODS = [("2019.3–2022.6", "2019-03", "2022-06"), ("2022.7–2026.9", "2022-07", "2026-09"), ("全部", "2019-03", "2026-09")]
PRIMARY = "D 趋势去汇率 + 买入持有 + 外汇利差"
REFERENCE = "E 趋势含汇率 + 买入持有 + 外汇利差"
TWO_SLEEVE = "B 趋势含汇率 + 买入持有去汇率"


def risk_parity(R: pd.DataFrame, com=COM, target=TARGET_VOL, cap=MAX_LEV):
    vol = R.ewm(com=com, min_periods=60).std()
    w = (1 / vol).div((1 / vol).sum(axis=1), axis=0).shift(1)
    c = (w * R).sum(axis=1)
    cv = c.ewm(com=com, min_periods=60).std() * math.sqrt(252)
    lev = (target / cv).clip(upper=cap).shift(1)
    return c * lev, w, lev


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    return {"夏普": r.mean() / r.std() * math.sqrt(252), "年化%": r.mean() * 252 * 100,
            "波动%": r.std() * math.sqrt(252) * 100, "最大回撤%": (eq / eq.cummax() - 1).min() * 100}


def main():
    cfg = load_config(CONFIG)
    cfg.setdefault("robustness", {})["enabled"] = False
    with redirect_stdout(io.StringIO()):                          # 数据加载日志太长, 不打印
        runner = Runner(cfg).load()
        if runner.failed:
            raise RuntimeError(f"以下品种缺少数据，无法比较完整的候选组合：{', '.join(runner.failed)}")
        pf = runner.run(parse_signal(cfg["strategy"]["signal"]), verbose=False)

    by_cls = {}
    for key, r in pf.results.items():
        by_cls.setdefault(r["_inst"].cls, {})[key] = r["daily_returns"]
    bh_cls = {cls: {s: price_returns(df) for s, df in d.items()} for cls, d in runner.prices.items()}

    all_cls = list(by_cls)
    no_fx = [c for c in all_cls if c != "汇率"]
    sleeves = {
        "趋势(含汇率)": vol_scale(combine(by_cls)[0], TARGET_VOL, 252)[0],
        "趋势(去汇率)": vol_scale(combine({c: by_cls[c] for c in no_fx})[0], TARGET_VOL, 252)[0],
        "买入持有(含汇率)": combine(bh_cls)[0],
        "买入持有(去汇率)": combine({c: bh_cls[c] for c in no_fx})[0],
        "外汇利差": load_carry(),
    }
    # A/B/C: 趋势 + 买入持有. B 是没有事后挑选的版本 (买入持有去掉汇率有事前理由: 没有风险溢价);
    # C/D 在看到历史表现后剔除了外汇趋势；E 保留外汇趋势，采用事先固定的规则。
    variants = {
        "A 全部含汇率": ["趋势(含汇率)", "买入持有(含汇率)"],
        TWO_SLEEVE: ["趋势(含汇率)", "买入持有(去汇率)"],
        "C 都去掉汇率 (事后挑选)": ["趋势(去汇率)", "买入持有(去汇率)"],
        PRIMARY: ["趋势(去汇率)", "买入持有(去汇率)", "外汇利差"],
        REFERENCE: ["趋势(含汇率)", "买入持有(去汇率)", "外汇利差"],
    }
    rows, wrows, combos = [], [], {}
    for label, names in variants.items():
        # 不能 dropna: 只有一边交易的日子 (国内节假日外汇照常交易) 会被整天删掉, 丢掉那天的收益
        R = pd.concat({n: sleeves[n] for n in names}, axis=1)
        R = R.loc[START:PERIODS[-1][2]].fillna(0.0)
        combo, w, lev = risk_parity(R)
        combos[label] = combo
        for pname, s, e in PERIODS:
            for n in names:
                x = R[n] if not n.startswith("买入持有") else to_target_vol(R[n])
                rows.append({"方案": label, "区间": pname, "": n, **stats(x.loc[s:e])})
            rows.append({"方案": label, "区间": pname, "": "组合", **stats(combo.loc[s:e])})
        wrows.append({"方案": label, **{f"{n} 资金权重": w[n].loc[START:].mean() for n in names},
                      "杠杆中位数": lev.loc[START:].median()})

    tab, wtab = pd.DataFrame(rows), pd.DataFrame(wrows)
    m = (1 + pd.concat(sleeves, axis=1).loc[START:PERIODS[-1][2]].fillna(0)).resample("ME").prod() - 1
    corr = m.corr().round(2).reset_index().rename(columns={"index": ""})
    pd.set_option("display.width", 220, "display.max_columns", 20)
    full = tab.loc[(tab["区间"] == "全部") & (tab[""] == "组合")].drop(columns=["区间", ""])
    full = full.sort_values("夏普", ascending=False).reset_index(drop=True)
    primary_row = full.index[full["方案"] == PRIMARY].item()
    result = full.loc[primary_row]
    primary_returns = combos[PRIMARY].dropna()
    period_table = tab.loc[(tab["方案"] == PRIMARY) & (tab[""] == "组合")].drop(columns=["方案", ""])
    print(f"主方案 {PRIMARY}，全区间夏普 {result['夏普']:.2f}")
    print(full.round(2).to_string(index=False))
    print(period_table.round(2).to_string(index=False))

    fig_path = plot_combos({k: combos[k] for k in (PRIMARY, REFERENCE, TWO_SLEEVE)})

    out = REPORTS_DIR / "turtle" / "combo_bh_report.md"
    returns_path = out.with_name("combo_bh_returns.csv")
    primary_returns.to_csv(returns_path, header=["portfolio_d_daily_return"], index_label="date")
    L = ["# 跨资产趋势、买入持有与外汇利差组合", "",
         f"主方案 **D** 的全区间回测夏普为 **{result['夏普']:.2f}**，年化收益 **{result['年化%']:.2f}%**，"
         f"年化波动 **{result['波动%']:.2f}%**，最大回撤 **{abs(result['最大回撤%']):.2f}%**。", "",
         f"- 趋势策略采用 `{cfg['strategy']['signal']}`。趋势与买入持有均覆盖国内股指、国债及商品期货，"
         "外汇敞口由独立的[外汇利差策略](../../strategies/turtle/fx_carry.py)提供。",
         f"- 三条策略按前一日估计的 EWMA 波动率倒数加权（质心 {COM} 个交易日）。"
         f"组合按滞后一日的波动率估计调整杠杆，目标年化波动率 {TARGET_VOL:.0%}，杠杆上限 {MAX_LEV} 倍。",
         f"- 自 {START} 开始预热。主方案首个有效日收益在 {primary_returns.index[0]:%Y-%m-%d}，截至 "
         f"{primary_returns.index[-1]:%Y-%m-%d} 共 {len(primary_returns):,} 个日收益观测。各候选按所含市场的"
         "交易日期并集计算，休市市场当日收益记零，年化收益按日均收益乘以 252 计算。",
         "- 趋势策略计入手续费和滑点，外汇利差策略按持仓权重变动收取单边 1 个基点。买入持有按价格收益计算，组合层未另扣再平衡和融资成本。",
         "- 去除外汇趋势是在观察历史数据后作出的选择，"
         f"D 的全区间夏普在 {len(full)} 个候选中排第 {primary_row + 1}。E 保留外汇趋势，作为规则事先固定的对照。",
         f"- 运行组合脚本后，主方案日收益保存在 `reports/turtle/{returns_path.name}`，"
         "字段 `portfolio_d_daily_return` 以小数表示日收益率。",
         "", "## 五种组合的全区间回测", "", *md_table(full, bold_row=primary_row),
         "", "## 主方案的分期表现", "", *md_table(period_table), "",
         f"![净值、回撤、滚动夏普](../../figures/turtle/{fig_path.name})", "",
         "## 月度相关性", "", *md_table(corr), "",
         "## 资金权重 (平均) 与杠杆", "", *md_table(wtab), "",
         "## 各方案表现", "", *md_table(tab)]
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"\n报告: {out}\n图:   {fig_path}\n日收益: {returns_path}")


def load_carry() -> pd.Series:
    """外汇利差策略的日收益 (已缩放到 10% 波动). 没有就先跑一遍 fx_carry.py."""
    path = REPORTS_DIR / "turtle" / "fx_carry_returns.csv"
    if not path.exists():
        import fx_carry
        fx_carry.main()
    return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]


def to_target_vol(r: pd.Series) -> pd.Series:
    """买入持有本身波动较低, 单独展示时也缩放到目标波动, 方便和趋势比较 (只用过去的波动)."""
    vol = r.ewm(com=COM, min_periods=60).std() * math.sqrt(252)
    return r * (TARGET_VOL / vol).clip(upper=3).shift(1)


def plot_combos(combos: dict) -> Path:
    """三联图: 净值 / 回撤 / 滚动一年夏普. 每条线的标签里带全区间夏普和最大回撤."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from backtest.analytics import C_BENCH, C_GRID, C_PORT, C_SURFACE, C_TEXT, C_TEXT2, _style
    from data.paths import FIGURES_DIR

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = [C_PORT, C_BENCH, "#1baf7a"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.2, 1.2]})
    fig.patch.set_facecolor(C_SURFACE)
    ax_eq, ax_dd, ax_sh = axes
    for (label, r), color in zip(combos.items(), colors):
        r = r.loc[PERIODS[-1][1]:PERIODS[-1][2]].dropna()        # 与表格 "全部" 同一区间
        eq = (1 + r).cumprod()
        dd = (eq / eq.cummax() - 1) * 100
        s = stats(r)
        short = label.split(" ", 1)[0]
        name = f"{label}  夏普 {s['夏普']:.2f} · 最大回撤 {s['最大回撤%']:.1f}%"
        ax_eq.plot(eq, color=color, lw=2, label=name)
        ax_eq.annotate(short, (eq.index[-1], eq.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                       va="center", fontsize=9, color=C_TEXT)           # 直接标签, 文字用正文色
        ax_dd.plot(dd, color=color, lw=1.6)
        roll = r.rolling(252).mean() / r.rolling(252).std() * math.sqrt(252)
        ax_sh.plot(roll, color=color, lw=1.6)
    ax_eq.set_ylabel("净值 (起点 = 1)", color=C_TEXT2)
    ax_eq.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=C_TEXT)
    ax_eq.set_title(f"主方案 D 与对照组合  {PERIODS[-1][1]} ~ {PERIODS[-1][2]} · 滚动风险平价 · 目标波动 {TARGET_VOL:.0%}",
                    loc="left", fontsize=11, color=C_TEXT)
    ax_dd.set_ylabel("回撤 %", color=C_TEXT2)
    ax_sh.axhline(0, color=C_GRID, lw=1)
    ax_sh.set_ylabel("滚动一年夏普", color=C_TEXT2)
    for ax in axes:
        _style(ax)
        ax.grid(axis="y", color=C_GRID, lw=0.6)
    fig.tight_layout()
    out = FIGURES_DIR / "turtle"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "combo_bh.png"
    fig.savefig(path, dpi=140, facecolor=C_SURFACE)
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
