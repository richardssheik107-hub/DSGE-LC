# 437　如何同时使用已公布的排产和上月升贴水

[核验约定](../references/lc_evidence_live_dated_signals_20261225.json) · [计算](../scripts/lc_evidence/live_dated_signals.py) · [汇总](validation/lc_evidence_live_dated_signals_20261225.json) · [测试](../tests/test_lc_live_dated_signals.py)

**保留企业原来的排产决策，只用公告调整不同历史的权重，六组模型的联合误差均低于零基准。** 增益主要来自产量。再加上月升贴水后，现货改善，其他三项在 22 个月主口径下均变差。

## 市场当时能看到什么

沿用[公告时点](396_lc_live_announced.md)和[第 436 节](436_lc_live_internal_plan.md)的六套父节点。2024 年 8 月至 2026 年 6 月的每一份排产预告都晚于上月第十个交易日。主窗口有 22 份公告严格早于当月第十个交易日，其余一份同日报价不计。22 份中有 19 份已进入生产月。实际产量、当期现货、CPI 和当月库存均不参与赋权。无标记 15 月使用事后质量标记，仅作敏感性检验。

设 $g$ 是同篇公告中的计划相对上月实绩的对数增幅，$b$ 是上月第十个交易日的 $\log(F_1/P)$。该合约在本月到期。历史 $i$ 的内生计划与基差为 $g_i=\log(N_i/Q_i)$、$b_i=\log(F_i/P_i)$。按两个信号的距离赋权

$$
w_i\propto\exp\left[-\frac12\left(\frac{g_i-g}{0.05}\right)^2-\frac12\left(\frac{b_i-b}{0.025}\right)^2\right].
$$

单信号只保留相应项，信号都不用时各历史等权。固定每个父节点下的原始条件概率，先算每项对数结果的条件均值，再按 $w_i$ 加总。另用 $\log(E_i Q'/Q_i)$ 代替 $g_i$。宽度按预设替换，未通过最终分数估计调查误差。

## 同一组 22 个月的相对均方根误差

四项为实际现货涨跌、原生产量、钢联厂库的对数变化与次月收盘价的对数升贴水。每项相对零变化或零升贴水归一，再将各项平方等权平均后开根。取值区间列出六组不同期限、父层和头寸下的最小值与最大值。后九个月之前已被研究过。

| 输入 | 四项联合 | 其中产量 | 剔除产量 | 后九个月剔除产量 |
|---|---:|---:|---:|---:|
| 只用公告 | 0.934–0.942 | 0.723–0.749 | 0.988–1.003 | 1.013–1.037 |
| 公告与上月升贴水 | 0.945–0.972 | 0.747–0.773 | 0.997–1.035 | 1.018–1.060 |
| 公告对应预期实产，另用上月升贴水 | 0.946–0.973 | 0.753–0.782 | 0.996–1.035 | 1.019–1.060 |

主宽度前两行六组逐个删去一个目标月后，四项联合分数均仍低于 1。用双信号把基差宽度从 0.025 缩到 0.01 或把收盘换成结算，个别分数超过 1。仅使用公告的四项误差也高于直接拿排产判断产量并将其余三项设为零的 0.910。见[更强的对照](440_lc_live_anchor_compare.md)。

双信号主口径中，有效父节点数 $1/\sum_i w_i^2$ 最少约 81。它只反映权重集中程度。即使每条历史都有正权，也可能没有一个共同状态能同时对应实际计划和上月升贴水。详见[观测范围](439_lc_live_parent_support.md)。这些历史比较没有改变政策或重估参数。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/双信号复查_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_dated_signals --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_dated_signals
~~~

[归档版本与复算说明](447a_lc_live_decision.md#release)列出数值版与公开版指纹。复算时请区分本机完整结果和发布摘要。
