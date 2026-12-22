# 118　把三条工艺的开工决定分开，能解释多少产量变化

[企业问题](../scripts/lc_evidence/plant_decision.py) · [六阶解](../scripts/lc_evidence/plant_jet.py) · [逐式复核](../scripts/lc_evidence/plant_audit.py) · [厂线与合同](validation/lc_evidence_structural_p_20261223.json) · [同窗比较](validation/lc_evidence_policy_calendar_p_20261223.json) · [共同开工参照](validation/lc_evidence_policy_calendar_m_20261223.json)

**分工艺开工会影响产量构成，对总量和价格关系的影响很小。** 主要缺口在两种矿源路线相对产量的变动幅度。同一批需求、材料、建设品和保证金冲击下，单独优化开工仍不能产生实测的工艺分化。

## 企业怎么选

每条线在上期已启用规模的基础上选择本月开工，再在自营与受托专用能力上分别安排加工强度。三条线有各自的调整支出、当期边际节约及下期调整支出的期望值，分别满足跨月开工条件。自营端共同的边际成本使可替代生产保持一致，委外端按指定工艺份额占用能力，材料结算与加工费进入不同主体账目。产能价值计入三条线扩大能力所节约的成本。委外比例在本节给定。

按 $j$ 表示工艺，$A_j$ 是折算的启用能力，$Q_j/A_j$ 包含每单位启用能力的产出及稳定的换算权重。用 $m,c$ 分别表示云母和锂辉石。

$$
\Delta\log(Q_m/Q_c)=\Delta\log(A_m/A_c)
+\Delta\log[(Q_m/A_m)/(Q_c/A_c)] .
$$

左边的标准差与右边两项各自的标准差不能直接相加。以左边的标准差和现货涨跌的标准差作共同分母，两项与现货涨跌的协方差贡献可以相加。下面取[第 110 节](110_lc_marginal_timing.md)同一段 27 次变动，在主批 32 条历史内各自去均值。实测左边标准差为 **0.17305**。

|设计|相对产量标准差|启用能力项标准差|加工强度项标准差|开工对相对产量与现货涨跌相关的贡献|强度贡献|
|---|---:|---:|---:|---:|---:|
|same_all|.000363|.000047|.000329|+.029|+.283|
|214_all|.001404|.000047|.001361|+.008|+.291|
|124_all|.000951|.000047|.000983|+.011|−.185|
|214_rock|.001598|.000079|.001538|−.001|+.225|
|124_rock|.000982|.000079|.001030|−.002|−.167|
|214_buffer|.001401|.000396|.001213|+.096|+.770|
|214_reverse|.002813|.000478|.002471|−.047|+.011|

这是合成冲击规模下的水平比较。[第 133 节](133_lc_joint_distance.md)另外比较除以价格波动后的相对量，并将实测窗口与模拟缩到同一长度。[第 135 节](135_lc_availability_mix.md)检验独立的设备可用性变化能否弥补差距。

## 对总量和期现的影响

从 2024 年 6 月到 2025 年 8 月取 15 次共同变化。以 `214_buffer` 为例，保持相同的 32 条冲击历史，共同开工改为分开工后，现货涨跌与总产量变化的相关从 +.429 到 +.433，与在厂库存变化的相关从 −.773 到 −.770，与当月对数升贴水的相关从 −.366 到 −.373。最后一个方向仍与实测 +.654 相反。7 组都没有同时达到[第 112 节](112_lc_queued_release.md)的四个方向，第二批也一样。分开决定开工无法替代订单到达和需求兑现的时间差。

每组从锚检查 16 个实现，再走 32 和 8 条各 69 个月的历史，种子 202612205301 与 202612230103。7 组共 19,432 个决策点，各自用冻结政策重算 16 个后继。原始残差最大 $1.631\times10^{-10}$ 以内，结算差低于 $6.33\times10^{-18}$，最小余量超过 .00128。保留原容差及第 0、34、68 月的两期展开。这只覆盖有限样本和当前内点分支。

## 复算

需要实测资料与原参照政策归档。下列命令写入新目录。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = "$base/排产时点_20261220"
$d = "$base/供需与库存_20261222"
$n = "$base/夜间推进_20261223"
$run = "$n/复算_$([Guid]::NewGuid())"
foreach ($k in @('same_all','214_all','124_all','214_rock','124_rock','214_buffer','214_reverse')) {
  python -B -X utf8 -W error -m scripts.lc_evidence.plant_jet --name $k --out "$run/各线决策/$k" --order 6
  python -B -X utf8 -W error -m scripts.lc_evidence.plant_audit --name $k --root "$run/各线决策" --out "$run/各线冻结/$k"
}
python -B -X utf8 -W error -m scripts.lc_evidence.structural_check --kind p --base "$base" --e "$e" --d "$d" --root "$run" --out "$run/合同"
python -B -X utf8 -W error -m scripts.lc_evidence.policy_calendar --group p --root "$run" --out "$run/同窗"
python -B -X utf8 -W error -m scripts.lc_evidence.policy_calendar --group m --root "$n" --out "$run/共同开工"
python -B -X utf8 -W error -m unittest tests.test_lc_independent_plants tests.test_lc_calendar_evidence -q
```
