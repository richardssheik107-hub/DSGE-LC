# 54–55　从企业什么时候决定生产，到月报什么时候能看见

[上一步](52_lc_production_20261220.md) · [公告时点](48a_lc_plan_vintages.md) · [企业订单](48e_lc_firm_orders.md) · [价格与排产联合检验](54_lc_joint_windows.md) · [产能对照](54e_lc_line_aligned.md)

本轮分开检查三个容易混淆的问题。三个统计窗口的调查对象与信息时点有差别，不能把各项通过数量串成一轮筛选。

|问题|实际比较|可以保留的结论|
|---|---|---|
|开工能否解释价量同向|锂辉石、锂云母、盐湖合计的 27 次变化。用[同范围产能](54c_lc_line_denominator.md)与利用率逐月对齐|288 组中 146 组两项符号同向。其中 8 组可同时匹配产能与利用率相对波动，但利用率对同期价量相关的贡献至多 0.242，调查下界约 0.486。|
|企业计划能否解释预告后的变化|全国 28 个月的当月价量、上月价格和当月产量、同期价格和预告，以及上月价格和实绩超预告量的协动|前三项对齐后，[独立复核](54d_lc_moment_review.md)给出的第四项上限为 0.02411，实测 0.25983。放宽了同期冲击相关性并允许不同设计混合。该上限针对线性模型矩，有限路径可能超过。|
|仓库里的货能否立即卖出|[订单、发货、验收和质押](55c_lc_title_flow.md)分开核实|已发未验的货可能留在账上。厂内已售未提的货也不能重复销售。金额和吨数不可直接换算。|

## 两次交叉检查

1. 把真实预告投影到满足企业信息约束的集合。[有限样本复算](55a_lc_announcement_gap.md)显示，只有 18 个同基数月份时，某些设计产生同等或更大偏离的频率并不低。不能据此认定企业没有理性利用订单。
2. 若直接把公开预告当成内部计划，再要求每个月的量都落在刊载精度内，[离散创新检验](55b_lc_discrete_signal.md)发现，即使放松为任意八个取值，18 期同基数实物量仍至少缺少 0.263 个百分对数点的容许半宽。该界限针对无其他观测误差的一阶规则。

## 对下一步实验的约束

内部初排、月内改排、对外预告、实际产出分别保留。检验改排时要用事先可见的信息，按同一套冲击核对当期与下期最优条件。调查率先与产量同口径核对，再判断模型中已开产线、线内负荷与能力上限能分别识别多少。厂库存量另走货权与交付月份的核验。这里没有改正式方程、样本或参数。

## 复核

前置资料和样本窗口的生成见[联合检验](54_lc_joint_windows.md)。以下命令读取已归档的授权数据与同一份冲击序列，另存新目录。只运行最后一行可复核公开材料。

```powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = Join-Path $base '排产时点_20261220'
$r = Join-Path $e ('复核_' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -X utf8 -W error -m scripts.lc_evidence.announcement_gap --base "$base" --panel "$e/预告量核对/核验" --out "$r/公告差距"
python -B -X utf8 -W error -m scripts.lc_evidence.announcement_sample --base "$base" --panel "$e/预告量核对/核验" --source "$e/建设安排" --archive "$e/样本窗口B" --out "$r/公告抽样"
python -B -X utf8 -W error -m scripts.lc_evidence.discrete_signal --base "$base" --panel "$e/预告量核对/核验" --out "$r/创新支撑"
python -B -X utf8 -m unittest tests.test_lc_operating_moments tests.test_lc_line_denominator tests.test_lc_moment_review tests.test_lc_line_aligned tests.test_lc_announcement_gap tests.test_lc_discrete_signal tests.test_lc_title_flow -q
```
