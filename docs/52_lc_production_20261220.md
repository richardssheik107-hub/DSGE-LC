# 52　建设安排会不会使产能变得过快

[前一轮](48j_lc_enterprise_20261220.md) · [开机与负荷](50a_lc_active_lines.md) · [月内改排](50b_lc_active_revision.md) · [调查率](50c_lc_line_observation.md) · [两期备货](51_lc_custody.md) · [实物账复核](51c_lc_custody_review.md) · [建设方程复核](52c_lc_line_review.md)

## 先说结果

- 允许企业决定开多少条线，96 组中有 15 组把当月价量方向转正，原定产量的贡献却仍为负。允许月内看到需求等消息后改排，576 组中有 87 组在当月和上月两种价格时点都与完工量、修订计划同向。
- 只看产量容易错过另一个问题。部分同向解让产能与利用率以很大的幅度反向变化。[调查数据](50c_lc_line_observation.md)不支持这样大的抵消。在已有建设队列上限制新开工量的月度调整后，288 组中有 30 组同时通过方向和两项波动范围检查。价格相对产量的波动仍偏小，提前排产也没有解释全部偏差。
- 提前两个月生产会增加在厂货物。[批次实物账](51_lc_custody.md)能守恒，但在固定局部分支下，不能让调查厂库全部落在模型可解释的范围内。调查范围、取数日期和客户货要另作核查。

这些结果来自独立求解的候选机制。保留原模型和参数，未启动历史估计。这里的 16 个分支是候选经济中需求、单位成本、建设成本和抵押四个符号的组合，不能拿旧的另一套冲击维度替代。本页比较局部响应及数量界，完整非线性政策须单独核验。

## 为什么增加一项新开工调整成本

每月新增开工为 $J_t$，原有项目按建设期和爬坡规则逐月转移。当企业难以在一个月内大幅改变施工安排时，追加的资源成本写为

$$
 V^J_t=\tfrac12 \psi (J_t-J_{t-1})^2,\qquad
 \psi = g\,\bar p_J/\bar J .
$$

稳态没有这项成本，边际项也是零。上期新开工已经在建设队列最后一个单元中，无需再建一个状态。生产商当期支出增加 $V^J_t$，建设决策残差增加 $\psi (J_t-J_{t-1})$，对应队列单元的包络残差减去同一项。下一期调整带来的收益经由包络进入决策。若再加一次未来边际收益，会改变企业激励。[独立展开](52c_lc_line_review.md)将递推式与三期后继分支逐项核对。

## 同时核对方向和波动

固定提前生产份额 0.25。需求当月到达或分三月到达，开机弹性为 0.25、0.5、0.75，开机提前 0 或 1 个月，开机摩擦为 1 或 4。上期定量不改、仅收到需求消息时改排、收到三项实物消息时改排分开求解，改排的两项费用曲率相等。每档 72 组，所有结果均保留。数值上重新求解每组风险头寸和局部决策，种子 202612205201，每组 512 条 69 月路径用于辅助检查。报告的协动积分采用完整符号核。

1. 2022 年 12 月到 2025 年 3 月，共 28 个相邻变化。要求当月价格及上月价格分别与当月完工变化、修订计划相对上月实绩的变化同向。这里用经 CPI 调整的现货均价。无月内调整时使用原定量。
2. 2023 年 1 月到 2025 年 9 月的 33 个水平形成 32 次变化。暂按调查率等于 $Q/K$ 检验。以产量对数变化的标准差为单位，允许调查率四舍五入半个百分点后，反推产能的相对标准差在 0.192 至 0.427，利用率在 0.930 至 1.124。两个边际范围分别成立，不保证有同一组未舍入数同时实现。调查率分母若另有定义，这个条件也要重做。

|强度 $g$|有效产能相对波动范围|方向均同向|产能落在范围内|方向及两项波动均满足|
|---:|---:|---:|---:|---:|
|0|1.041–2.675|19|0|0|
|0.25|0.366–0.904|27|9|2|
|1|0.201–0.475|28|68|26|
|4|0.093–0.211|28|3|2|

每档正成本相对对应的零成本组，72 对中全部降低了有效产能相对波动。最强档反而常低于边际范围。将成本归零后，72 组与原始开机或改排实验的全部 69 期、21 项记录及 4 个创新的最大差为 $1.74\times10^{-18}$。这项比较核对的是改动是否被正确隔离。

## 还差什么

28 月窗口中，价格变化的标准差与产量变化标准差之比为 1.319，288 组中的最大值约 1.073。上月价格与执行偏差的标准化协动，模型最大 0.00179，历史约 0.195。仅把方向转正远不足以说明现实。第 114 组用于单独检查高阶数值解，参数位于开机调整和弹性网格的上端，建设成本强度为 1，没有月内消息修订。它的当月相关为 0.148，原计划贡献仍为 −0.021。选择它能把开机与建设从当月信息的作用中分开，不将该选择当作独立估计。

所有 288 组所列一阶实物余量为正。4,608 个首期切线决策代入未线性化条件均超出 $10^{-8}$。稳态、切线导数和费用核对通过与冻结政策通过分别报告。

[建设算法](../scripts/lc_evidence/start_rigidity.py) · [288 组结果](validation/lc_evidence_start_rigidity_20261220.json) · [嵌套核验](../scripts/lc_evidence/start_overlap.py) · [配对结果](validation/lc_evidence_start_overlap_20261220.json) · [单元测试](../tests/test_lc_start_rigidity.py)

## 复算

在仓库根目录运行。公开摘要和测试不需要原始市场文件。完整计算需要已验收的本地调查、库存和企业原件，归档目录与下列新输出目录相互独立。复核专题 50c、51c、52c 的命令见各页。脚本默认不覆盖已有文件。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$base=Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e=Join-Path $base '排产时点_20261220'
$run=Join-Path $e ('配对复算_'+[guid]::NewGuid().ToString('N'))
python -B -X utf8 -m unittest tests.test_lc_active_lines tests.test_lc_active_revision tests.test_lc_line_observation tests.test_lc_batch_custody tests.test_lc_custody_review tests.test_lc_start_rigidity tests.test_lc_line_review -q
python -B -X utf8 -m scripts.lc_evidence.active_lines --out "$run/开工决策"
python -B -X utf8 -m scripts.lc_evidence.active_revision --out "$run/联合开工改排"
python -B -X utf8 -m scripts.lc_evidence.batch_custody --out "$run/两月备货"
python -B -X utf8 -m scripts.lc_evidence.custody_matching --base "$base" --records "$e/库存口径/正式" --out "$run/两月数量账"
python -B -X utf8 -m scripts.lc_evidence.start_rigidity --out "$run/建设安排"
python -B -X utf8 -m scripts.lc_evidence.start_overlap --line "$run/开工决策" --revision "$run/联合开工改排" --source "$run/建设安排" --out "$run/嵌套复核"
```
