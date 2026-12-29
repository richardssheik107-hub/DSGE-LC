# 773　允许买方提前备料，能否解释盐厂累库

[机制与推导](772_lc_dispatch_buffer_model.md) · [判据](../references/lc_evidence_dispatch_buffer_solve_20261229.json) · [公开汇总](validation/lc_evidence_dispatch_buffer_solve_20261229.json) · [原始时间口径](576_lc_delivery_worker.md)

**停止把单独增加买方备料作为全窗方案。** 三个既定月份的模型都解出了符合原门槛的条件均衡。买方可以少接货、多用料，但最需要解释的 2025 年 5 月厂库误差没有缩小。原 D、原评分和 22 月记录全部保留。

## 先检验有没有动机，再检验市场表现

[770 的边际检验](770_lc_dispatch_buffer_branch.md)在全树的动态节点中找到了值得提前买入的情形。按 [772 的试验登记](../references/lc_evidence_dispatch_buffer_model_20261229.json)选定三个回顾案例，分别检查已有提前购买动机的 2024 年 10 月、需要大幅减少外运的 2025 年 5 月和 2026 年 3 月的延迟开端。试验检查同一套方程下的有限期反应，最后一个案例不能替代三四月连续运行。

- 每月保留 8 对原开端。零持货嵌入逐层还原 32 行旧条件，并对照 770 的每个持货边际。20 对已满足附加条件，未改任何决策。另 4 对按原牛顿方法接受 4、4、3、3 步。所有改变均发生在第一组月份，求解没有读取当月四项实际结果。
- 24 对、48 个抵押开端均验收。B 档以冻结控制重建两种抵押历史和每节点 16 个创新，共 449,280 条动态边，含重复的实物分支。原始和缩放方程最大残差为 $2.464\times10^{-11}$，门槛 $10^{-8}$。另查持货互补、资金、交付和叶端条件。分支计数不能解释为独立观测。
- 2024 年 10 月的 4 对开端在**上一决策层**持有额外原料。按各分支自身前期产量归一后，9 月平均机动接货增加，当期投用减少，后者对备料的贡献更大。到 10 月，买方领用原料、减少当月机动接货，平均实际投入增加，合约实提与机动发货均减少。盐厂也减少产量，厂库增速误差仅略有改善。全部三个目标月末新增买方库存均为零。模型内的下游原料与调查中的正极厂库存不能逐吨等同。
- 在 2025 年 5 月和 2026 年 3 月，原解已满足新增条件。不能据此排除其他解，也没有理由挑选另一组起点。

## 用相同分支评分

按 [733](733_lc_dispatch_forecast.md) 的对数口径，逐一核对 64、64、512 个实际地址。每月分支等权，三个月等权。两档地址、实际值映射、机动发货、投入、消耗、履约提货、产量、厂库、分工艺产量、预期现货减期货和评分逐项一致。四个指标的方向命中数如下。

|规则|现货|产量|厂库|升贴水|四项同向|四项均在 0.01 内|
|---|---:|---:|---:|---:|---:|---:|
|冻结 D|2|3|0|0|0|0|
|增加买方持货|2|3|0|0|0|0|

能量分数略降。原来四项同向为零，保住原命中的条件没有鉴别力。按事先固定的判据，必须改善 [762](762_lc_dispatch_opening_scale.md) 整窗失败且本次覆盖的 2025 年 5 月。此项不满足，故不进入 22×8 的批量重解。逐月分数、两臂矩阵、过程轨迹及政策仅保存在本地。

**信息限制。** D 的早期状态提议已使用目标月公告排产及上月报价。三个案例的目标排产均晚于对应的前月决策。这里的“9 月备料”是按事后信息还原开端的条件结果，不能当作 9 月当时可执行的预测或已观察到的交易。对 3 月延迟开端亦然。

## 复算

先按 770、772 取得同版的两份边际面板和导数回执。沿用研究目录变量和原单线程 BLAS。首次运行顺序如下。已有求解回执时只核对哈希，B 档使用 A 档冻结控制。无私有文件时只运行前两行做便携验证。

~~~powershell
python -B -X utf8 -W error -m unittest discover -s tests -p "test_lc_dispatch_buffer*.py"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer_report
foreach ($e in 'A','B') {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer_solve --lab "$lab" --edition $e --pilot
    if ($LASTEXITCODE) { throw '首对未完成' }
}
foreach ($k in 0..7) {
    foreach ($e in 'A','B') {
        python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer_solve --lab "$lab" --edition $e --lane $k
        if ($LASTEXITCODE) { throw '保留失败记录' }
    }
}
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer_report --lab "$lab" --edition A
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer_report --lab "$lab" --edition B
~~~
