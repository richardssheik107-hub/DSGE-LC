# 937　固定配方下的两次完整联立求解

**两个试点均被原经济约束拒绝。** [936 的单一候选](936_lc_dispatch_formula_screen.md)依次用压力和普通月的第 0 对开端，各取同一历史的两个抵押符号。使用原 D 控制作为初值，工人吸收剩余，其他三类主体的终端目标和下游债限规则保留。两个案例都直接走到完整配方，各用 8 步，无缩步延续。两项求解器累计用时约 113.4 秒，实际并行。

末层 4,096 个位置和全部动态控制同时参与。独立重建订单两行、工艺、配方、工资、预算、资源与价格，两个抵押开端共验 37,440 条展开边。原始和缩放求解残差最大约 1.86×10⁻¹²，两个开端都出现负的工人债务余量。[939](939_lc_dispatch_formula_gate.md) 逐层定位该问题。签收中的 failed 是步进中未接受的次数，经济签收另看 numerical 和 financial。不得把端点达到率计作政策通过率。

~~~powershell
foreach ($d in '2026-01','2025-10') {
    foreach ($a in 'run','verify') {
        python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_formula_pilot --lab "$lab" --day $d --lane 0 --action $a
        if ($LASTEXITCODE) {throw $d}
    }
}
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_formula_pilot --lab "$lab"
~~~

求解命令仅用于有齐备上游资料的新输出目录。已有签收直接执行最后一行。

[登记](../references/lc_evidence_dispatch_formula_pilot_20261230.json) · [程序](../scripts/lc_evidence/dispatch_formula_pilot.py) · [复核](validation/lc_evidence_dispatch_formula_pilot_20261230.json) · [测试](../tests/test_lc_dispatch_formula_pilot.py)
