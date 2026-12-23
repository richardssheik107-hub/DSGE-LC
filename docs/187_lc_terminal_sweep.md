# 187　把恢复 G6 后的第四个决策月全部展开

[三个月联合解](184_lc_notice_extension.md) · [全树复核](../scripts/lc_evidence/terminal_sweep.py) · [记录](validation/lc_evidence_terminal_sweep_20261223.json) · [测试](../tests/test_lc_terminal_sweep.py)

**12 组均通过原容差。** 每组从相同冻结文件重建前 3 个月的控制与逐支状态。对第 3 月所有 $16^3=4,096$ 个状态，恢复 G6 的原专线和正加急约束，各按 16 个第 4 月分支重算原始条件。合计 49,152 个动态节点、786,432 个后继。每组原来抽查的 8 个节点包含在全量结果内，无重复计数。保留全部抵押冲击，只有其余状态完全相同且抵押松弛时才共享控制。

|成本与初始创新|无事件|预告交货窗口和降载|当月突发降载 25%|
|---|---:|---:|---:|
|共同 0|7.12e−10|6.03e−9|1.68e−9|
|共同 14|8.24e−10|3.86e−9|2.17e−9|
|分工艺 0|1.31e−10|6.66e−9|1.09e−9|
|分工艺 14|1.65e−10|6.32e−9|1.31e−9|

每格是原始条件的最大绝对误差，包含后继水平账。限值为 $10^{-8}$。最大结算误差 1.30e−17 以内，限值为 $10^{-12}$。最小余量高于 0.00133，后继账最大误差 3.68e−10 以内，独立计算与缩减方程的最大差为 8.54e−16 以内。分工艺、初始 14、联合预告的最紧位置为 1638，原抽查遗漏此处。该组峰值由 4.03e−9 升至 6.32e−9，对应金融部门的债券条件。

这里按首个决策月记为第 0 月。把第 184 节前 3 个月和本节合并，一共核验 52,428 个动态节点，最后一层 786,432 项只作为下一期分支核算。没有对第 4 月之后的所有可能状态作保证。旧解的其他起点、持续降载、长期重复提前交货和额外高库存均不在这个判定内。

## 复算

第 184 节命令中的 `$work/延长` 是重新生成的控制目录。本机原存档为 `$base/库存产线_20261223/延长A`，结果为 `$base/库存产线_20261223/四期全检A`。需与已发布第 184 节的政策指纹一致。输出到空目录。针对本轮归档的独立核验另给测试模块传 `--local "$base/库存产线_20261223/四期全检A"`。

~~~powershell
$tree = Join-Path $base '库存产线_20261223/延长A'
$check4 = Join-Path $base ('四期全检_'+[guid]::NewGuid())
foreach ($key in 'reference_0','reference_14','alternative_0','alternative_14') {
    python -B -X utf8 -W error -m scripts.lc_evidence.terminal_sweep --root "$root" --src "$tree" --out "$check4" --key $key
}
python -B -X utf8 -W error -c "from pathlib import Path; import sys; from scripts.lc_evidence.terminal_sweep import collect; print(collect(Path(sys.argv[1]))['plan']['jobs'])" "$check4"
python -B -X utf8 -W error -m unittest tests.test_lc_terminal_sweep -v
~~~
