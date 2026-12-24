# 244　高库存起步，远期政策能否接回开局

[原三批](214_lc_long_rule.md) · [新远期](243_lc_rule_coverage.md) · [反推](../scripts/lc_evidence/ratio_bridge.py) · [重计](../scripts/lc_evidence/ratio_bridge_read.py) · [核验](../tests/test_lc_ratio_bridge.py) · [逐期记录](validation/lc_evidence_ratio_bridge_20261225.json)

原有 48 条历史中两条曾在后半段失效。把新远期规则接回开局，从第一个月重走，同一批 48 条全部通过。但第 4 批新历史在第 17 个月暴露出过渡期误差，故这一版只通过 63/64 条。

## 实验边界

继续第 214 节的共同加工成本情形，起始冲击编号 0，额外可售库存等于半个月的锚点产出，不扣等额金融资产，无额外产线降载。调库系数 4，不加生产与调库交叉项。原始条件最大绝对误差不高于 10⁻⁸，结算与价格迭代指标不高于 10⁻¹²，可行余量严格为正。期数、路径号均从 0 开始。

1. 先核对经济参数、各阶系数与冲击核。用原训练档案中 t=20 的 1,280 个合成状态计算投影 R6 与同源投影 G6 的控制差，用 442 列回归得到末端预测增量。实物和期货头寸部分的增量拟合误差峰值分别为 1.14×10⁻⁹ 和 4.28×10⁻⁹。这两项只检查预测器。
2. 从 t=19 反推至 t=3，重算开局 73 个约化决策。锁定过渡预测器、逐期前瞻规则和远期政策。从 t=20 开始使用完整的投影 R6。所有当前与下一期决策按所处日期调用同一套冻结规则。
3. 三批旧路径严格复用 120 次创新，第四批 unseen 使用种子 202612250004。每组 16 条，t=3 至 119 共 7,488 个沿途决策，逐一复核全部 16 个后继。开局单独检查 t=0 至 3 的 4,369 个历史节点及 t=4 固定抽取的 512 个，全部通过，最大原条件误差 3.614×10⁻⁹。开局与沿途点可重合。

## 原条件复算

|组别|原版 120 月通过|本版 120 月通过|t=3 至 19 峰值|t=20 至 59 峰值|t=60 至 119 峰值|
|---|---:|---:|---:|---:|---:|
|paired|16|16|7.213e−9|3.537e−9|3.989e−9|
|fresh|15|16|6.692e−9|2.760e−9|7.530e−9|
|additional|15|16|5.772e−9|1.769e−9|4.606e−9|
|unseen|未运行|15|1.021e−8|3.452e−9|4.838e−9|

新组第 9 号路径 t=16 的生产方债券欧拉条件绝对误差 1.02093525×10⁻⁸，约化残差 1.02093528×10⁻⁸。当点可行余量 0.001994，结算误差 1.42×10⁻¹⁷。保留这条路径及其全部后续记录。原先的两次远期失效已经消除，接下来专门检查过渡期预期计算的精度。

## 复核

沿用第 243 节的本机目录变量及第 214 节过渡档案。在空输出目录运行。统计命令默认只输出本机记录，首次登记公开汇总时才加 `--publish`。复现以数值和逐条创新为准，重新写入压缩文件时容器时间戳可能变化。

```powershell
$dir = "$base/续期联合_20261223"
$trial = "$night/交互A"
$src = "$night/高库存回传A"
$prefix = "$night/高库存追踪A"
python -B -X utf8 -m scripts.lc_evidence.ratio_bridge --base "$base" --root "$dir" --old "$old" --trial "$trial" --out "$src"
foreach ($k in 'additional','fresh','paired','unseen') {
    python -B -X utf8 -m scripts.lc_evidence.ratio_bridge --base "$base" --root "$dir" --old "$old" --trial "$trial" --src "$src" --group $k --out "$prefix$k"
}
python -B -X utf8 -m scripts.lc_evidence.ratio_bridge_read --src "$src" --prefix "$prefix" --out "$night/高库存统计A"
python -B -X utf8 -m tests.test_lc_ratio_bridge --local "$base" "$trial" "$src" "$prefix"
python -B -X utf8 -m tests.test_lc_ratio_bridge --replay "$base" "$trial" "$src" "$prefix"
```

本地复核命令对应已登记的原始档案。独立重建的档案应另存，若哈希不同须重新绑定本地核验输入，不可覆盖原证书。
