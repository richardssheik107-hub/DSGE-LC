# 436　从企业决策中同时读出计划、预期产量和期货信息

[核验约定](../references/lc_evidence_live_internal_plan_20261225.json) · [计算](../scripts/lc_evidence/live_internal_plan.py) · [汇总](validation/lc_evidence_live_internal_plan_20261225.json) · [测试](../tests/test_lc_live_internal_plan.py)

**企业预先排定的生产量和后继产量的简单均值存在差异。** 在这批 10,240 个父节点，生产者贴现后的计划都略低于等概率下的预期实产。要检验公告排产对应哪一个量，需要把两者都保留下来。

## 直接核验同一棵树上的决策

沿用[第 417 节](417_lc_live_deep_credit.md)两种期货头寸规则、由劳动者分担的末期处理和通过原始条件核验的五期与六期解。只取相邻的两个动态层。先看第 3 层到第 4 层，再在六期树上取第 4 层到第 5 层，不使用末层决策作市场预测。后一组每种头寸有 4,096 个父节点，前两组各有 512 个。汇总数量包含不同期限与层次的情景，不能当作独立样本数。

从生产者的[计划条件](434_lc_live_notice_foc.md)核对 $N=E[M_I Q']/E[M_I]$，以本期产量 $Q$ 作分母，分别保存 $\log(N/Q)$、$\log(E[Q']/Q)$ 和 $E[\log(Q'/Q)]$。逐项重建 16 个后继，两种抵押标记都算入条件平均。换成八组物理决策算术平均，结果相同。四棵树共复核 1,348,160 个条件分支，整树最大验收误差小于 $1.33\times10^{-12}$。所选父节点的计划原式最大绝对误差小于 $8.05\times10^{-17}$。

## 价格和计划的单位

同一节点的次月价格判断满足

$$
E[\log(P'/P)] = \log(F/P)+\log(E[P']/F)-(\log E[P']-E[\log P']).
$$

第一项是当前升贴水，第二项是预期价格和期货之比的对数，括号中是均值与取对数顺序造成的差额。另存水平风险溢价 $E[P']-F$。本次这些节点的水平风险溢价均为正，不能外推到未检查的库存与头寸状态。

下表各列均为均方根，单位为对数百分点。计划贴现差是上述前两个产量对数之差。预期价格调整为等式右侧第二项。

| 头寸 | 树期数与父层 | 计划贴现差 | 当前升贴水 | 预期价格调整 | 价格对数均值差 |
|---|---|---:|---:|---:|---:|
| 自由 | 5，3 | 0.523 | 3.054 | 0.063 | 0.076 |
| 自由 | 6，3 | 0.532 | 3.061 | 0.064 | 0.076 |
| 自由 | 6，4 | 0.526 | 3.262 | 0.063 | 0.077 |
| 近月限量 | 5，3 | 0.697 | 3.060 | 0.038 | 0.076 |
| 近月限量 | 6，3 | 0.699 | 3.073 | 0.037 | 0.077 |
| 近月限量 | 6，4 | 0.693 | 3.305 | 0.039 | 0.077 |

价格调整相对升贴水很小。因此下一月实值现货涨跌若接近模型给出的均值，应当进一步比较上月已经观察到的升贴水本身。对照见[第 437 节](437_lc_live_dated_signals.md)和[第 440 节](440_lc_live_anchor_compare.md)。原报价、后验数组和逐节点政策均未加入仓库。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/条件均值核验_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_internal_plan --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_internal_plan_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_internal_plan
~~~
