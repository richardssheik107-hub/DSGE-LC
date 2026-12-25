# 468　库存和升贴水能否同时向正确方向调整

[核验约定](../references/lc_evidence_live_custody_cone_20261225.json) · [计算](../scripts/lc_evidence/live_custody_cone.py) · [汇总](validation/lc_evidence_live_custody_cone_20261225.json) · [测试](../tests/test_lc_live_custody_cone.py)

**固定末次周标签或按月末分摊，两项不可能同时降低平方误差。** 这覆盖客户货从全部排除到全部计入的连续区间。只保留 4 组后继定价仍在动态层的预测，即使额外允许每个月末在前后周记录之间取最有利水平，结论仍成立。

## 先检查向正确方向迈出小步的必要条件

记 $u,b$ 为 12 个月的 SMM 厂库增速和第十个交易日升贴水，$U_i,B_i$ 为第 $i$ 组预测。用同一非负权重 $w$ 混合，得到 $U_w,B_w$。以库存为例，相对零预测，平方误差减少量为

$$
2\alpha U_w^\top u-\alpha^2\|U_w\|^2.
$$

因此，任一正幅度要改善两项，必须同时有 $U_w^\top u>0$ 和 $B_w^\top b>0$。即使允许任意缩小两项的幅度，必要条件也不变。

把后一个条件放宽至大于等于零，求第一个内积能有多大。可选权重的顶点只有两类，即升贴水内积非负的单组，以及两组内积异号时恰好相抵的组合。14 组得到 50 个顶点，动态 4 组有 6 个。允许移动月末时，先合并同一原始月末在相邻增速中的系数，再按系数正负取端点。此时最大内积是权重的凸函数，最大值仍可在顶点上取得。

## 计入比例连续变化

沿用[第 463 节](463_lc_live_custody_range.md)每个分支的对数差曲率上界，将 257 个计入点之间的插值误差计入最有利目标的内积。下表为归一化库存内积的保守上限，分母固定为末次周标签增速的平方和。正上限本身不能证明可行。

|可选预测|末次周标签|分摊月末|各月末均可移动|
|---|---:|---:|---:|
|全部 14 组|−0.02622|−0.01541|0.00670|
|动态 4 组|−0.04953|−0.03418|−0.00925|

唯一的例外来自全部 14 组和最有利月末同时放开。客户货计入比例从 $29/256$ 到 1 仍严格排除。在 0 至 $28/256$ 之间逐点检查，29 个**离散点**得到两项同时改善的事后例子。它们使用同一对五期预测，后续定价均受终端处理影响。统一幅度在原预测的约 0.09% 至 4.18% 之间。这些例子不能证明整个区间可行，也不代表实际调查排除了大部分委托货。

按两种固定调查日期，[第 466 节](466_lc_live_custody_checks.md)原有 26 项未决均可排除。另以全部 2,048 种月末组合独立检验 1,542 个网格结果和 1,536 个区间，方向界误差小于 $4\times10^{-16}$。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/方向条件复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_custody_cone --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_custody_cone_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_custody_cone
~~~
