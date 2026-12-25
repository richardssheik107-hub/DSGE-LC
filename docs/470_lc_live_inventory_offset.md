# 470　模型之外补一笔固定库存能否解释水平差距

[核验约定](../references/lc_evidence_live_inventory_offset_20261225.json) · [计算](../scripts/lc_evidence/live_inventory_offset.py) · [汇总](validation/lc_evidence_live_inventory_offset_20261225.json) · [测试](../tests/test_lc_live_inventory_offset.py)

**固定吨数、固定覆盖月数、固定天数，以及固定吨数加统一周转时间，都不能覆盖完整样本。** 允许遗漏库存随产业扩张只增不减时，钢联前 12 次可以做到，延长到 22 次则无法做到。不能仅凭短样本就把模型少掉的库存解释为一笔持续增加的底仓。

## 给固定解释最有利的空间

沿用[第 467 节](467_lc_live_coverage_level.md)的实际产量、两家厂库及共同月份。以月度实产 $Q_t$ 换算吨数。给现有模型的库存部分 $I_t^m$ 很大的自由度，每月可在零和 $cQ_t$ 之间独立取值。$c$ 取全部 14 组所有物理分支的库存覆盖最大值。另用后续定价在动态层的 4 组重做。此处连模型库存的正下限、跨期继承、产量预测和价格匹配都暂时放开了。

假定调查多计入的库存为 $A+kQ_t/d_t$，$A,k$ 非负且不随时间变化。月数口径 $d_t=1$，天数口径取当月自然日数。库存和产量各自允许在已核实的上下界内变化时，必要条件为

$$
I_t^{\min}-(c+k/d_t)Q_t^{\max}\leq A\leq
I_t^{\max}-(k/d_t)Q_t^{\min}.
$$

将每一个下界与所有上界比较，检查共同可行范围，再用线性规划检验原式。等式两边的产量上下界可以不同，这是对固定解释有利的放宽。分组结果不能用于估计真实遗漏吨数。

## 漏掉的部分至少需要怎样变化

取消固定形式，每月遗漏库存可在 $\max(0,I_t^{\min}-cQ_t^{\max})$ 到 $I_t^{\max}$ 之间取值。分别求相邻月份间这一部分的最小绝对变动总量、最小下降总量。缺月处不连线，每个可见水平仍参与固定形式与非递减判断。下表分母为相邻变化终点月的产量上界之和，向下取整至千分之一。不能把这个数学下限当成实测出货。

|全部 14 组分支范围|允许遗漏量只增不减|匹配口径，最小下降占比下限|最宽口径，最小下降占比下限|
|---|---|---:|---:|
|钢联共同 12 次|可以|0|0|
|SMM 共同 12 次|不可以|1.9%|1.1%|
|钢联较长 22 次|不可以|0.6%|0.5%|

钢联 12 次的相邻变化下限为零，是因为中间有未评分月，缺口前后可以取不同的库存水平。一个常数仍不能覆盖所有时点。钢联较长样本按原始水平逐月删除，两种统计口径下 22 次都没有让固定或只增不减的解释成立。SMM 在最宽口径的 14 次关联删除中，有 1 次可以容纳非递减库存。

独立复核采用二维可行区域裁切和逐月区间端点递推，各批核对 12 个全窗、188 个删月样本，共 1,200 项判断。两批吨数差异低于 $7\times10^{-12}$。不同工艺需要不同备货时间的可能性另见[第 471 节](471_lc_live_route_turnover.md)。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/库存底量复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_inventory_offset --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_inventory_offset_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_inventory_offset
~~~
