# 469　加入另一交割期报价后，货权与月末差异还能解释多少

[核验约定](../references/lc_evidence_live_dual_custody_20261225.json) · [计算](../scripts/lc_evidence/live_dual_custody.py) · [汇总](validation/lc_evidence_live_dual_custody_20261225.json) · [测试](../tests/test_lc_live_dual_custody.py)

**同时使用两张合约时，哪怕客户货计入比例和月末时点都可放宽，仍不能让 SMM 厂库增速和升贴水共同改善。** 这只针对已有树、固定调查比例和所有月份共享一组权重的比较，不排除随状态变化的其他政策。

复用[第 464 节](464_lc_live_joint_quotes.md)的同约、双报价联合权重及去除交叉项的双报价权重。对每种方法重新计算 14 组、257 个客户货计入点的实物增速。全额计入时回到[第 465 节](465_lc_live_joint_inventory.md)。另允许三个方法合在一起任意加权，库存与期货仍用同一权重。按[方向上界](468_lc_live_custody_cone.md)保留客户货比例的连续范围。

|全部 14 组可选时，归一化库存内积上界|末次周标签|分摊月末|可移动月末|
|---|---:|---:|---:|
|同一交割月涨幅|−0.02622|−0.01541|0.00670|
|两份报价共同更新|−0.03869|−0.04171|−0.02914|
|两份报价去掉尺度交叉项|−0.02955|−0.03108|−0.02285|
|全部 42 个预测可混合|−0.02622|−0.01541|0.00670|

另在动态 4 组上比较，三种方法合计 12 个预测。即使给最宽松的月末处理，上界仍为 −0.00925。各方法、模型范围和月末口径合计 24 种设置，其中 22 种能排除整个连续区间。余下两种的 29 个离散例子实际相同，均只用原单报价的两个五期结果。

把这批两项见证原样用于七项，钢联保持全部实物或与 SMM 同比例均试过。这些特定组合都在 SMM 库存覆盖变化上失利。**这只检验了上述例子。** 换其他组合能否七项同时微幅改善，另见[第 472 节](472_lc_live_coverage_direction.md)。

两批 10,794 行库存曲线和 6,168 行方向检查保存在授权路径。独立复算内积界时逐一检查 2,048 种月末端点，核对 116 次七目标损失。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/双约货权复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_dual_custody --study "$study" --version $v --dest "$out/$v" --archive "$study/实据校核_20261225/提前兑现A"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_dual_custody_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_dual_custody
~~~
