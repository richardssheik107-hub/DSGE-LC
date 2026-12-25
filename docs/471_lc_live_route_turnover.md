# 471　各工艺的固定周转时间能否解释库存差距

[核验约定](../references/lc_evidence_live_route_turnover_20261225.json) · [计算](../scripts/lc_evidence/live_route_turnover.py) · [汇总](validation/lc_evidence_live_route_turnover_20261225.json) · [测试](../tests/test_lc_live_route_turnover.py)

**钢联前 12 次可以容纳工艺间周转差异，但这一办法解释不了 22 次的完整产量与库存水平。** SMM 前 12 次在同口径下也无法覆盖，只有把统计范围、工艺分母和月末盘点同时放宽后才出现可行空间。

## 比上一项检查多放开了什么

沿用[全分支覆盖上限](467_lc_live_coverage_level.md)和[库存分项](470_lc_live_inventory_offset.md)。现有模型的实物库存每月仍可独立取零至当月实产的 $c$ 倍。把统一周转时间换成[锂辉石、锂云母、盐湖](320_lc_emp_routes.md)三个非负且跨月固定的系数，另允许回收使用第四个系数。比较直接用工艺吨数、按工艺份额分配调查实产以及扩大所有端点的三种口径。最后一种允许每条线用不同的有利分母，即使分项相加不等于同一个总量也不排除。

记 $x_t$ 为各工艺产量或日均产量，$\beta$ 为固定月数或天数，$A$ 为额外固定吨数。检查最小 $\delta\geq0$，令

$$
A+x_t^{\min}\beta\leq I_t^{\max},\qquad
A+x_t^{\max}\beta+(c+\delta)Q_t^{\max}\geq I_t^{\min}.
$$

这里 $\delta$ 衡量当前模型的库存覆盖上限至少还要放宽多少。可行点与对偶下界都在原吨数单位复核。零差距只说明放宽后的区间容得下，不能推断企业真的有这些周转天数。使用的各工艺产量属于事后统计。

## 结果能支持的判断

|采用全部 14 组的最高覆盖水平|直接用分工艺吨数|按调查总量重新分配|放宽上下界|
|---|---|---|---|
|钢联共同 12 次|可容纳|可容纳|可容纳|
|SMM 共同 12 次|排除|排除|可容纳|
|钢联较长 22 次|排除|排除|排除|

每格同时试过三条原生线和增加回收、用月产量和日均产量，四种结果在该格内一致。只用动态 4 组时结论相同。全部 72 项中 40 项被排除，32 项有事后可行点。没有用这些点更新经济参数。

钢联 22 次中，即使放开回收、日均和统计上下界，逐个删除原始月份后仍是 22/22 次被排除。改用月产量时 21/22 次被排除。宽口径四工艺按月和按日的额外覆盖下界，折合每月 30 天分别至少 0.7 天和 0.9 天。这里的换算只方便理解模型上限缺口，不能当作工艺真实交货天数。

两批各保存 456 套原始和对偶记录。下轮需要检验遗漏库存怎样随交货与采购计划变化，能否跨月继承并释放。仅把固定周转天数拆得更细不足以解决长窗口偏差。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/工艺周转复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_route_turnover --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_route_turnover_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_route_turnover
~~~
