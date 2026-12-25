# 476b　留存率只在一种工艺上变化，哪种方向能与厂库相容

[核验约定](../references/lc_evidence_live_route_split_20261225.json) · [计算](../scripts/lc_evidence/live_route_split.py) · [汇总](validation/lc_evidence_live_route_split_20261225.json) · [测试](../tests/test_lc_live_route_split.py)

[本轮市场联合对照](472a_lc_live_decision.md) · [产量来源与期初余额](475b_lc_live_survey_comparator.md) · [分段与跨月实物账](476_lc_live_vintage_split.md)

**下一步优先核对企业交付加快、备货释放和货权变化。** 在已检查的两个月留存规则下，每次只允许一种工艺的留存比例上升或不变，32 项均解释不了钢联的厂库水平。允许下降时，其中 26 项可以容纳。锂云母、盐湖两种调整都能单独满足全部 8 种设定，单凭厂库总量无法判定是哪种工艺发生变化。

## 如何收紧上一项检验

上轮发现，全期固定的分工艺周转规则无法解释钢联 22 次库存对照。按 2025 年 9 月末划分生产批次，允许工艺分别调整后，只保留当月和次月两个年龄档即可容纳。这里进一步限制变化只发生在一条工艺上，其他三条工艺的当月和次月留存率在前后两段保持一致。分界前的批次沿用生产时的规则。两个年龄档均有连续实产，完全不需要假设 2024 年 7 月前的旧货余额。

两套产量来源各有四种对照，分别对应全 14 组或 4 组动态分支的库存上限、调查点值或较宽量度范围。每一格是 8 种设定中能容纳实测水平的数量。钢联调研总量的工艺结构采用外部四工艺份额，企业范围未逐户对应。

|唯一允许调整的工艺|两档均不高于前段|两档均不低于前段|两个年龄档方向自由|
|---|---:|---:|---:|
|锂辉石|4/8|0/8|4/8|
|锂云母|8/8|0/8|8/8|
|盐湖|8/8|0/8|8/8|
|回收|6/8|0/8|6/8|

对于每种设定，放开变化方向没有比允许下降多解释任何一项。在这个限制下，能容纳实物量的单工艺方案至少有一个年龄档的留存率下降。这不要求当月和次月两个比例都下降。部分排除项的下界小于 0.1 个标准生产日，表中下界向下截到一位小数，判定使用原精度。

## 对主模型的取舍

模型的厂内实物包括可售货、生产方履约货和客户货。即使厂家机动库存为零，后两项仍可能为正。共同 12 次观测中，模型库存覆盖平均约 0.12–0.14 个月，钢联 0.46 个月，SMM 0.68 个月。只改客户货统计比例和生产数据来源都不足以弥合差距。

这次把可调整的方向缩小到了**部分批次的在库比例下降**。这可能源于交付加快、备货释放、厂内转出，或调查样本变化。各月原模型可解释的库存仍能在上限内独立选择。2025 年 9 月末是既有历史分段，未被识别为结构断点。分段后多了可调系数，不能用这次可行性筛查证明真实周转天数或预测能力。

后续用连续实物账核验订单到期、实际交货、客户货权和资金占用，考察能否由内生决策产生相同的方向。保留工艺差异和真实排产。先检验同一均衡路径上的价格、产量、库存与期货升贴水，再考虑锁定主模型及参数识别。未改动现有方程和参数。

## 核对两批结果

[第 476 节](476_lc_live_vintage_split.md)每批 256 项，本节 96 项。方向顺序为两档均不升、两档均不降、方向自由。逐项保留原吨数约束、解和对偶界限，另用独立程序复算，判定一致。两批是相同市场历史的复核。

~~~powershell
python -B -W error -X utf8 -c "from scripts.lc_evidence.live_route_split import audit; print(audit())"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_vintage_split tests.test_lc_live_route_split
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
python -B -W error -X utf8 -c "import sys; from pathlib import Path; from scripts.lc_evidence.live_route_split import audit; print(audit(Path(sys.argv[1])))" "$study"
~~~

第三条核对本机授权的逐项明细与公开汇总。前两条不依赖企业原表。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/分线时变复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_route_split --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_route_split_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_route_split
~~~
