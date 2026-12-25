# 475　将钢联实产与厂库放在同一笔账上

[核验约定](../references/lc_evidence_live_survey_turnover_20261225.json) · [计算](../scripts/lc_evidence/live_survey_turnover.py) · [汇总](validation/lc_evidence_live_survey_turnover_20261225.json) · [测试](../tests/test_lc_live_survey_turnover.py)

[追溯已有产量](474_lc_live_prior_production.md) · [固定生产历史起点的配对检验](475b_lc_live_survey_comparator.md)

**用钢联调研实产配钢联厂库，允许生产批次留存 1、2、3 或 6 个月时，各档的 8 种设定都解释不了 22 次库存水平。** 短窗口的差距在替换生产数据后仍存在。较长档位能容纳部分或全部观测，但放开了较早旧货余额。

## 按同一份调查还原实产

采用[排产公告与后续调研](359_lc_live_plan.md)里的实产，连续覆盖 2024 年 7 月至 2026 年 6 月。计划量不进入这笔实物账。库存取 2024 年 8 月起的钢联记录，沿用[第 467 节](467_lc_live_coverage_level.md)的披露日规则，2025 年 4 月保留产量，不评库存。

- 共用留存规则时，每批货直接取当月钢联总量。分工艺时，按[四项工艺实产占比](320_lc_emp_routes.md)分配钢联总量。这是估算的生产结构，钢联总量与其他机构的样本企业未逐户对应。
- 点值计算以外，再放宽报告舍入和库存覆盖分母。令某工艺为 $x$，四项合计为 $X$。各项舍入半吨时，份额可在 $(x-0.5)/(X+1)$ 和 $(x+0.5)/(X-1)$ 之间。各项可取不同的有利端点。最宽设定只用于排除判断。
- 首次观测已知两个生产月。更久的留存允许另有 2024 年 7 月前的未知余量。它可递减，达到设定的货龄上限后必须清零。分支上限、非增约束和数值标准见[批次检验](473_lc_live_cohort_turnover.md)。

|最多计入的生产月数|整段可容纳|去掉一次库存观测后可容纳|
|---|---:|---:|
|1|0/8|未做|
|2|0/8|0/176|
|3|0/8|未做|
|6|0/8|3/176|
|12|3/8|68/176|
|20|8/8|176/176|
|24|8/8|未做|

8 种设定包括两种分支范围、两种数据口径和两种留存规则。逐次删月只去掉一条库存水平约束，保留全部生产记录。在 6 个月档，三次删月例外都出现在分工艺设定。不能把少数删月结果写成全窗口可行。

在 12 个月档，采用动态分支、钢联点值和分工艺比例时，额外空间的下界为正，但低于 0.1 个标准生产日。公开表向下截为零，分类仍按原始精度保留排除。不能将数值上的排除一概解释成很大的经济差距。

## 与较长生产史如何比较

第 474 节能向前追到 2023 年 1 月，本节只能追到 2024 年 7 月。后者因此放宽了期初库存。下一个检验把生产起点和旧货限制完全对齐，再比较来源。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/同源周转复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_survey_turnover --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_survey_turnover_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_survey_turnover
~~~
