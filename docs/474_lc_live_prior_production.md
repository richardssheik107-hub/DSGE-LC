# 474　用前 19 个月的实际产量追溯期初余额

[核验约定](../references/lc_evidence_live_prior_production_20261225.json) · [计算](../scripts/lc_evidence/live_prior_production.py) · [汇总](validation/lc_evidence_live_prior_production_20261225.json) · [测试](../tests/test_lc_live_prior_production.py)

[期初余量的作用](473_lc_live_cohort_turnover.md) · [同一调查的实产和库存](475_lc_live_survey_turnover.md)

**把期初库存改为由此前的真实生产逐月累积，原先的可行结果消失了。** 从 2023 年 1 月起追踪四种工艺的生产，不额外填入更早的未知库存时，80 项长窗口检查和 352 项逐次删月检查全部排除。不能凭一条可以任意下降的期初库存曲线，认定模型已经解释了厂库。

## 本次有什么不同

钢联的库存仍取 2024 年 8 月到 2026 年 6 月中的 22 次。向前多读[19 个月的分工艺产量](320_lc_emp_routes.md)，一共连续 42 个生产月。不同生产批次遵循同一组随货龄下降的在库比例，延续[上一节](473_lc_live_cohort_turnover.md)的月产量分母、原模型库存上限和判定容差。采用报告所载的历史实绩，不能当作实时可见的预测输入。

用 $H$ 表示可保留的生产月份数，生产当月计入。首笔库存能向前看到 20 个月的生产。$H$ 不超过 20 时，检验所需的生产批次都已观察。$H$ 更长时，分别检验两种边界。

- 只累计已知的实际产量，2023 年 1 月前的生产不贡献库存。
- 放宽后允许此前另有未知旧货。这部分数量可以任意递减，但即便 2022 年 12 月生产的货也超过允许的月龄后，就必须清零。旧货没有被强制套用已知批次的留存比例，故只能给出较宽的可能范围。

|窗口|可容纳的完整设计|解释|
|---|---:|---|
|1、2、3、6、12、20 个月|0/48|生产史完整|
|23、30、36、42 个月，仅已知产量|0/32|更早库存按零处理|
|23 个月，另允许更早旧货|0/8|较早旧货只能影响开始三个月|
|30、36、42 个月，另允许更早旧货|12/24|只有分工艺的规则可容纳|

在 20 和 42 个月档，只用已知生产，依次放掉一个库存水平都不能改变排除判断。采用 4 组动态分支、同源点值和单独的工艺规则时，两档仍至少缺约 2.1 个标准生产日的额外覆盖空间。标准生产日是月产量的三十分之一，未使用企业交货时长。

可行结果仍然需要额外的、未观测的早期余额。这项检查不能证明市场存在持有两三年的实物。还要核对厂库与分工艺产量是否统计了相同的企业、委托加工和在途货物。

## 复核方式

主程序直接求各年龄的留存比例，再用相邻留存比例之差乘以累计产量独立验算。另用留存期限份额重算 464 项。两次运行的原始约束、对偶下界和分类分别通过核对。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/前序产量复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_prior_production --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_prior_production_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_prior_production
~~~
