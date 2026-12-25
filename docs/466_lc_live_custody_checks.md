# 466　直接检查五个客户库存计入比例

[核验约定](../references/lc_evidence_live_custody_checks_20261225.json) · [计算](../scripts/lc_evidence/live_custody_checks.py) · [汇总](validation/lc_evidence_live_custody_checks_20261225.json) · [测试](../tests/test_lc_live_custody_checks.py)

[连续区间的宽界](463_lc_live_custody_range.md)未能判断所有低计入情形。本节固定调查时点，在零、四分之一、一半、四分之三和全部计入五个点上复核。**144 个比较中，118 个有排除证书，26 个仍未决。没有得到严格改善的直接例子。** 这 26 个后来由[必要方向检验](468_lc_live_custody_cone.md)全部排除。

- 只改 SMM 的计入比例时，钢联保持全部实物口径。另让两家采用同一比例。全部计入时两种方式重合，仅计一次。合计 9 个计入设定。
- 每个设定分别比较 SMM 增速与升贴水两项、[第 458 节](458_lc_live_survey_mixture.md)全部七项。用同一幅度和统一收缩各做一次，14 组与动态 4 组分别保留。SMM 取最后周标签或按月末两侧的库存水平分摊。两者不能分别给每个月选得分更好的一项。
- 权重、收缩幅度和库存口径对所有月份一致。实物先按货权加总，再计算对数差。库存覆盖比较两侧使用同一个预测产量。原始配对损失已直接复核，允许移动端点的检验只对有直接见证的情况适用。

在单独保留 4 个动态组、客户货全不计入、原幅度且采用月末分摊时，两项比较未决，但七项比较已有排除证据。增加要求可以缩小集合。两批的私表、摘要一致，每批另行验证 9,300 个成对系数。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/客户口径复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_custody_checks --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_custody_checks_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_custody_checks
~~~
