# 460　两项指标就能定位库存与升贴水之间的冲突

[核验约定](../references/lc_evidence_live_survey_bounds_20261225.json) · [计算](../scripts/lc_evidence/live_survey_bounds.py) · [汇总](validation/lc_evidence_live_survey_bounds_20261225.json) · [测试](../tests/test_lc_live_survey_bounds.py)

**主 12 个月里，七项逐项都能找到改善的组合。逐对检查 21 种组合，只有两对无法同时改善，分别是 SMM 厂库增速与升贴水、SMM 库存覆盖变化与升贴水。** 用最后周标签和按天数分摊月末库存水平，结论一致。这里允许全部 14 组预测按同一向量混合，并允许共同收缩。

## 47 个未决比较怎样处理

先按[原判据](458_lc_live_survey_mixture.md)重查已经有证据的 529 个比较。对未决的 47 项，在原二次式之外增加一条可直接核对的下界。对任一权重向量 $v$，从第 458 节定义的 $L$ 中减去

$$
\alpha\frac{\|(D+M)(w-v)\|^2}{\|r\|^2}.
$$

减去非负项后，得到的值不超过原损失差。若原式和若干下界的非负加权平均在所有权重对、收缩端点都严格为正，原来各项目标就不能同时改善。每个未决比较只需要一个辅助点，均无需继续划分区间。另用原始损失在纯权重、两两等权中点及不同收缩比例直接复算所有证书。

|要求同时改善的指标|有事后可行组合|可排除|仍未判定|
|---|---:|---:|---:|
|两份厂库增速|115|29|0|
|加两份覆盖变化|105|39|0|
|加两种产量增幅|96|48|0|
|再加升贴水|0|144|0|

每行含 18 个日历窗口和 8 种设定。最后一行中 120 项来自关联删月，样本高度重叠。短窗口和扩展窗口同样未通过，但不能都归因于定价。事后扩展至 13 条时，两份库存增速本身就无法同时改善。

**可行例子的含义很有限。** 不同目标对和不同窗口允许不同的权重，且有些改善幅度只略超过 $10^{-8}$。这些检查不能证明经济改善显著，也不能排除尚未进入候选集的机制。另行测试单项和两项共 56 个设置，其中两项核验与之前有重复。两批独立验证各有 51 个排除证书、47 个辅助点和 5,180 个配对端点。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/调查细分复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_survey_bounds --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_survey_bounds_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_survey_bounds
~~~
