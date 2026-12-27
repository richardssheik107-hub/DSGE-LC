# 钢联公告正文复核 · 2026 年 12 月 27 日

[数据目录](../README.md) · [专题覆盖表](survey_coverage.csv) · [两条待核记录及原文链接](issues.csv) · [上一版](../20261226/README.md) · [沿用的月历](../20261226/month_coverage.csv)

对上版仅有摘要的 51 条公告逐篇复核。50 条取得正文，另 1 条访问受限。以原始链接、发布日期、统计期、工艺、样本数、单位和指标顺序核对，88 个数值与原表一致。连同此前保留的 1 条原文疑点，181 条记录中有 179 条具备正文依据，2 条待核。

|专题|本次核对成功的公告|本次进入筛选表的指标项|
|---|---:|---:|
|分工艺即期成本与利润|17|34|
|贸易商锂矿库存|10|20|
|港口锂矿库存|11|22|
|澳矿发往中国|12|12|
|合计|50|88|

## 使用范围

- 保留全部 335 个原始指标值和原有统计期。正文筛选表从 233 项增至 321 项，涉及的公告从 120 条增至 170 条。筛选表沿用上一版的口径和纳入规则。两种工艺同日均有正文依据的日期为 18 个，共有 19 个候选日。
- 2026-10-22 锂辉石即期成本及利润（10 月 23 日发布）标记为 `ACCESS_LIMITED`。登录状态下两次提示频道权限不足，原值仅作摘要留存。
- 2026-08-27 港口锂矿库存沿用 `SOURCE_AMBIGUOUS`。原文总量数字的分隔符有疑点，国内总量留空，镇江港原值保留在底表。两条待核记录均整条排除出正文筛选表。
- 另保留两处环比核算提示。11 月 19 日贸易商库存、9 月 28 日至 10 月 4 日澳矿发运的公告环比与相邻显示值之差不一致。本次核实的是水平值，环比仍待核对。
- 网页标示的发布时间不能证明首次可得时间。公告时点表仅更新证据与筛选状态。四项市场指标共同样本仍截至 2026 年 6 月，模型、参数和既有实验均未更改。

## 复核

[程序](../../../scripts/lc_evidence/survey_review.py) · [测试](../../../tests/test_lc_survey_review.py) · [校验记录](../../../docs/validation/lc_evidence_survey_review_20261227.json)

在仓库根目录运行以下命令可核对公开目录、数量和文件指纹。公开检查不读取授权明细。

```powershell
python -B -W error -X utf8 -m scripts.lc_evidence.survey_review
python -B -W error -X utf8 -m unittest -q tests.test_lc_survey_review
```

授权环境另需 12 月 26 日的归档和披露时点核验材料，以及本版的登录逐篇核对表。下列命令先校验两个现存版本，再从上一版分别重建至新目录。两份输出均须与本版校验记录一致。

```powershell
$study = "$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
foreach ($version in 'A','B') {
    $archive = "$study/数据归档_20261227/归档$version"
    python -B -W error -X utf8 -m scripts.lc_evidence.survey_review --dest "$archive"
    if ($LASTEXITCODE) { throw "归档校验失败 $version" }
    $new = "$study/数据归档_20261227/复核${version}_$([guid]::NewGuid())"
    python -B -W error -X utf8 -m scripts.lc_evidence.survey_review --study "$study" --version $version --dest "$new"
    if ($LASTEXITCODE) { throw "重建失败 $version" }
}
```

授权数据、登录记录和工作簿仅在本地保存。旧版归档、脚本和校验记录均保留，复算历史实验时继续按其原始版本取数。
