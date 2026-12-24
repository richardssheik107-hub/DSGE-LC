# 251　钢联冶炼厂月度库存续查至 2026 年 6 月

[事前窗口](../references/lc_evidence_extension_plan_20261225.json) · [前期调查](246_lc_survey_extension.md) · [网页与配图索引](../references/lc_evidence_survey_followup_20261225.json) · [提取](../scripts/lc_evidence/survey_followup.py) · [独立复核](../tests/test_lc_survey_followup.py) · [校验结果](validation/lc_evidence_survey_followup_20261225.json)

**新增四个月原文吨数，二月衔接值一致。** 根据第 246 节留存的[碳酸锂库存专栏](https://xny.mysteel.com/article/pa6978a110201aaaaa1.html)，重新获取五份网页和配图。每页正文对应一个自然月的中国冶炼厂家碳酸锂月度库存。6 月版能看到此前月份的柱形图，正文只列当月数字。因此逐月取库存正文，按观测月接续，2 月只算一次。5、6 月网页另有自动摘要，提取时跳过。

|库存月份与原文|页面显示时间|处理|
|---|---|---|
|[2026-02](https://xny.mysteel.com/a/26030415/1A9E4850BDCE5E6D.html)|03-04 15:58|与第 246 节对读|
|[2026-03](https://xny.mysteel.com/a/26040311/67773C3AE6E094B3.html)|04-03 11:31|新增|
|[2026-04](https://xny.mysteel.com/a/26050711/4180B19560B16218.html)|05-07 11:33|新增|
|[2026-05](https://xny.mysteel.com/a/26061511/61CC2311AACA4063.html)|06-15 11:00|新增|
|[2026-06](https://xny.mysteel.com/a/26070617/8D5B09E6C2143189.html)|07-06 17:12|新增|

2 月完整 HTML 的 SHA256 与上次不同。解析后的文章区、正文吨数、显示时间、网址及配图校验值均相同。两次的完整网页和哈希分别保留。页面显示时间均晚于观测月，不能作为当月已知信息，也无法确认历史页面从未被修改。

五张图的纵轴均为 15,000 至 45,000 吨，高度 918 像素。每图 14 根柱，相邻两版各重叠 13 个月，四组共 52 次同月柱高核对均一致。沿用前节的像素余量，柱高和纵轴跨度各留 ±3 像素，逐柱核对当期或历史原文。70 处均落在读图区间内。这些重复月份只用于检查回溯冲突，不能增加样本数。没有用图上读数填补或覆盖正文。

## 本机复核

登记时任务书原文件的 SHA256 为 `e7c64cc7096499856d8b58cff43bfe27eeda245cf1ef1da3e6eaa03fefb63f02`。公开校验另按统一换行核对。私档 `调查延续A/月度/late.csv` 沿用前节的 month、stock_mysteel、published、source_url、sha256 五列，末列对应本次原网页。逐柱对照留在 overlap.csv。

```powershell
$night = "$HOME/Desktop/组会/碳酸锂DSGE论文工作稿/改期与市场_20261225"
$a = "$night/调查延续A"
python -B -m tests.test_lc_survey_followup -v
python -B -m scripts.lc_evidence.survey_followup --prior "$night/调查扩展A" --raw "$a/原件" --out "$a/新复算"
python -B -m tests.test_lc_survey_followup --local "$night/调查扩展A" "$a/原件" "$a/新复算"
```

输出须用新目录。两次本机运行的两张私表和 audit.json 哈希一致。独立复核重新解析原文，按图内各柱中心线计数复查重叠。公开测试只检查登记与提取规则。本节不计算市场相关。
