# 钢联登录核验与第二版资料 · 2026 年 12 月 26 日

[原始版本说明](../README.md) · [专题变化](survey_coverage.csv) · [统计月与来源状态](month_coverage.csv) · [复核程序](../../../scripts/lc_evidence/delivery_vintage.py) · [档案指纹](../../../docs/validation/lc_evidence_delivery_vintage_20261226.json)

本版保留首版数据，按 12 月 25 日晚的人工登录核对记录升级来源。首版有 181 条调查记录，拆成 335 个指标值。指标对应的来源、统计日期、计划月、单位、数值及样本数未改变。变动涉及 56 个证据标记和 9 处备注。12 月 26 日上午的复测无新增记录。

|核对项目|早期版本|本版|
|---|---:|---:|
|有正文依据的记录，含人工核对|105|129|
|仅有其他报告佐证|3|0|
|仅有摘要|72|51|
|原文疑点|1|1|
|进入后续筛查的来源数|98|120|
|进入后续筛查的指标值|179|233|

24 份新增正文核对中有 21 份原为摘要，另 3 份是 2026 年 9 至 11 月冶炼厂月库存。后者的原研报佐证保留在第二版私有月度表中。其主要库存字段现在按登录核对记为 `manual`。依据页面标注时点，11、12 月排产公告前可查的最新库存月分别由 8 月更新到 9、10 月。12 月仅有计划。可比价格、原生产量、厂库和期货的原联合窗口仍截至 6 月。

新增筛查的 54 项包括 28 项周库存分项、12 项工艺成本与利润、6 项磷酸铁锂实产与排产、3 项冶炼厂库存、贸易商和港口原料各 2 项、1 项碳酸锂耗用。8 月耗用首次可见时间未确定，10 月 16 日至 11 月 1 日发运覆盖 17 天，两项均保留原表并排除在本次新增筛查之外。贸易商持有量可能包括代持，厂库、贸易商和终端库存不能当作相同货权。一个频道受限的公告属于剩余 51 条摘要，其余 50 条本次没有重读。

## 读取与复核

公开索引不含供应商逐条数据。检查的是保存的登录抄录、第一版资料及 19 页签工作簿，没有保存受限网页全文，不能据此证明首次发布版本。授权目录下的 `baseline` 包含原 51 张表及首版回执，`login_review` 包含签名文件与复测记录，`10_surveys` 保存本版十张专题表、排产兑现、同日成本、长表、筛查表和变更清单。`calendar.csv` 保留 264 行月历。逐项核对后才能使用，不能将最新口径倒推为当时可得信息。

~~~powershell
python -B -W error -X utf8 -m scripts.lc_evidence.delivery_vintage
python -B -W error -X utf8 -m unittest -q tests.test_lc_delivery_vintage
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -m scripts.lc_evidence.delivery_vintage --dest "$study/数据归档_20261226/归档$v"
  if($LASTEXITCODE){throw 'verify'}
}
python -B -W error -X utf8 -m scripts.lc_evidence.delivery_vintage --study "$study" --dest "$study/数据归档_20261226/复核_$([guid]::NewGuid())"
~~~

最后一条从授权原件另建档案，要求本地保存原工作表、官方原件和核对版本。旧索引和旧版分析的引用路径不变。
