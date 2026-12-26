# 钢联归档的披露时点复核

同一调查可能同时有页面标示时间、网页结构化发布日期和最后修改日期。只按标题时间排列可能提前使用后来存档的内容。以 [12 月 26 日归档](validation/lc_evidence_delivery_vintage_20261226.json) 为底稿，离线核对 181 篇调查对应的 335 个指标。原始数值、历史日历和证据分级均保留，另存一份逐篇日期对照。

## 如何使用

- [核查口径](../references/lc_evidence_delivery_clock_20261226.json)与[汇总证书](validation/lc_evidence_delivery_clock_20261226.json)只含方法、数量和指纹。私有 `clocks.csv` 每篇一行，含页面链接、主题、统计期、可选的区间终日与次月目标月、证据等级和日期字段。计划与当月调研量同篇刊载，两者对应的月份分别读取 `plan_month` 和 `period`。
- 页面标题时分记为 `shown`。独立读取 JSON-LD 的 `published`、`modified`，网页元标签 `meta`、网址日期 `url_day` 和实际抓取时间 `capture`。按北京时间比较，缺失字段留空。与标题比较时以分钟为准。所有网页标题时间均与存档表格一致。
- `conservative` 取标题、可得结构化时点和元标签中最晚者，网址日期更晚时延至该日日末。`safe_day` 为对应自然日，用于只允许严格随后日期使用该消息的敏感性核查。事后抓取及登录核验日期另计。两条时间线都不能证明终端用户第一次可见的时刻，故 `first_seen_verified` 全为 0。
- 本地用 `scripts.lc_evidence.delivery_clock.inputs(study, 'A')` 或 `'B'` 获取按来源网址索引的字典。输入为工作稿根目录的 Path，返回值为 CSV 字符串。筛选表以 `screened == '1'` 标识，本次登录证据升级以 `upgraded == '1'` 标识。使用前核验对应证书和私表指纹。

## 核查结果

|范围|篇数|结构化日期缺失|发布日期与题头跨日|修改日期与题头跨日|保守对照推迟至另一天|其中跨月|
|---|---:|---:|---:|---:|---:|---:|
|全部|181|19|12|36|39|23|
|正文筛选|120|18|11|28|31|17|
|本轮证据升级|24|0|0|3|3|0|
|升级且入筛选|22|0|0|2|2|0|

各行有重叠，不能相加。162 篇同时有发布和修改字段，其中 162 篇的 `meta[name=publish]` 均与最后修改时间相同。用该标签直接读取首发时间会混入后续维护的时间。19 篇缺少结构化日期，仍保留元标签供敏感性检查。不能据此断定发生过数值修订。

对两类生产调查，分别有 11 份次月计划，最后一期没有后续调研实绩可配。只比较 10 对可配月份，按题头，磷酸铁锂和碳酸锂分别有 10 和 3 次早于目标月开始。按保守日期分别为 9 和 2 次。这个差别说明事前信息集依赖版本假设。比较只涉及披露时间，不更新[第 351 节](351_lc_emp_steel_demand.md)和[第 355 节](355_lc_emp_steel_timing.md)历史版本中的样本或结论。

## 复核方法

[提取程序](../scripts/lc_evidence/delivery_clock.py)核验来源索引及原页面 SHA256 后离线解析，两批归档得到逐字节一致的逐篇表和证书。[独立核验](../tests/test_lc_delivery_clock.py)用另一种文本解析方法读取 181 篇原始页面及 335 行指标配期，复核上述汇总。受限正文未下载或重新访问。核验范围仅覆盖本地存档的日期字段和录入记录。

```powershell
python -B -X utf8 -W error -m unittest tests.test_lc_delivery_clock -v
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_clock
# 授权本机，$study 指向工作稿根目录。重建时另开目录。
$dir = Join-Path $study '数据归档_20261226'
foreach ($label in 'A','B') {
    $dest = Join-Path $dir ("时点复算_" + $label + "_" + [guid]::NewGuid())
    python -B -X utf8 -W error -m scripts.lc_evidence.delivery_clock --study "$study" --archive "$dir/归档$label" --dest "$dest"
}
# 独立复核读取已归档的两份披露时点 A/B。
python -B -X utf8 -W error -m tests.test_lc_delivery_clock --local "$study"
```
