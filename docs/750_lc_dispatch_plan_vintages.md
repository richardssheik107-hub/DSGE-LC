# 750　扩样和公告措辞能解释排产偏差吗

[原 22 月比较](733_lc_dispatch_forecast.md) · [核验规则](../references/lc_evidence_dispatch_plan_vintages_20261229.json) · [公开汇总](validation/lc_evidence_dispatch_plan_vintages_20261229.json) · [复算程序](../scripts/lc_evidence/dispatch_plan_vintages.py)

**三次明确扩样，改用公告单列的原样本实产后，实产相对前期排产的偏离方向均保留。** 2025 年 2 月的实产环比却从增变减。扩样会改变对生产走势的判断，单靠扩样仍解释不了这些计划偏差。

|目标月|扩样后实产比原计划|原样本实产比原计划|实产比上月，扩样后 / 原样本|
|---|---|---|---|
|[2024 年 5 月](https://xny.m.mysteel.com/a/24061111/78DF62C253F6A468_abc.html)|高|高|增 / 增|
|[2024 年 11 月](https://xny.m.mysteel.com/a/24120621/11DE1E1FBEFF6D78_abc.html)|高|高|增 / 增|
|[2025 年 2 月](https://xny.m.mysteel.com/a/25030720/E6ADDEB29DAB1120_abc.html)|低|低|增 / 减|

表内方向在各项刊载末位上下半单位内均确定。首行属于[前段补采](../data/catalog/20261228_joint/README.md)，不加入原 22 个月。扩样后与原计划的跨样本比较只显示错配影响。原样本列沿用公告说明，缺少逐厂名单。下一月须另配同范围计划和实产，不能把原样本计划拿去对扩样后的实产。

[2025 年 5 月](https://xny.m.mysteel.com/a/25061016/1C0620B359D371FE_abc.html)的实产只印到整数万吨，按半个显示单位处理，实产与计划的区间相交。[此前公告](https://xny.m.mysteel.com/a/25050917/B6B3438D1FE9F72E_abc.html)的排产环比和两个刊载水平也无法同时相容。保留该月，执行偏差方向记为不确定。

## 相似说明不能当作独立佐证

- 2025 年 8 月，[计划](https://xny.mysteel.com/a/25080817/936C058E3A742DA4.html)已有四川投产及复产预期，[实产](https://xny.m.mysteel.com/a/25090417/2A40AD286157B0AE_abc.html)高于计划。9 月的[实产公告](https://xny.m.mysteel.com/a/25100111/59D6663672A5CF92_abc.html)也沿用较长的计划说明，实产却低于计划。
- 2026 年 3 月，[月初计划](https://xny.mysteel.com/a/26030121/048A73E40B052BE1.html)与[月底实产](https://xny.mysteel.com/a/26033120/65FBBDE3D433ADD7.html)关于辉石复工、代工与云母的说明，去掉首句、空格和标点后完全相同。实产高于上月而低于计划。6 月实产公告提及上调，相比前一期刊载的计划却偏低，未证实文字所指的计划版本。

沿用原评分 22 对公告，21 对首句之后双方均有至少 20 个可比字符。5 对有至少 20 个连续相同字符，实产高于排产 2 次、低于排产 3 次。2025 全年 12 对中 11 对文字可比，另 1 对是 3 月排产段去首句后没有余文。全年核对包含原评分排除的 4 月。文本重合不能判断调查是否独立。缺少同版、同样本的各工艺计划和实产时，无法把总偏差分摊到工艺。

公开命令只验签名、汇总关系和合成示例。本地命令需已授权的研究目录与 BeautifulSoup，按两份签收表回查同一批公告。只读正文，未读取正文外链图片。未改动原评分和估计。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_plan_vintages
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_plan_vintages
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_plan_vintages --study "$study"
~~~
