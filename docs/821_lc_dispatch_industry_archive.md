# 821　长期产业、上市后报价和交付树各回答什么问题

[登记](../references/lc_evidence_dispatch_industry_archive_20261229.json) · [输入核验](../scripts/lc_evidence/dispatch_industry_archive.py) · [工作日与春节](../references/lc_industry_official_calendar_2020_2025.json) · [汇总](validation/lc_evidence_dispatch_industry_archive_20261229.json)

**先核实行业中持续出现的关系，再决定哪一个机制值得重解。** 三组资料的频率和信息时点不同。不能把相同月份叠加成更多观测。

|层次|采用的历史|可以检查什么|
|---|---|---|
|产业|2020 年 1 月至 2025 年 9 月，69 个水平、68 次变化|用前 55 个水平先检验早期方向和稳定性。再接 14 个月检查能否延续。前段止于 2024 年 7 月，早于交付评分的目标月|
|上市后期货|从次月、再下一月、第三月合约能够实际同时取价的 2023 年 12 月起|[825](825_lc_dispatch_industry_futures.md) 比较自然月之间的跨月价差。上市前不填期货报价，不假设已有场内对冲|
|原交付检验|2024 年 8 月至 2026 年 6 月，保留 2025 年 4 月缺口|22 个月、20 对相邻月。保持 D 的分支、两档复算、求解 1e−8 和四项联合 0.01 门槛。与长期层重叠 13 个月|

## 来源和计量

复用 [319](319_lc_emp_calendar.md) 和 [322](322_lc_emp_inputs.md) 的已签收月表，逐档核实工作簿指纹与归档列。全国碳酸锂总量与锂辉石、云母和盐湖三工艺合计分别保留。差额 46 个月为正，22 个月为零，1 个月为负，不能统一当作回收量。产量单列实物吨和日均实物吨，不能推断有效产能。正极磷酸铁锂产量和动力电池装车量分开，后者是终端线索，不能直接代替盐厂订单。

国产电池级现货和 SC6 各有 1,396 日报价。SC6 以同日汇率换成人民币再月均，2020 年 5 月 9 日缺同日汇率，匹配 1,395 日，不填前值。货币量用月度 CPI 环比链平减。沿用原表，不据此推算实际到厂成本。

[日历程序](../scripts/lc_evidence/dispatch_industry_days.py) 依政府通知处理调休、跨月补班和 2020 年延长假期。共 2,100 个自然日、1,435 个统一日历工作日、47 个春节假期日。企业可能连续运行，工作日数不能代替开工天数。

双档共用部分来源。哈希相同能核对输入和计算，不能视作独立数据源。后期修订过的月表用于历史诊断，未证明月初可见。模型的续期、识别和恢复验收仍独立保留。

~~~powershell
# 在授权工作稿中指定已有的本地实验目录，含核签的 A、B 两套输入
$lab = Join-Path $study 'Agent\联立复核_20261229'
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_basis --lab $lab --edition A
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_basis --lab $lab --edition B --publish
# 仅核对公开指纹与摘要，不能替代私有复算
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_basis
~~~
