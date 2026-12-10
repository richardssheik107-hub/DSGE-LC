# 2026-12-10 官方数据下载字段说明

国家统计局标准化表引自[国家统计局网站](https://www.stats.gov.cn/)。所有日期以来源所列报告日或报告月为准。候选数据独立于当前模型输入。

| 数据集 | 键与频率 | 原单位与转换 | 口径与版本 |
|---|---|---|---|
| 统计局价格指数 | month, series, measure，月度 | rate_pct 为官方表中的涨跌幅（%）。comparison_index = 100 + rate_pct，环比以上月为 100，同比以上年同月为 100 | 全国总 CPI、总 PPI、工业生产者购进价格及购进分项。measure 取 mom 或 yoy。季调未注明，保留发布表观察。release_date 保存可核对的发布日期，未辨识留空。vintage 为各月公开发布表；未标记为修订值或最终值。篮子基期按发布时口径，2020 年用 2015 基期，2021—2025 年用 2020 基期，2026 年起用 2025 基期；未构造统一定基水平序列 |
| UN Comtrade 碳酸锂 | month, flow，月度 | net_weight_kg 为 netWgt；net_weight_t = netWgt / 1000；primary_value_usd 为 primaryValue；qty 保留 qty_unit_code | 中国报告国 156，世界伙伴 0，HS 283691，C00，总运输方式 0，进口 M、出口 X 分开。保留 HS 版本、是否原始分类、是否报告及数量、净重估算标志。观测对应报告月份，接口未给出各条首次公布日或修订日 |
| 财政部国债曲线 | date, tenor，日度 | 年化到期收益率百分比，3M=0.25 年、6M=0.5 年、1Y=1 年 | 财政部历史查询页的 qxmc=1，记录接口原曲线名 ChinaBond Government Bond Yield Curve。保留来源日期（含有值的周末），不设季调，接口未标注逐条修订。日期为日终曲线日期，非独立公告时刻 |
| 外汇局人民币对美元中间价 | date，日度 | 源表为每 100 美元折人民币，除以 100 得人民币元/美元 | 外汇局发布、中国外汇交易中心提供。日期为中间价发布日。原文件历史表及当年查询分存，季调和逐条修订状态未注明 |
| 日频月度汇总 | month, tenor，月度，汇率 tenor 为空 | mean 仅对源表当月有效日取算术均值。last_observation 为最后一条源日期的值。以 n_source_dates、n_numeric 反映覆盖 | month_in_progress=true 为 2026-12 的截至下载日部分月，不当最终月末。无插值/补缺。中间价减 FRED EXCHUS 的差仅用两者已匹配的历史月份，两个序列口径不同 |

统计局 series 代码为本仓库的稳定标识，并非国家数据 API 目录号。中文指标名保留在 indicator_label。分项包括燃料动力、黑色金属材料、有色金属材料及电线、化工原料、木材及纸浆、建筑材料及非金属、其它工业原材料及半成品、农副产品、纺织原料。购进分项可用作宏观成本背景。

## 保存与复核

- raw_manifest.json 逐文件登记 SHA256、原始路径、源 URL、查询参数、本轮 HTTP 状态和时间（UTC）。此前获存原件的历史 HTTP 状态及下载精确时间不可补录，明确标记 retained_previous。规范 CSV 含原件哈希和相对路径。
- download_log.json 保留本轮批量查询各次 HTTP 尝试。connectivity_probes.json 保留入口探测。quality.json 记录范围、缺失月份、重复键、未报告的日期和异常筛查。
- local_only/ 存放国家统计局发布 HTML 和未经确认可再分发的其他原料、转换表。GitHub 只发布统计局数值摘录和来源、请求、哈希、校验元数据。完整 HTTP 响应和查询过程原件另存于本地下载暂存目录。
