# 837　把冶炼厂和下游月末实物库存向前追溯

[原十四个月](830_lc_dispatch_industry_supplement.md)向前补得 53 月。现在 2021 年 5 月至 2026 年 11 月有 67 个连续的刊载水平，2020 年 1 月至 2021 年 4 月仍缺 16 月。每月保留冶炼厂、下游和刊载合计，单位为实物吨。2021 年 5 月至 2022 年 12 月的通惠表为多来源合署，列为延伸段。2023 年 1 月起的 47 个月为主要核算窗口。

## 核实原刊和桥接

- [通惠 2023 年 10 月版](https://www.thqh.com.cn/A_UpLoad/upload_file/20231012142931_0258.pdf#page=16) 与 [2024 年 6 月版](https://www.thqh.com.cn/A_UpLoad/upload_file/20240627132924_5410.pdf#page=16) 等覆盖早段。2023 年 8 月存在两套各自闭合的印数，全程分别计算，不取平均。2023 年 8→9 月只有后一个版本能由同一原刊给出两端。
- 2024 年 7 月东亚有异页合计少印 8,000 吨。保留错误原数供追踪，采用 9 月 1 日版第 22 页闭合三项，分项与其他印次相同。允许因整数显示而产生的一吨总分差，全窗各版五次。
- 2025 年 9→10 月的接缝由四份中信建投 PDF 逐一核对。见 [1 月版第 16 页](https://pic-test-gjmetal-1324067834.cos.ap-shanghai.myqcloud.com/newsv2/f3a99b922cbd4b69be1c6d26b287112620260127030020.pdf#page=16)、[4 月版第 16 页](https://pic-test-gjmetal-1324067834.cos.ap-shanghai.myqcloud.com/newsv2/36a3e702983e4906ad65cbed91d21dc020260421190013.pdf#page=16)和[6 月版第 12 页](https://pic-test-gjmetal-1324067834.cos.ap-shanghai.myqcloud.com/newsv2/83085bf613c9436392da0112088239da20260623053013.pdf#page=12)。这些是后续印次，不能据此认定当时可见。

66 对相邻月中，按 2023 年 8 月早版选取，有 52 对能由同一份原 PDF 同时核对两端三项。后版为 53 对。其中主窗 46 对分别有 32、33 对。后版仍有 13 对需要跨刊，分别是 2024 年 5→6 月至 11→12 月、2026 年 5→6 月至 10→11 月。索引片段和历史图没有替代原表数字。

读入时核验五个清单和 78 个不同的签名原件或索引快照。同份原件的两套读取过程输出一致，只计算一次。没有将月表下游改称正极企业耗用，也未接入全环节、周度货权或仓单。资料留在授权目录。

```powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_stock_balance --lab "$lab"
```

包含 [#838](838_lc_dispatch_industry_stock_balance.md)。目录沿用 #830。无参数验公开摘要。[登记](../references/lc_evidence_dispatch_industry_stock_history_20261229.json) · [源表检查](validation/lc_evidence_dispatch_industry_stock_history_20261229.json)
