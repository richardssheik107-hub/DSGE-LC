# 12月11日组会材料

准备日期：2026年12月10日。当前正文：[Markdown](meeting_report_20261211.md)；汇报文件：[可编辑Word](meeting_report_20261211.docx)。

本稿沿用用户累计组会文件中12月4日部分的结构、语言和版式，接续上周的成本测度任务，集中讲两项工作：

1. 恢复2020年1月至2025年9月、69个月的产业月度资料，并补入汇率形成五类核心序列，继续使用前期研究的数据基础。
2. 补充统计局价格指标、中债国债收益率、外汇局汇率和部分碳酸锂贸易数据，说明价格平减、币种转换、利率参照与物量核对的用途。

资料覆盖截至12月10日。核心共同样本仍为69个月；新增公开资料分别保留实际起止日期。现货电池级报价、碳酸锂总产量和电池装机量保留各自口径，FRED汇率与CFETS中间价分列，12月部分月单独标注。

本周报告不列成本代理回归和局部响应的数值结果。相关工作继续保存在12月10日研究记录中；报告所述进展为数据准备，后续安排是核对成本项目、计价月份和参数依据。

## 数据证据

| 主题 | 来源与核验 |
|---|---|
| 核心历史样本 | [恢复记录](../../docs/17_core_data_recovery_20261210.md)、[原工作簿复算](../../references/core_panel_verification_20261210.json) |
| 原面板汇率 | [FRED逐月核对](../../references/fred_verification_20261210.json) |
| 公开数据范围 | [下载与覆盖记录](../../docs/20_public_data_download_audit_20261210.md)、[质量核验](../../data/public_downloads/quality.json) |
| 月度匹配与平减 | [12月10日整理记录](../../docs/23_data_integration_progress_20261210.md)、[月度观测核验](../../docs/validation/monthly_observations_20261210.json) |

正文末尾列出官方可访问的原始入口。报告中的期间和记录数以本项目已经取得并核对的资料为准，不将查询入口可访问等同于取得全部历史数据。

## 文稿生成与保存

```bash
python scripts/build_data_meeting_report_20261211.py
python scripts/build_data_meeting_report_20261211.py --check
python scripts/check_repository.py
```

生成程序从本目录Markdown重建Word，沿用原公开稿的排版函数，记录正文、生成程序、Word和支持证据的SHA-256。样式、两张表和11个原生超链接列在[文稿清单](document_manifest.json)。文档发布前已渲染检查。

用户的累计组会稿由12月4日原文件另存后追加新节，单独交付；仓库只发布本周新增部分。11月26日、12月4日旧稿及其生成脚本保持原有内容。
