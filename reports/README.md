# 组会汇报与计算工作稿

当前组会入口是12月11日稿，完成于12月10日。正文接续上周经营成本冲击的数据需求，重点说明历史核心数据恢复和权威公开数据补充。12月4日与11月26日文稿保留为对应周次的记录。

| 材料 | 正文 | Word | 内容与用途 |
|---|---|---|---|
| 12月11日组会汇报 | [Markdown](2026-12-11_weekly_dsge/meeting_report_20261211.md) | [可编辑版本](2026-12-11_weekly_dsge/meeting_report_20261211.docx) | 当前汇报；69个月核心数据恢复、公开辅助数据及研究用途 |
| 12月4日组会汇报 | [Markdown](2026-12-04_weekly_dsge/meeting_report_20261204.md) | [可编辑版本](2026-12-04_weekly_dsge/meeting_report_20261204.docx) | 月度基准、稳态、成本传导和产业参数依据 |
| 11月26日精简修订稿 | [Markdown](2026-11-26_weekly_dsge/meeting_report_20261126_revised.md) | [可编辑版本](2026-11-26_weekly_dsge/meeting_report_20261126_revised.docx) | 与用户提供的11.26内容衔接；中期意见和DSGE方程修改，补入全文下载链接 |
| 11月26日计算工作稿 | [原Markdown](2026-11-26_weekly_dsge/meeting_report_20261126.md) | [原Word](2026-11-26_weekly_dsge/meeting_report_20261126.docx) | 保留原先较完整的计算说明和图，便于追溯；不是精简后的组会稿 |

精简稿只重建11.26这一节，未将用户的累积组会Word或未发表组内论文上传。原计算稿、图表和失败投影记录保持原有内容。更早的旧规范和实验仍由[历史归档](../archive/2026-11-26_pre_dsge/README.md)统一保存。

## 配套材料

[12月11日材料说明](2026-12-11_weekly_dsge/README.md)列出数据覆盖证据、官方来源和本周稿的生成入口。本周单独稿与用户累计稿中的新增部分内容一致；用户的累计Word不在仓库公开。

[12月4日材料说明](2026-12-04_weekly_dsge/README.md)列出本次完成的工作和对应证据。[参考资料入口](../references/README.md)给出可下载全文、版本和定位页；下载核验与文稿生成指纹分别记录。

12月11日稿可单独重建或只读核验：

```bash
python scripts/build_data_meeting_report_20261211.py
python scripts/build_data_meeting_report_20261211.py --check
```

此前两份文稿可以从对应Markdown重建：

```bash
python scripts/build_meeting_reports.py
```

可用`--date 20261126`或`--date 20261204`只重建一份。生成依赖见[requirements-report.txt](../requirements-report.txt)，另需Pandoc及中文字体。Word采用原生可编辑公式；发布前要重新渲染并查看每页。旧计算稿继续使用原有的`build_weekly_report.py`和`plot_stochastic_results.py`，不由新脚本覆盖。
