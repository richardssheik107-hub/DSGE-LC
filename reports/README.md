# 组会汇报与计算工作稿

当前组会入口是12月4日稿，初稿完成于12月1日，12月2日修订。正文延续11月26日的写法，集中说明基准设定、稳态关系、经营成本冲击和参数依据，不展示数值IRF。

| 材料 | 正文 | Word | 内容与用途 |
|---|---|---|---|
| 12月4日组会汇报 | [Markdown](2026-12-04_weekly_dsge/meeting_report_20261204.md) | [可编辑版本](2026-12-04_weekly_dsge/meeting_report_20261204.docx) | 当前汇报；基准、稳态、成本传导和产业参数依据 |
| 11月26日精简修订稿 | [Markdown](2026-11-26_weekly_dsge/meeting_report_20261126_revised.md) | [可编辑版本](2026-11-26_weekly_dsge/meeting_report_20261126_revised.docx) | 与用户提供的11.26内容衔接；中期意见和DSGE方程修改，补入全文下载链接 |
| 11月26日计算工作稿 | [原Markdown](2026-11-26_weekly_dsge/meeting_report_20261126.md) | [原Word](2026-11-26_weekly_dsge/meeting_report_20261126.docx) | 保留原先较完整的计算说明和图，便于追溯；不是精简后的组会稿 |

精简稿只重建11.26这一节，未将用户的累积组会Word或未发表组内论文上传。原计算稿、图表和失败投影记录保持原有内容。更早的旧规范和实验仍由[历史归档](../archive/2026-11-26_pre_dsge/README.md)统一保存。

## 配套材料

[12月4日材料说明](2026-12-04_weekly_dsge/README.md)列出本次完成的工作和对应证据。[参考资料入口](../references/README.md)给出可下载全文、版本和定位页；下载核验与文稿生成指纹分别记录。

两份当前文稿可以从审核后的Markdown重建：

```bash
python scripts/build_meeting_reports.py
```

可用`--date 20261126`或`--date 20261204`只重建一份。生成依赖见[requirements-report.txt](../requirements-report.txt)，另需Pandoc及中文字体。Word采用原生可编辑公式；发布前要重新渲染并查看每页。旧计算稿继续使用原有的`build_weekly_report.py`和`plot_stochastic_results.py`，不由新脚本覆盖。
