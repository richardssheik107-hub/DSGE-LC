# 核心数据恢复审计（2026-12-10）

## 1. 本次恢复范围

用户已明确允许恢复原项目核心数据。本次检查当前 `main` 分支、历史归档目录、旧版数据字典、Data Freeze v1 说明、旧版数据处理脚本和用户 Library 中可访问的历史文件。

目标是恢复原研究使用的五变量月度核心面板：
- SMM 国产电池级碳酸锂 99.5% 现货日评估价，聚合为月均；
- SMM 中国碳酸锂实际月产量；
- SMM SC6 Li2O CIF China 日价格，聚合为月均；
- 中国动力电池当月装车量；
- USD/CNY 日汇率，聚合为月均。

旧版数据字典记载的 Data Freeze v1 为2020-01至2025-09，共69个月；其主结构测量集 OBS_MIXED4 为2021-01至2025-09，共57期。该历史记录是恢复目标和定义依据，不是本轮已重新读取的原始数据。

## 2. 已检查的位置与发现

### 当前主分支

当前主分支 `data/` 仅包含README、2025年度/2026H1公开低频观察和数据模板。没有找到：
- `data/raw/commercial/manual/钴锂小金属行业周度数据库-20251016.xlsx`
- `data/raw/commercial/manual/动力电池行业数据库-20260323.xlsx`
- SMM现货日频原始导出；
- SMM月度产量原始导出；
- SMM SC6日频原始导出；
- Data Freeze v1的69行核心CSV及对应原始转换输出。

### 历史归档

`archive/2026-11-26_pre_dsge/legacy_before_equation_restart/` 保留了：
- `docs/data_dictionary.md`：明确69个月Data Freeze v1的定义、来源、单位、聚合和缺口；
- `docs/public_data_acquisition_report.md`：记录截至2026-06的公开辅助数据状态和SMM尾部缺口；
- `scripts/data/industry_common.py`：记录两份商业Excel原始文件名及预期本地路径；
- `scripts/data/build_industry_monthly.py`：保留日频价格月均、产量和电池装车数据的旧转换规则；
- `scripts/data/build_core_monthly_panel.py`：保留五变量面板合并和最长完整样本规则；
- 其他公共数据采集、清理、审计脚本。

归档中的 `data/` 目录没有包含原始Excel或已处理核心CSV。Git树检索没有发现这两份Excel文件。旧脚本说明这些文件是“manually supplied industry workbooks”，并非可从公开网页自动无损重建的文件。

### 用户可访问的Library

对Library进行语义搜索和电子表格文件列表检查，未找到上述两份行业Excel或核心月度CSV。当前可访问的Library电子表格只有一份与本项目无关的检查单。

## 3. 恢复结论

**本轮未能恢复69个月的SMM核心面板原始数值。** 原因不是缺少恢复授权，而是当前Git跟踪树和可访问Library中没有对应的原始商业工作簿或核心CSV。

不能从旧版数据字典、摘要统计、图表或历史SHA256反推出69个月的原始逐期数值。也不能用公开搜索到的零散报价、新闻表格或Mysteel序列冒充SMM canonical series。

本次恢复工作已完成到：
- 核实准确的历史变量定义、频率、单位、月度聚合规则和Data Freeze v1样本范围；
- 找到旧转换脚本和两份原始工作簿的预期文件名；
- 确认原始工作簿不在当前Git树或可访问Library；
- 保留并更新公共数据模板、来源登记和入库校验程序。

## 4. 恢复所需的最小原始文件

请将以下原始文件放回本地工作目录或上传到本对话：
1. `钴锂小金属行业周度数据库-20251016.xlsx`
2. `动力电池行业数据库-20260323.xlsx`

如果这两份Excel不是当时Data Freeze v1实际使用的最终版本，请提供当时生成的：
- `lc_spot_daily.csv`
- `lc_output_monthly_raw.csv`
- `spodumene_price_daily.csv`
- `battery_install_monthly_raw.csv`
- 如有，`core_monthly_panel.csv`、原始manifest及SHA256记录。

仅上传核心CSV也可以开始恢复；但必须保留来源、原始日期、单位、提供商、质量标记和聚合规则。若只有最终69行面板而无原始日频文件，能够恢复分析面板，不能重新审计日频月均。

## 5. 取得原始文件后的恢复流程

1. 对原始文件计算SHA256，与历史冻结值及来源登记比对；
2. 使用旧版脚本和数据字典核对sheet、列名、日期、单位和供应商定义；
3. 重新构造日频价格的月算术均值，记录有效报价天数和覆盖率；
4. 产量和装车量按当月实际流量处理，不将累计YTD误作月流量；
5. 合并五变量，检查2020-01至2025-09是否69期完整且无内部缺失；
6. 对照历史Data Freeze v1哈希 `9146B3C858AA0F1BE5FA59720B0446515F0A21C60FA032712F76DD248AEAB7F5`。若哈希不一致，先逐变量对账，不覆盖历史版本；
7. 单独生成新的恢复版本及审计报告；经核对后才标记为当前DSGE观测候选。

## 6. 可恢复的公开辅助数据

历史归档记录了可通过公开渠道重建的部分辅助数据，包括USD/CNY（FRED DEXCHUS备用源）、UN Comtrade HS 283691贸易、NBS CPI/PPI、NEV产销和ChinaBond国债曲线。旧采集脚本已保存在归档目录。它们可按旧规则重新采集，但不替代SMM现货、产量和SC6核心数据，也不能自动满足DSGE观测方程所需的产品/工艺匹配。

## 7. 当前状态

- 69个月Data Freeze v1原始值恢复：BLOCKED_MISSING_SOURCE_FILES
- 历史定义、转换规则及恢复脚本定位：COMPLETED
- 公共低频公司观察与数据模板：AVAILABLE
- SMM核心数据重新采集：需要用户提供原始商业工作簿或授权导出
- 行业参数校准与真实估计：尚未开始

本审计不改变现行DSGE方程和任何合成参数。
