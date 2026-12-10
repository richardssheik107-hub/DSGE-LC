# 月度数据接口与本轮数据补充

当前DSGE按月建模。现行模型、参数和数据计划见：
- [基准与稳态](../docs/12_baseline_and_steady_state.md)
- [产业参数依据](../docs/13_parameter_evidence.md)
- [月度观测与识别](../docs/14_data_and_identification_plan.md)
- [2026-12-10数据补充与校准计划](../docs/15_data_acquisition_and_calibration_20261210.md)
- [33项参数账本](../model/calibration/parameter_ledger_20261204.json)

## 当前数据状态

历史归档曾登记2020-01至2025-09的69个月Data Freeze v1，但原始工作簿不在当前主分支的数据目录。恢复时需使用原始授权导出和原始转换代码重新核验。本仓库不把旧版冻结摘要视为已接入现行DSGE。

本轮新增公开观察位于 `data/public/company_observations_2025_2026H1.csv`，包括永兴材料2025年产销存和成本结构、天齐锂业2025年基地产品与名义产能、2026年上半年电池行业辅助指标。它们用于项目/年度口径核对，不替代月度结构样本，也不构成行业参数估计。

## 数据模板

- `templates/observations_long_template.csv`：长表观测，适合价格、产量、宏观、贸易等序列。
- `templates/firm_costs_template.csv`：企业/工艺成本与产量。
- `templates/project_events_template.csv`：逐产线建设、试车、首次合格产品和爬坡事件。
- `templates/futures_daily_template.csv`：逐合约行情、到期日和规则。
- `templates/inventory_template.csv`：分环节实物库存和统计口径。

## 校验

把填好的文件复制为对应的 `data/intake/` 文件名，再运行：

```bash
python scripts/validate_data_intake.py --input data/intake/observations_long.csv --kind observations
python scripts/validate_data_intake.py --input data/intake/firm_costs.csv --kind firm_costs
python scripts/validate_data_intake.py --input data/intake/project_events.csv --kind project_events
python scripts/validate_data_intake.py --input data/intake/futures_daily.csv --kind futures_daily
python scripts/validate_data_intake.py --input data/intake/inventory.csv --kind inventory
python -m unittest discover -s tests -p "test_data_intake.py" -v
```

脚本只做结构与基本逻辑检查，不插值、不填充、不自动转换频率、不推断缺失值。付费或授权原始数据留在本地；GitHub仅提交经许可的公开数据、模板和元数据。


本轮数据包的校验摘要见[验证记录](../docs/validation/data_intake_20261210.json)。


## 用户上传原始工作簿后的恢复结果（2026-12-10）

已从用户提供的SMM锂钴行业工作簿和动力电池联盟工作簿提取69个月（2020-01至2025-09）的四变量月度产业面板。数据与口径说明见[恢复审计](../docs/17_core_data_recovery_20261210.md)。

- [69个月恢复面板](recovered/core_monthly_panel_2020-01_2025-09.csv)
- [恢复审计](../docs/17_core_data_recovery_20261210.md)

注意：旧版Data Freeze v1还包含USD/CNY月均。本轮附件没有汇率原始序列，因此当前恢复的是69个月四变量产业面板，不是原样恢复完整五变量冻结版。原始XLSX保留在对话附件中；本次GitHub提交的是提取后的CSV与审计，不是XLSX二进制。


### 2026-12-10汇率补充

已从FRED EXCHUS月度数据补入2020-01至2025-09的69期汇率，单独文件和合并面板均已提交。FRED EXCHUS是美国联储G.5日度汇率月均，不是CFETS/PBOC中间价，使用前需与历史Data Freeze v1汇率定义核对。


## Re-extract supplementary SMM sheets

Run locally against the supplied licensed workbook:

```bash
pip install pandas openpyxl
python scripts/extract_smm_workbook.py --input "钴锂小金属行业周度数据库-20251016.xlsx" --out data/recovered/smm_supplement
```

The extraction manifest for the verified run is [here](../references/smm_extraction_manifest_20261210.json). It records the source workbook SHA-256 and per-output fingerprints. Do not commit licensed raw vendor workbooks or redistribute them outside the permitted license.


## 2026-12-10 免费官方数据补充

- [工信部2026H1行业观察](public/miit_industry_2026H1.csv)：半年度官方数据，不替代月度观测。
- [免费权威数据获取指南](../docs/19_free_public_data_acquisition_guide_20261210.md)：NBS、海关、UN Comtrade、中债、GFEX、工信部、联盟及FRED入口。


本地Codex公开数据下载任务见[任务书](../docs/20_codex_public_data_download_task_20261210.md)。

## 2026-12-10 公开数据下载结果

[执行与验收审计](../docs/20_public_data_download_audit_20261210.md)记录实际覆盖及失败原因。国家统计局总指数和购进价格分项覆盖 2020-01 至 2026-11。财政部国债曲线、外汇局中间价和 UN Comtrade 世界伙伴月度交叉核验数据按保留权限存放本地。海关官方分伙伴导出仍待取得。
