# DSGE-LC 碳酸锂期现货市场的随机均衡研究

**12月4日组会材料已整理为基准设定、稳态关系、经营成本冲击传导和参数依据。** 初稿于12月1日完成，12月2日依照上周组会稿修订。主要参考仍为组内生猪论文；原LC研究中的建设、爬坡、调产、库存、预定采购和期货风险分担继续保留。现行模型为 `LC_DSGE_EQCHAIN_20261126`，完整规范为E01—E40。

已有计算包括合成确定性锚和选定分支的局部一阶随机解。此次增加稳态解析复核、33项参数账本、产业项目事件和数据口径，经济核心与参数默认值保持原有版本。行业校准和真实数据估计仍未完成。

## 本周组会与阅读入口

先读[12月4日组会汇报](reports/2026-12-04_weekly_dsge/meeting_report_20261204.md)，可下载[Word版](reports/2026-12-04_weekly_dsge/meeting_report_20261204.docx)。正文沿用之前组会的语言，围绕谁生产、谁付款、今天的选择怎样影响以后展开，本次不展示数值IRF。

[11月26日精简修订稿](reports/2026-11-26_weekly_dsge/meeting_report_20261126_revised.md)及其[Word版](reports/2026-11-26_weekly_dsge/meeting_report_20261126_revised.docx)同步保存，内容与用户提供的11.26版本衔接，补入可下载全文链接。原来含运算结果的11.26文档继续作为计算工作稿保留。日期、版本与生成入口见[报告目录](reports/README.md)。

| 顺序 | 文档 | 内容 |
|---|---|---|
| 1 | [12 基准与稳态](docs/12_baseline_and_steady_state.md) | 四主体收支、投用时点、投资与能力关系、零库存的条件 |
| 2 | [13 产业参数依据](docs/13_parameter_evidence.md) | 永兴、天齐等项目事件；建设、爬坡、折旧及投入单位 |
| 3 | [14 数据与识别准备](docs/14_data_and_identification_plan.md) | 成本代理、月季频转换、数据字典和冲击识别顺序 |
| 4 | [参数账本](model/calibration/README.md) | 全部33项代码字段的现值、证据状态、单位和校准目标 |
| 5 | [06 完整方程链](docs/06_equation_chain.md) | 原E01—E31修订与E32—E40一般均衡连接 |
| 6 | [07 冲击传导](docs/07_shock_transmission.md) | 生猪参考与LC入口、随机预期和传导关系 |
| 7 | [08 原31组继承表](docs/08_legacy_equation_map.md) | 保留的产业时点、重新推导的需求与定价 |
| 8 | [10 近年文献依据](docs/10_recent_literature.md) | 近期原始研究与新关系式的对应，以及公开全文版本 |
| 9 | [09 随机计算](docs/09_stochastic_computation.md) | 已有局部RE、组合与响应记录；原条件误差及失败候选 |
| 10 | [11 冲击审计](docs/11_shock_audit.md) | 创新幅度、条件均值、抵押激活和零风险头寸退化 |
| 11 | [03 结构选择](docs/03_dsge_blueprint.md) | 所有权、市场边界和计算分支 |
| 12 | [04 实现记录](docs/04_implementation_plan.md)与[05 数据与验证](docs/05_validation_and_data.md) | 实现历史、复算入口及验证要求 |

[02组内文献对齐](docs/02_group_paper_alignment.md)和[01版本审计](docs/01_repository_audit.md)保存来源与迁移依据。机器入口为[项目状态](project.json)、[方程索引](model/dsge_specification.json)及[文献登记](references/library.json)。

## 本次补齐的基准与参数工作

从原建设和爬坡递推得到

$$
\bar K^e=\left[\sum_{a=0}^{R-1}g_a(1-\delta)^a+
\frac{(1-\delta)^R}{\delta}\right]\bar J.
$$

它区分了有效能力与投用后的名义能力；只有无爬坡损失时，才可直接使用相应的$\bar J=\delta\bar K^e$。新检查以36组建设、爬坡和折旧组合对照单项目能力路径与队列转移，同时复核稳态账户、投资价值、采购份额和库存条件。[本次证据](docs/validation/baseline_20261204.json)

参数工作登记了9条产业原始来源、11项项目事件，并为每项现有参数明确单位、当前合成数值和将来拟匹配的观测。公司财报中的折旧费用、预算资本开支和会计转固日期分别处理；成本冲击持续性与幅度需要同口径成本资料，不能用现货价格的自相关直接替代。

两份汇报引用的7份全文均在12月1日实际下载检查，正式发表版和作者稿分别标明。[可下载来源与核验记录](references/README.md)

## 已有随机计算记录

| 对象 | 已有结果及范围 |
|---|---|
| 确定性锚 | 全部原始条件最大残差约2.22e-16；检验会计、技术和时点 |
| 局部随机RE解 | 17个有效状态、16个一阶控制；方程最大残差1.11e-14 |
| 动态根 | 17个稳定或中性根，其中3个财富单位根；不宣称遍历平稳 |
| 期货头寸 | 领先的二阶SDF协方差条件选择零阶I/D/F头寸约(0.135683, −0.094731, −0.040952)；不是完整二阶政策 |
| 冲击响应 | 四个创新、0—36月；主图采用σ=0.001，原配置σ=0.01作幅度敏感性 |
| 抵押与库存 | κ在当前松弛局部分支无一阶响应，库存仍为0；不据此推论全状态域 |
| 原非线性核验 | σ=0.001时148点评估最大残差3.6896e-5，均未达到1e-8；σ翻倍误差约四倍，符合一阶截断特征 |
| 非线性投影尝试 | 配点原残差约1.89e-7，但动态谱半径3.4156；随机路径第3月的16个后继全部违反抵押约束，候选被拒绝 |

一阶随机政策和IRF是已完成的计算；它们不能作为非线性风险溢价、福利或中国市场预测。原条件误差检查用来量化这一近似的适用范围，而不是把一阶模型和精确非线性模型混为一谈。

完整证据见[局部随机计算JSON](docs/validation/local_stochastic_20261126.json)、[确定性方程验证](docs/validation/equation_chain_20261126.json)及[冲击审计](docs/validation/shock_audit_20261126.json)。政策与响应数据在[results/local_stochastic](results/local_stochastic/)。这些是此次基准整理前已存在的计算，不作为12月4日首次得到的结果。

## 复算

```bash
python scripts/check_repository.py
python -m unittest discover -s tests -v
python scripts/validate_equation_chain.py
python scripts/validate_shocks.py
python scripts/validate_baseline.py
python scripts/solve_stochastic.py
```

默认复算不覆盖证据。完整记录更新及图表命令见[04实现记录](docs/04_implementation_plan.md)。代码入口为[model/dsge](model/dsge/README.md)，依赖见[requirements.txt](requirements.txt)。

## 仓库组织与历史保留

`docs/`保存现行模型与核验说明，`model/dsge/`保存经济实现，`model/calibration/`保存参数账本，`scripts/`保存复算和文稿生成入口，`results/`保存已有计算，`reports/`保存按日期区分的组会文档，`references/`登记来源和下载核验。

[archive/2026-11-26_pre_dsge](archive/2026-11-26_pre_dsge/README.md)仍为唯一历史入口：505个原文件保持字节不变，508项历史数据或含许可实值报告只保留元数据。归档不进入默认测试或当前结果。[历史归档验证](docs/validation/reorganization_20261126.json)与本轮随机计算证据分别保存。未发表组内Word、论文全文和许可原始数据不在仓库发布。


## 2026-12-10 数据补充与校准准备

本轮新增[数据补充与校准计划](docs/15_data_acquisition_and_calibration_20261210.md)，补入公开公司年报中的年度产销存、成本结构和基地名义产能观察，并建立五类数据模板及入库校验脚本。

请注意：历史归档的数据字典曾记录2020-01至2025-09的69个月Data Freeze v1，但原始工作簿不在当前主分支的数据目录。本轮没有重新取得SMM授权月度序列、逐合约期货原始面板或企业月度成本面板；新增公开年报数据只用于低频事实核对，不代表行业参数已经校准。所有合成参数保持不变。

- [数据补充与校准计划](docs/15_data_acquisition_and_calibration_20261210.md)
- [公开年度观察](data/public/company_observations_2025_2026H1.csv)
- [数据模板](data/templates/)
- [数据入库校验脚本](scripts/validate_data_intake.py)
- [新增来源登记](references/data_sources_20261210.json)


本轮新增数据包的校验记录见[数据入库验证](docs/validation/data_intake_20261210.json)。新增校验器已通过语法编译和3项单元测试；22条公开低频观察CSV均为12列。此记录不表示完整仓库测试套件已在本轮重跑，也不表示已恢复69个月付费原始数据或完成参数估计。


## 核心数据恢复状态（2026-12-10）

用户已允许恢复历史核心数据。已检查Git历史归档、旧版Data Freeze v1数据字典、原始转换脚本及可访问Library。历史目标为2020-01至2025-09的69个月，但两份商业原始Excel及已处理核心CSV均未在当前Git树或可访问Library中找到。当前没有从摘要、图表或零散公开数据伪造恢复核心数值。

准确的恢复文件名、历史转换路径、缺失原因及下一步流程见[核心数据恢复审计](docs/16_core_data_recovery_audit_20261210.md)。恢复需要用户提供 `钴锂小金属行业周度数据库-20251016.xlsx`、`动力电池行业数据库-20260323.xlsx`，或旧版核心CSV及其来源/哈希记录。公开辅助数据可独立重建，但不能替代SMM核心序列。

 
## 2026-12-10 权威来源补充
- [权威数据来源与缺口清单](docs/18_authoritative_data_sources_20261210.md)
- [公开宏观/贸易数据下载脚本](scripts/download_public_series.py)
- 用户提供的SMM工作簿已提取补充贸易、库存、锂矿进口、冶炼利润及Wind连续期货数据；这些是授权商业源数据，不是免费公开数据。其范围和限制见第18号文档。


## 2026-12-10：核心面板补入FRED汇率

从FRED的EXCHUS月度表补入2020-01至2025-09共69期USD/CNY月均，更新后的核心面板为14列。注意该指标是美国联储G.5日度观测月平均，不是CFETS/PBOC中间价；因此称为“FRED口径五变量扩展面板”，不称为原样恢复的历史Data Freeze v1。

- [单独汇率序列](data/recovered/usd_cny_fred_exchus_2020-01_2025-09.csv)
- [更新后的核心面板](data/recovered/core_monthly_panel_2020-01_2025-09.csv)


## Reproducible extraction of the user-supplied SMM workbook

The seven supplementary series can be reproduced locally with `scripts/extract_smm_workbook.py`. The 2026-12-10 run on the supplied workbook passed and produced 7 CSVs; row counts and SHA-256 fingerprints are recorded in [the extraction manifest](references/smm_extraction_manifest_20261210.json). The CSV bundle is provided separately to the user because it contains licensed commercial data; it is not committed as raw vendor data.


## 免费权威公开数据补充（2026-12-10）

已补入工信部2026年上半年锂电池行业运行数据，见[MIIT半年度观察](data/public/miit_industry_2026H1.csv)。该数据保留半年度频率，不向月度插值。

新增[免费公开数据获取指南](docs/19_free_public_data_acquisition_guide_20261210.md)，逐项列出国家统计局、海关总署、UN Comtrade、中债、广期所、工信部、动力电池联盟和FRED的数据入口、字段、频率和使用限制。并登记哪些来源可免费获取、哪些需商业授权或企业合作。

注意：本轮未下载完整NBS月度价格面板、Comtrade全月度贸易面板、中债历史收益率或广期所逐合约历史面板；仅提供官方入口和复现规则，不将其标为已入库。


## 本地Codex公开数据下载任务
已新增可直接交给本地Codex执行的详细任务书：[docs/20_codex_public_data_download_task_20261210.md](docs/20_codex_public_data_download_task_20261210.md)。任务覆盖国家统计局月度价格指数、海关/UN Comtrade贸易、中债3M/6M/1Y收益率，以及CFETS/PBOC汇率对照。任务书要求保留原始响应、口径和哈希，区分已下载与仅定位来源的数据，并禁止插值或冒充完整数据。

## 2026-12-10 公开数据下载结果

[执行与验收审计](docs/20_public_data_download_audit_20261210.md)记录实际覆盖及失败原因。国家统计局总指数和购进价格分项覆盖 2020-01 至 2026-11。财政部国债曲线、外汇局中间价和 UN Comtrade 世界伙伴月度交叉核验数据按保留权限存放本地。海关官方分伙伴导出仍待取得。
