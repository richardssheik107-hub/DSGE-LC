# 碳酸锂数据目录

**2026 年 12 月 25 日更新**　[按研究问题和版本查表](catalog/README.md) · [逐月覆盖](catalog/month_coverage.csv) · [仓库文件清单](catalog/listed_files.csv) · [授权表指纹](catalog/private_tables.csv)

|需要的数据|版本与范围|
|---|---|
|[研究月历](../docs/319_lc_emp_calendar.md)|投入 69 个月、成本代理 35 个月，三工艺原生量与回收分列|
|[期现市场](../docs/321_lc_emp_market.md)|2024 年 5 月至 2026 年 6 月，前 22 个水平与后 4 个月分别统计|
|[216 价格增补](../docs/339_lc_emp216.md)|20 类商品和 1 列股价，保留不同来源的同日报价。7 月截断值不作全月使用|
|[钢联调查](../docs/348_lc_emp_steel.md)|原有 11 组排产与实产增至 16 组。厂库正文至 8 月，9 至 11 月旁证单列|
|[企业与矿料](../docs/334_lc_emp_rawstock.md)|区分自有、受托、外购、在途和到港。原料余量与成品厂库各自核对|

完整联合表保留在本地授权目录。公开索引提供日期、状态、文件校验值及对应复算脚本。下文记录 12 月 10 日的基础版本，原文件位置不变。

## 指标释义

[字段定义与单位](catalog/fields.md) · [联合月表全部 266 列](catalog/fields.csv) · [十张钢联表的统计期、计划月、发布日和证据等级](catalog/survey_coverage.csv)。字段字典同时登记缺口与有效日期，不能根据表的起止年份推断每一列都有完整历史。

## 基础面板与复现入口

截至2026年12月10日，核心69个月样本已由原工作簿复算，已与NBS、CFETS、中债月表连接；35个月含两条路线成本代理。完整研究说明见[本轮进度](../docs/23_data_integration_progress_20261210.md)。

## 目录与用途

| 路径 | 内容与状态 |
|---|---|
| `recovered/core_monthly_panel_2020-01_2025-09.csv` | 已有69个月、15字段核心表。原件复算确认提取一致，保留原有口径差异 |
| `recovered/usd_cny_fred_exchus_2020-01_2025-09.csv` | FRED69个月，与官方数据表逐月一致；与CFETS中间价分别保留 |
| `public_downloads/nbs_monthly_price_indices.csv` | 83个月、12指标、环比/同比共1992行，含发布日与来源 |
| `derived/nbs_monthly_chain_2020-01_2026-11.csv` | 由官方环比构造的83个月分析链指数，2020-01=1，保留同比与换基标记 |
| `public/` | 企业年报与MIIT半年度观察，维持原频率 |
| `processed/` | 本地月度合并表、成本代理和贸易库存转换；含供应商逐期值，不进入Git |
| `public_downloads/local_only/` | 用户本地已下载的官方原件及规范表；本轮另在 `local/integration_20261210/verified/local_only/` 独立重放 |
| `templates/` | 新资料的字段模板：企业成本、项目事件、逐合约期货日表、库存和通用长表 |

本轮原始工作簿仍保存在用户附件，工作副本不进入Git。公开下载的来源、覆盖与保存方式见[数据字典](public_downloads/data_dictionary.md)。SMM补充贸易有2020-01、2020-02的内部缺口，库存保留分环节和实际周观测日期，正极材料库存与LC库存分别处理。[贸易库存核验](../references/trade_inventory_bridge_20261210.json)。

## 处理程序

| 程序 | 作用 |
|---|---|
| `scripts/verify_core_workbooks.py` | 从三份原件独立重算核心列，核对月均、报价天数、产量和电池装车量 |
| `scripts/extract_smm_workbook.py` | 提取7份原有补充表；输出指定到本地 `data/processed/` |
| `scripts/prepare_cost_proxy.py` | 两路线日度成本转月均/月末、CPI平减、32规格诊断 |
| `scripts/prepare_trade_inventory.py` | 贸易数量、分环节LC库存和正极材料库存的月度背景表 |
| `scripts/build_monthly_observations.py` | 按月份连接，记录有效范围，保留缺失及口径 |
| `scripts/validate_data_intake.py` | 对新收到的模板资料作字段和逻辑检查 |

数据依赖独立列在 `requirements-data.txt`。经济求解依赖仍为 `requirements.txt`。未提供的可选输入留空；显式给错路径会报错，不用零值凑完整面板。

```bash
python -m pip install -r requirements.txt -r requirements-data.txt
python scripts/extract_smm_workbook.py --input /path/to/workbook.xlsx --out data/processed/smm_supplement
python scripts/prepare_cost_proxy.py --daily-csv data/processed/smm_supplement/smm_lithium_smelt_cost_margin_daily.csv
python scripts/build_monthly_observations.py --check
python -m unittest discover -s tests -v
```

带官方月表的连接命令见[23进度说明](../docs/23_data_integration_progress_20261210.md)。`--check`只读复算公共部分；需要检查实际本地成本和官方原件时，使用各自明确输入路径重跑提取与连接。

## 观测映射

实际吨、人民币金额和GWh保留原单位。CPI/PPI平减是观测代理的选择，SC6精矿吨数与碳酸锂吨数分开。国债年化名义收益率不直接等于月度实际回报或模型偏好参数，成本回归残差不自动归为外生冲击。单位转换、测量误差和后续少量参数识别见[22观测映射](../docs/22_calibration_observation_map_20261210.md)。
