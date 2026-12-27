# DSGE-LC · 碳酸锂期现货市场的随机均衡研究

在碳酸锂市场，为什么价格上涨时产量也会上升？企业提前排产、留货履约和使用期货套保，分别会怎样影响库存与期现价差？本项目用月度动态随机一般均衡模型（DSGE）描述这些决策，再用实际市场数据检验模型能否同时解释它们。

[研究目录](docs/README.md) · [方程规范](docs/06_equation_chain.md) · [数据说明](data/README.md) · [复算指南](scripts/README.md) · [组会材料](reports/README.md) · [变更记录](CHANGELOG.md)

## 数据归档

[补采后的物量与货权核查](docs/615_lc_dispatch_gap.md)　14 个严格配对月中，计入净进口后仍有正负两类余差。另核查库存分组、同周与错周对照、现货及工艺产量的可比范围。

**2026 年 12 月 27 日**　[五类数据补采](data/catalog/20261227_supplement/README.md)涵盖 23 个月进出口、33 个月耗用、两套库存调查、现货报价和分路线产量。[逐条来源](data/catalog/20261227_supplement/sources.csv)保留口径差异及待核项。

**2026 年 12 月 27 日**　[钢联正文复核](data/catalog/20261227/README.md)新增 50 条正文依据，88 个指标值与原表相符。正文筛选表现有 321 项，[两条待核记录](data/catalog/20261227/issues.csv)已单列。

[中文数据字典](data/catalog/fields.md) · [按字段查单位、来源和覆盖](data/catalog/fields.csv) · [钢联专题统计期和披露时间](data/catalog/20261227/survey_coverage.csv)

[按研究用途查找数据](data/catalog/README.md) · [逐月覆盖与缺口](data/catalog/month_coverage.csv) · [仓库表清单](data/catalog/listed_files.csv) · [本地授权表指纹](data/catalog/private_tables.csv)

钢联调研实产与冶炼厂月库存核至 2026 年 11 月，12 月仅有排产。价格、原生产量、厂库和升贴水的同口径联合样本仍截至 6 月。[12 月 26 日月历](data/catalog/20261226/month_coverage.csv)与 25 日版本并存。

## 当前进展

**2026 年 12 月 28 日**　[六期随机树与高库存续期](docs/635_lc_dispatch_renewal.md)完成 14 棵起点树和 16 棵后继树的双版验证。高库存开端的两个方案在接入更新后的决策时仍超差。保持根和后继决策固定，即使任意重配权重，三条工艺的开工条件也不能同时通过。

**2026 年 12 月 28 日**　[合同批次、机动发货与库存货权](docs/633_lc_dispatch_quantity.md)把同一批合同在多个月份的数量对齐，用钢联实产和库存核对了 22 个转移。即使放宽客户货物的统计范围与舍入区间，12 组仍都需要至少一个月降低机动发货。若解除模型给出的合同量范围，12 组均可维持原机动量。两类发货尚不能从总库存中分别识别。

**2026 年 12 月 27 日**　[交货、履约备货与货权检验](docs/625_lc_dispatch.md)保留了 22 个目标月。钢联口径下，即使逐月选择不同方案并重配分支，仍有 20 个月的现货、产量、库存与升贴水无法同时落入 0.01 对数误差带。去掉库存仍有 17 个月超出。四期及五期有限树通过复验，冻结开端后等长滚动仍未通过。[复算与范围](docs/Dispatch_verification_20261227.md) · [两批研报核对](docs/lc_industry_mechanisms_20261227.md)

**2026 年 12 月 26 日**　[钢联更新](data/catalog/20261226/README.md)补核了 24 条正文，原有指标值不变。[厂库与交货复核](docs/485c_lc_delivery_screen.md)发现，原来能容纳厂库的 60 种组合都要求模型库存至少有一次变动超过 3.4 个标准生产日。现有加权结果最快只到 1.4 日。后段工艺份额缺少实测，不能据此锁定工艺或交付速度。下一步以公告前已知的库存重新求解，再检验价格、产量、厂库和升贴水。

[分月耗用](docs/498_lc_delivery_use.md)与[二手贸易核对](docs/503_lc_delivery_trade.md)显示，计入净进口后，六个重叠月的物量缺口均缩小，仍有差额。其中两个耗用月刊期存疑。后续将厂库净退出与下游实际耗用分开核对。[分工艺成本](docs/499_lc_delivery_route.md)仅有三个月能做方向比较，其中一个月的结论随成本比和金额差的选择而变。

[厂外周库存](docs/506_lc_delivery_offsite.md)补到 7—9 月的四个日期。若周月统计范围一致、9 月末盘点后没有变化，单靠厂内外调拨仍无法解释 9 月余差。8 月末缺少厂外实测。[分工艺产能](docs/508_lc_delivery_capacity.md)显示，在 21 个月里，锂辉石相对锂云母的产量变化既需要相对产能调整，也需要相对负荷变化。实际到料和设备运行时数仍待核实。

[恢复首期创新](docs/489_lc_delivery_arrival.md)后，在 22 个目标月中逐月比较[价量、库存与升贴水](docs/519_lc_delivery_mechanisms.md)。四组设定都能产生市场价量方向，沿同一条路径连续三个月同时匹配四项方向的窗口最多只有 1 个，合计检查 17 个窗口。另以 10 个月的工艺调查检验自营产量分配。

[联立上期排产和持仓](docs/531_lc_delivery_history.md)后，22 个月的产量方向命中增加。现价仍然全指向上涨，厂库仍然全指向下降。上期的资源账没有闭合。

[把调查月的生产和预算放回模型](docs/549_lc_delivery_plans.md)后，资源约束复核通过。按较早公告排产重新求解，价格和产量方向仍很难同时对上，22 个月的厂库均值依然都指向下降。

[再加入目标当月排产](docs/570_lc_delivery_announcement.md)，钢联产量方向命中增至 16–17 个月，但预测去库仍有 21 个月。动态条件能从公告后算通，无法直接接回上期决策。

[从较早的需求和原料状态重新求解](docs/576_lc_delivery_worker.md)，前一期幅度下的 704 对条件树均通过原式复验。钢联产量方向可对上 20–21 个月，但连续三个月同时匹配价格、产量、库存和升贴水的窗口最多只有 1 个。较宽范围仍有 29 对未通过，暂不锁定主模型。

- [排产何时能看到](docs/355_lc_emp_steel_timing.md)　16 组碳酸锂计划都在第十个交易日前刊出，只有 4 组早于当月月初。
- [同一段冲击能否解释价格和实物量](docs/346_lc_emp_pathfit.md)　37 套局部候选仍有共同拟合缺口。
- [同一批冲击下的长期复核](docs/356_lc_emp_cross.md)　区分成本归属与求解精度，并保留此前的[实验基准](docs/314_lc_sc_decision.md)。

| 研究问题 | 当前证据 | 原始记录 |
| --- | --- | --- |
| 数值解能走多远？ | 扩大训练范围后三套政策在原 61,440 个库存压力点均通过。换种子后，基准 32 条路径均走完 240 个月，延长到 360 个月有 1 条超差。 | [压力重放](docs/293_lc_sc_repeat.md) · [新路径](docs/306_lc_sc_fresh_read.md) |
| 提高数值精度后判断会变吗？ | 两套调货规则在原长组的超差从 16 点减至 6 点，但市场判定未翻转。高阶基准在已知失败路径上仍超差。 | [改进后的市场检验](docs/315_lc_sc_tail_market.md) · [高阶对照](docs/317_lc_sc_rich_read.md) · [库存检查](docs/318_lc_sc_rich_grid.md) |
| 能否同时解释价、量、库存和升贴水？ | 12 组政策的 4,224 窗口里，原生月产量、主库存口径下只有 2 个同时进入四项相关的各自范围，0 个能由同一组历史权重解释。 | [联合对照](docs/299_lc_sc_market.md) · [公开排产与内部计划](docs/304_lc_sc_signal_link.md) |
| 实际产量为何变化更大？ | 2025 年 8 月至 2026 年 5 月，三条原生工艺合计产量同比增长 45.31%，锂辉石贡献 39.58 个百分点。产能图支持生产规模扩大，仍需区分新建产线、产品切换和调查扩围。 | [产量与厂库](docs/284_lc_stock_scale.md) · [分工艺同比](docs/288_lc_route_scale.md) · [产能口径](docs/292_lc_sc_denominator.md) |
| 不同工艺会一起增产吗？ | 提高加工与调货成本会压低波动。即使按宽界调整产能，辉石与其他工艺相对负荷变化的标准差下界仍为模拟最大值的 28.08 倍。 | [重新求解](docs/294_lc_sc_solution.md) · [负荷下界](docs/307_lc_sc_util_floor.md) · [相对负荷](docs/311_lc_sc_relative_floor.md) · [条件事件](docs/313_lc_sc_event_mix.md) |
| 供给差异来自哪里？ | 21 次实际月度变化中有 9 次辉石和其他工艺合计方向相反。模型即使单列委外，自营机时仍高度同步。全国进口量需要计入结转与不同产品的用料。 | [工艺占比](docs/309_lc_sc_mix.md) · [生产节奏](docs/312_lc_sc_synchrony.md) · [原料结转](docs/316_lc_sc_buffer_floor.md) |
| 新增供给来自哪里？ | 眉山同厂增加碳酸锂、减少氢氧化锂。四处具名装置按设计上限至多覆盖对应增量约 29.5%。2026 年 4 月仅靠当月进口原料不足，允许跨月备料后全国总量可以相容。 | [产线与转产](docs/290_lc_sc_lines.md) · [到货与结转](docs/291_lc_sc_feed.md) |
| 有空闲设备就能增产吗？ | 合成条件下，辉石自营线可用时段提高 1%，首月辉石路线产量增加 0.32%。若另设到货上限，两项合计使产量比常态低 0.14%。新增原料调查和两产品统计仍不能识别单厂缺矿或全国净转产比例。 | [条件实验](docs/296_lc_sc_entry_read.md) · [原料库存](docs/297_lc_sc_rawstock.md) · [转产边界](docs/298_lc_sc_switch.md) |
| 能从排产推断需求消息吗？ | 提早知道下月时段和供矿条件，企业会调整本月备矿。模型的前期需求贡献能盖过当期成本冲击。实际调查预告与辉石产量同向，与现货涨幅关系较弱。 | [信息时点](docs/300_lc_sc_notice_read.md) · [价量分解](docs/302_lc_sc_covariance.md) · [公开排产](docs/303_lc_sc_plan_signal.md) |
| 库存增加后会减产吗？ | 在 24 次月度变化中，上月厂库增速与本月原生产量增速的相关系数为 −0.168。改用日均产量后为 0.022。月长会影响判断，仍需核对节假日、检修和实际开工天数。 | [月长与负荷](docs/295_lc_sc_growth.md) · [排产信息时点](docs/264_lc_available_stocks.md) |

### 从哪里开始

- **读模型**　从[主体决策与时点](docs/03_dsge_blueprint.md)进入 [E01–E40](docs/06_equation_chain.md)，对照[冲击传导](docs/07_shock_transmission.md)、[稳态](docs/12_baseline_and_steady_state.md)和[模型实现](model/dsge/README.md)。基准局部解仍有三个财富单位根，不能据此推断平稳财富分布。
- **查数据**　先读[核心面板恢复记录](docs/17_core_data_recovery_20261210.md)和[观测与识别](docs/14_data_and_identification_plan.md)。市场比较把[前 21 次月度变化](docs/248_lc_reported_market.md)与[随后四次变化](docs/253_lc_recent_four.md)分开。上述两段均为历史对照。
- **追溯实验**　[研究目录](docs/README.md)按主题连接各节原文、程序、结果和测试。近期实验摘要主要存放在 [docs/validation](docs/validation/)，[results](results/) 保留基准局部解和成本敏感性结果。
- **核对依据**　[参数台账](model/calibration/README.md)、[文献与来源](references/README.md)和[组会汇报](reports/README.md)分别说明参数定义、资料来源和各阶段采用的表述。

## 快速核验

在仓库根目录使用 Python 3.11 运行。第一条命令安装核心计算依赖，后两条检查目录、文档链接、方程登记、既有数值证据和归档文件。

```bash
python -m pip install -r requirements.txt
python scripts/research_index.py
python scripts/check_repository.py
```

[复算指南](scripts/README.md)分别列出公开测试、基础模型求解和授权原件复核的依赖与命令。公开仓库保留程序、汇总结果和文件指纹。重建原始商业数据及逐期模拟路径还需相应的本地资料。

## 版本边界

现行模型为 `LC_DSGE_EQCHAIN_20261126`。[项目登记](project.json)记录研究阶段与已通过的检查。[2026 年 11 月 26 日归档](archive/2026-11-26_pre_dsge/README.md)保留前期半结构和动态部分均衡研究。旧模型的方差分解、冲击响应及参数估计只适用于其原有设定。
