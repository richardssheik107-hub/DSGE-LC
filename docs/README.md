# 研究文档

[返回项目首页](../README.md) · [实验取舍](576_lc_delivery_worker.md) · [复算说明](../scripts/README.md) · [逐日记录](../CHANGELOG.md)

[数据档案](../data/catalog/README.md) · [逐月覆盖和缺口](../data/catalog/month_coverage.csv) · [本地授权表版本](../data/catalog/private_tables.csv)

[最新取舍](576_lc_delivery_worker.md) · [排产与交易日](355_lc_emp_steel_timing.md) · [长期配对核验](356_lc_emp_cross.md)

[研究进展与下一阶段实验建议（2026 年 12 月 28 日）](lc_research_review_20261228.md) · 主模型取舍、历史条件模拟与补数优先级

## 按研究问题阅读

| 想弄清的问题 | 推荐阅读顺序 |
| --- | --- |
| 真实数据已经覆盖到何时？ | [原月历](319_lc_emp_calendar.md) → [期现与实物](321_lc_emp_market.md) → [216](339_lc_emp216.md) → [钢联补充](348_lc_emp_steel.md) |
| 厂库净退出与实际耗用之间还差什么？ | [厂库与耗用](498_lc_delivery_use.md) → [净进口对照](503_lc_delivery_trade.md) → [厂外去库与调拨](506_lc_delivery_offsite.md) |
| 工艺间产量差异能否仅靠产能或负荷变化解释？ | [工艺成本](499_lc_delivery_route.md) → [分工艺产能与负荷](508_lc_delivery_capacity.md) → [回收口径](511_lc_delivery_recycling.md) → [产线事件](512_lc_delivery_events.md) |
| 同一条路径能否连续覆盖价格、产量、库存与升贴水？ | [首期创新与上期决策](489_lc_delivery_arrival.md) → [市场联合对照](519_lc_delivery_mechanisms.md) |
| 上期排产和期货持仓能否解释价量偏差？ | [先决条件与去库](531_lc_delivery_history.md) → [反推上期资源](504_lc_delivery_prior_resource.md) |
| 真实公告如何影响价量判断，厂库为何仍下降？ | [调查月与排产](549_lc_delivery_plans.md) → [双期限与复核](Delivery_replay_20261227.md) |
| 当月排产能否直接覆盖上期计划？ | [更新后重解与时间核查](570_lc_delivery_announcement.md) |
| 产量方向改善后，库存和价差为什么仍对不上？ | [历史约束和市场联合核验](576_lc_delivery_worker.md) |
| 钢联补核后，哪些库存解释仍然成立？ | [来源进度](../data/catalog/20261226/README.md) → [披露时点](Delivery_clock_20261226.md) → [企业产销](479_lc_delivery_firms.md) → [交货与库存取舍](485c_lc_delivery_screen.md) |
| 公告前的报价能够解释多少产量和升贴水？ | [报价日](449_lc_live_prequote.md) → [产量](453_lc_live_output_increment.md) → [价格预期](457_lc_live_basis_expectations.md) → [双合约](464_lc_live_joint_quotes.md) |
| 厂库调查与模型在哪里对不上？ | [方向](462_lc_live_market_follow.md) → [覆盖月数](467_lc_live_coverage_level.md) → [工艺周转](471_lc_live_route_turnover.md) → [共同改善的界限](472_lc_live_coverage_direction.md) → [市场对照](472a_lc_live_decision.md) |
| 用实际产量能否追溯期初库存？ | [逐批追踪](473_lc_live_cohort_turnover.md) → [42 个月生产史](474_lc_live_prior_production.md) → [钢联实产](475_lc_live_survey_turnover.md) → [固定窗口更换来源](475b_lc_live_survey_comparator.md) → [分批次检查](476_lc_live_vintage_split.md) → [单工艺调整](476b_lc_live_route_split.md) |
| 为什么产量需要和矿料一起看？ | [机时与到料](331_lc_emp_event.md) → [企业的货权](334_lc_emp_rawstock.md) → [外采库存](349_lc_emp_steel_feed.md) → [下游预告](351_lc_emp_steel_demand.md) |
| 真实价量在同一模型里能否同时成立？ | [重算与实测](325_lc_emp_paired.md) → [同期变化](335_lc_emp_covariance.md) → [同段冲击历史](346_lc_emp_pathfit.md) → [日均核对](347_lc_emp_daily.md) |
| 期货头寸、库存和价格如何共同决定？ | [主体与时点](03_dsge_blueprint.md) → [E01–E40](06_equation_chain.md) → [冲击传导](07_shock_transmission.md) → [局部解的限制](09_stochastic_computation.md) |
| 哪些数据能用于识别？ | [观测方案](14_data_and_identification_plan.md) → [核心面板](17_core_data_recovery_20261210.md) → [成本代理](21_cost_proxy_preparation_20261210.md) → [单参数恢复](31d_lc_solo.md) |
| 为什么要区分生产计划与实际产量？ | [排产预告和实绩](257_lc_forecast_extension.md) → [期初状态和新消息](262_lc_plan_branches.md) → [当时可见的库存](264_lc_available_stocks.md) |
| 哪些模拟能与真实市场比较？ | [六组长期模拟](256_lc_ratio_joint.md) → [四项相关](265_lc_market_candidates.md) → [联合判别](271_lc_market_overlap.md) → [候选的单独验证](287_lc_candidate_paths.md) |
| 产量扩大与去库存如何区分？ | [库存月数](282_lc_stock_months.md) → [分段均值](284_lc_stock_scale.md) → [分工艺同比](288_lc_route_scale.md) → [产能图核对](292_lc_sc_denominator.md) → [月长和负荷](295_lc_sc_growth.md) |

历次研究取舍见 [73](73_lc_experiment_status.md)、[160](160_lc_research_decision.md)、[227](227_lc_stock_decision.md) 和 [289](289_lc_experiment_decision.md)。每篇记录里的“当前”指成文时采用的样本和模型。早期半结构与部分均衡研究另存于[历史归档](../archive/2026-11-26_pre_dsge/README.md)。

## 分主题目录

按文件名前缀排序，保留同号文档和字母后缀。点标题进入原文，右栏直达原文引用的程序、结果和测试。每类列出首个链接，更多文件见原文。

<!-- research-index:start -->

共 957 篇，分为 55 组。可在本页搜索编号或关键词，或从下表跳转。

| 编号 | 研究主题 | 篇数 |
| --- | --- | ---: |
| 01–11 | [研究沿革、方程与随机求解](#section-1) | 11 |
| 12–23 | [稳态、参数依据与数据恢复](#section-12) | 13 |
| 24–30 | [产业观测、期现信息与初步检验](#section-24) | 7 |
| 31–32l | [结构检验、观测对齐与参数恢复](#section-31) | 18 |
| 33–42c | [价量方向、主动留货与跨期可行性](#section-33) | 35 |
| 43–46m | [生产排期、交货义务与库存货权](#section-43) | 41 |
| 47–54e | [排产偏差、开机决策与产能口径](#section-47) | 33 |
| 55–61c | [生产计划、公开预告与合同定价](#section-55) | 19 |
| 62–73 | [需求与原料消息、价量传导与去库](#section-62) | 18 |
| 74–89 | [留货决策、原料计价与期现升贴水](#section-74) | 17 |
| 90–106 | [分工艺供给、委外加工与订单交付](#section-90) | 17 |
| 107–122 | [需求预告、产线停复工与期现联合检验](#section-107) | 17 |
| 123–140 | [订单分期、设备冲击与工艺分化](#section-123) | 17 |
| 141–153 | [矿源供应、原料储备与期货持仓约束](#section-141) | 12 |
| 154–171 | [库存归属、履约备货与期货结算](#section-154) | 18 |
| 172–189 | [工艺选择、产线调度与高库存检验](#section-172) | 18 |
| 190–200 | [连续降载、原料替代与库存缓冲](#section-190) | 12 |
| 201–215 | [高库存过渡、长期求解与市场对照](#section-201) | 15 |
| 216–227 | [调库成本、排产预告与升贴水](#section-216) | 12 |
| 228–242 | [合同改期、生产偏差与报价时点](#section-228) | 15 |
| 243–254 | [远期误差、厂库调查与样本延长](#section-243) | 12 |
| 255–268 | [六组长期复算、排产信息与市场检验](#section-255) | 15 |
| 269–282 | [库存压力、产量去向与联合匹配](#section-269) | 14 |
| 283–289 | [库存与财富覆盖、长程验证及实验取舍](#section-283) | 7 |
| 290–318 | [锂辉石扩张、开工率与生产日历](#section-290) | 29 |
| 319–330 | [实测月表、工艺构成与同源市场对照](#section-319) | 12 |
| 331–338 | [生产约束、工艺冲击与联合识别](#section-331) | 8 |
| 339–347 | [216 价格增补、报价差异与共同冲击](#section-339) | 9 |
| 348–351 | [钢联调查、成本口径与下游排产](#section-348) | 4 |
| 352–357 | [长期路径复核、误差来源与数值精度](#section-352) | 6 |
| 358–368 | [库存货权、报价时点与实测波动](#section-358) | 11 |
| 369–379 | [实测冲击尺度、产能边界与库存选择](#section-369) | 11 |
| 380–389 | [持仓上限、订单兑现与同合约定价](#section-380) | 10 |
| 390–396a | [月度市场重放、生产计划与联合误差](#section-390) | 8 |
| 397–405 | [调查库存、生产约束与价量覆盖](#section-397) | 9 |
| 406–410 | [排产、工艺成本与期现价差](#section-406) | 5 |
| 411–418 | [逐月延续、借款限制与跨期一致性](#section-411) | 8 |
| 419–423a | [信息时点、抽样与实际排产](#section-419) | 6 |
| 424–429 | [真实供给与开工决策](#section-424) | 6 |
| 430–435 | [供需消息、库存与价格时点](#section-430) | 7 |
| 436–440a | [内生计划与联合市场检验](#section-436) | 6 |
| 441–447a | [需求兑现、库存货权与观测范围](#section-441) | 8 |
| 448–451 | [公告前报价与产量兑现](#section-448) | 4 |
| 452–457 | [同约消息、厂库与期货升贴水](#section-452) | 6 |
| 458–462 | [两份库存调查的共同约束](#section-458) | 5 |
| 463–469 | [客户货权、双合约报价与库存覆盖](#section-463) | 7 |
| 470–476b | [库存周转、生产工艺与可行边界](#section-470) | 10 |
| 477–485c | [企业交付、库存调查与生产批次](#section-477) | 8 |
| 489 | [首期创新与上期决策](#section-489) | 1 |
| 498–508 | [耗用、工艺成本与贸易核对](#section-498) | 6 |
| 511–519 | [工艺、库存分项与跨月价量对照](#section-509) | 3 |
| 531 | [上期决策与库存起点](#section-531) | 1 |
| 549 | [调查月和实报排产](#section-549) | 1 |
| 570 | [公告后的条件重解](#section-570) | 1 |
| 576–1036 | [历史约束和市场联合核验](#section-576) | 328 |

<a name="section-1"></a>

### 01–11　研究沿革、方程与随机求解

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 01 | [仓库梳理、归档范围与最新提交审查](01_repository_audit.md) | [结果](validation/reorganization_20261126.json) |
| 02 | [组内生猪论文 → 碳酸锂 DSGE：逐模块继承与修正](02_group_paper_alignment.md) | — |
| 03 | [继承LC研究的DSGE结构与建模选择](03_dsge_blueprint.md) | [结果](validation/local_stochastic_20261126.json) |
| 04 | [方程重建与随机计算的实现记录](04_implementation_plan.md) | [程序](../scripts/validate_baseline.py) · [结果](validation/equation_chain_20261126.json) · [测试](../tests/test_projection_equivalence.py) |
| 05 | [冲击、风险精度、数据与验收](05_validation_and_data.md) | [结果](validation/local_stochastic_20261126.json) |
| 06 | [继承原研究的 DSGE 方程链：E01—E40](06_equation_chain.md) | [结果](validation/equation_chain_20261126.json) |
| 07 | [从组内生猪文献到 LC：冲击入口、传导与实验定义](07_shock_transmission.md) | — |
| 08 | [原31组方程逐项继承表](08_legacy_equation_map.md) | [结果](validation/equation_chain_20261126.json) |
| 09 | [局部随机均衡、组合选择与原条件审计](09_stochastic_computation.md) | [程序](../scripts/solve_stochastic.py) · [结果](validation/local_stochastic_20261126.json) · [测试](../tests/test_projection_equivalence.py) |
| 10 | [新关系式的近年文献依据](10_recent_literature.md) | — |
| 11 | [随机冲击的入口 幅度与约束激活](11_shock_audit.md) | [结果](validation/shock_audit_20261126.json) |

[返回分主题目录](#分主题目录)

<a name="section-12"></a>

### 12–23　稳态、参数依据与数据恢复

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 12 | [基准设定与确定性稳态关系](12_baseline_and_steady_state.md) | [程序](../scripts/validate_baseline.py) · [结果](validation/baseline_20261204.json) |
| 13 | [产业参数依据与月度口径](13_parameter_evidence.md) | — |
| 14 | [月度观测与冲击识别准备](14_data_and_identification_plan.md) | — |
| 15 | [数据补充、参数校准与实证推进计划](15_data_acquisition_and_calibration_20261210.md) | — |
| 16 | [核心数据恢复审计（2026-12-10）](16_core_data_recovery_audit_20261210.md) | — |
| 17 | [核心数据恢复记录（2026-12-10）](17_core_data_recovery_20261210.md) | — |
| 18 | [权威数据来源检索与补充清单（2026-12-10）](18_authoritative_data_sources_20261210.md) | — |
| 19 | [免费公开数据采集指南与新增官方观察（2026-12-10）](19_free_public_data_acquisition_guide_20261210.md) | — |
| 20 | [Codex 本地公开数据下载任务：NBS、UN Comtrade、ChinaBond（2026-12-10）](20_codex_public_data_download_task_20261210.md) | — |
| 20 | [公开历史数据下载审计 2026-12-10](20_public_data_download_audit_20261210.md) | — |
| 21 | [经营成本代理接入与持续性诊断](21_cost_proxy_preparation_20261210.md) | [程序](../scripts/prepare_cost_proxy.py) |
| 22 | [从已取得的数据进入成本冲击分析](22_calibration_observation_map_20261210.md) | [程序](../scripts/run_cost_persistence_sensitivity.py) · [结果](validation/cost_sensitivity_20261210.json) |
| 23 | [数据进入模型分析：12月10日进度与下一步](23_data_integration_progress_20261210.md) | [结果](validation/official_auxiliary_replay_20261210.json) |

[返回分主题目录](#分主题目录)

<a name="section-24"></a>

### 24–30　产业观测、期现信息与初步检验

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 24 | [碳酸锂期现价格研究实验计划](24_lc_research_plan_20261217.md) | [程序](../scripts/lc_evidence/partner_check/reconcile.py) · [结果](validation/lc_evidence_wealth_20261217.json) |
| 25 | [产量什么时候能看到，期现报价可以和哪些数据比较](25_lc_phase1_release_20261217.md) | [程序](../scripts/lc_evidence/phase1_panel.py) · [结果](validation/lc_evidence_phase1_20261217.json) |
| 26 | [碳酸锂产业数据补采与复核](26_lc_source_supplement_20261217.md) | [程序](../scripts/lc_evidence/supplement_20261217.py) · [结果](validation/lc_evidence_supplement_20261217.json) |
| 27 | [碳酸锂生产端核验　成本变化能否解释排产？](27_lc_dispatch_20261217.md) | [结果](validation/lc_evidence_dispatch_20261217.json) |
| 28 | [从项目投用到全国供给](28_lc_buildout_20261217.md) | [结果](validation/lc_evidence_buildout_20261217.json) |
| 29 | [期货能否在现货之外提供信息？](29_lc_nowcast_20261217.md) | [程序](../scripts/lc_evidence/nowcast.py) · [结果](validation/lc_evidence_nowcast_20261217.json) · [测试](../tests/test_lc_nowcast_independent.py) |
| 30 | [建设期、库存与随机政策的适用范围](30_lc_wealth_20261217.md) | [程序](../scripts/lc_evidence/wealth_burst.py) · [结果](validation/lc_evidence_wealth_20261217.json) |

[返回分主题目录](#分主题目录)

<a name="section-31"></a>

### 31–32l　结构检验、观测对齐与参数恢复

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 31 | [怎样检验碳酸锂期现价格模型](31_lc_structure_20261219.md) | [结果](validation/lc_evidence_structure_20261219.json) |
| 31a | [5A　长工期下，企业为什么愿意错开开工](31a_lc_site_cost.md) | [程序](../scripts/lc_evidence/site_cost.py) · [结果](validation/lc_evidence_project_case_20261216.json) |
| 31b | [本轮复核记录　生产、政策切换和观测精度](31b_lc_checks.md) | [程序](../scripts/lc_evidence/load_test.py) · [结果](validation/lc_evidence_structure_20261219.json) |
| 31c | [5C　能用固定比例把调查库存换成模型库存吗？](31c_lc_material.md) | [程序](../scripts/lc_evidence/material_test.py) · [结果](validation/lc_evidence_feed_20261216.json) · [测试](../tests/test_lc_material_test.py) |
| 31d | [第六阶段　35 个月的观测能否找回单个经营成本参数](31d_lc_solo.md) | [程序](../scripts/lc_evidence/solo_recovery.py) · [结果](validation/lc_evidence_recover_pair_20261216.json) |
| 32 | [把碳酸锂的实物、价格和模型放在同一个月份核对](32_lc_joint_20261219.md) | [程序](../scripts/lc_evidence/equation_map.py) · [结果](validation/lc_evidence_equation_map_20261219.json) |
| 32a | [原矿何时计价和领用，会改变对排产的判断吗？](32a_lc_bill_check.md) | [程序](../scripts/lc_evidence/bill_check.py) · [结果](validation/lc_evidence_bill_check_20261219.json) |
| 32b | [罗布泊项目的设计规模能否直接约束月产量](32b_lc_lop_case.md) | [程序](../scripts/lc_evidence/lop_case.py) · [结果](validation/lc_evidence_lop_20261219.json) |
| 32c | [5C 续查　两个月的投料窗口能否解释封闭供需账？](32c_lc_feed_window.md) | [程序](../scripts/lc_evidence/feed_window.py) · [结果](validation/lc_evidence_feed_window_20261219.json) |
| 32d | [已知今天的现货价，期货报价能否帮助判断下月现货？](32d_lc_settle_test.md) | [程序](../scripts/lc_evidence/settle_test.py) · [结果](validation/lc_evidence_settle_test_20261219.json) · [测试](../tests/test_lc_settle_test.py) |
| 32e | [经营成本参数难以找准，换估计方法能解决多少？](32e_lc_info_test.md) | [程序](../scripts/lc_evidence/info_test.py) · [结果](validation/lc_evidence_info_test_20261219.json) · [测试](../tests/test_lc_info_test.py) |
| 32f | [同一批库存能否同时解释下游投料和期现报价](32f_lc_joint_feed.md) | [结果](validation/lc_evidence_joint_feed_20261219.json) |
| 32g | [3 月底的期货高价和现货低价是否出现在同一时间](32g_lc_march_quote.md) | [结果](validation/lc_evidence_march_quote_20261219.json) |
| 32h | [长工期下，生产方会不会主动改变开工安排](32h_lc_site_verify.md) | [程序](../scripts/lc_evidence/site_verify_producer.py) · [结果](validation/lc_evidence_site_verify_20261219.json) · [测试](../tests/test_lc_site_verify.py) |
| 32i | [先查量级，能否把投入指数当作模型的单位成本](32i_lc_scale_cost.md) | [程序](../scripts/lc_evidence/scale_cost.py) · [结果](validation/lc_evidence_scale_cost_20261219.json) |
| 32j | [低消费和持续冲击后的政策复核](32j_lc_region.md) | [结果](validation/lc_evidence_region_20261219.json) |
| 32k | [为什么模拟中的价格和产量多半反向，样本里却常常同向](32k_lc_price_output.md) | [结果](validation/lc_evidence_scale_paths_20261219.json) |
| 32l | [月内取哪一天的价格，能解释后段的价量差距吗](32l_lc_price_clock.md) | [程序](../scripts/lc_evidence/price_clock.py) · [结果](validation/lc_evidence_price_clock_20261219.json) |

[返回分主题目录](#分主题目录)

<a name="section-33"></a>

### 33–42c　价量方向、主动留货与跨期可行性

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 33 | [同样是涨价，区分需求、经营成本和建设投入](33_lc_mechanisms_20261219.md) | [程序](../scripts/lc_evidence/joint_summary.py) · [结果](validation/lc_evidence_region_effects_20261219.json) |
| 34 | [为什么模型中价涨量减，市场里却常常价量同向](34_lc_sign_20261219.md) | [结果](validation/lc_evidence_pq_routes_20261219.json) |
| 34a | [为什么已验收的政策没有主动备货](34a_lc_carry_gap.md) | [程序](../scripts/lc_evidence/carry_gap.py) · [结果](validation/lc_evidence_carry_gap_20261219.json) |
| 34b | [怎样分开成本冲击和矿价代理的变动](34b_lc_learnability.md) | [程序](../scripts/lc_evidence/learnability.py) · [结果](validation/lc_evidence_learnability_20261219.json) |
| 34c | [有货一定意味着企业在等涨价吗](34c_lc_stock_source.md) | [结果](validation/lc_evidence_stock_source_20261219.json) |
| 34d | [期初已有一批能卖的货，当月会怎样调整](34d_lc_open_stock.md) | [程序](../scripts/lc_evidence/open_stock_solver.py) · [结果](validation/lc_evidence_open_stock_20261219.json) |
| 35 | [企业什么时候会主动把货留到下个月](35_lc_carry_20261220.md) | [程序](../scripts/lc_evidence/carry_rank.py) · [结果](validation/lc_evidence_carry_choice_20261220.json) |
| 35a | [采购价和市场现货不同，能解释价量反号吗](35a_lc_line_contract.md) | [程序](../scripts/lc_evidence/price_clock.py) · [结果](validation/lc_evidence_line_contract_20261220.json) |
| 35b | [需求消息先到，能解释价格先动、产量后动吗](35b_lc_lead_test.md) | [程序](../scripts/lc_evidence/lead_test_solver.py) · [结果](validation/lc_evidence_lead_test_20261219.json) |
| 35c | [期初有较多旧货时，为什么清空候选会失败](35c_lc_depth_solve.md) | [程序](../scripts/lc_evidence/depth_solve.py) · [结果](validation/lc_evidence_depth_solve_20261220.json) |
| 36 | [市场的价量正相关有多依赖个别月份](36_lc_price_20261220.md) | [结果](validation/lc_evidence_influence_20261220.json) |
| 36a | [矿料按锂价结算、工厂接代工单，会怎样改变价量关系](36a_lc_site_panel.md) | [结果](validation/lc_evidence_site_panel_20261220.json) |
| 36b | [要靠可交易库存解释价量同向，至少要有多少货](36b_lc_flow_sign.md) | [程序](../scripts/lc_evidence/flow_sign_lp.py) · [结果](validation/lc_evidence_flow_sign_20261220.json) · [测试](../tests/test_lc_flow_sign.py) |
| 36c | [2020 年初的低谷影响了哪些判断](36c_lc_early_output.md) | [结果](validation/lc_evidence_early_output_20261220.json) · [测试](../tests/test_lc_early_output.py) |
| 37 | [没有期初存货的企业，会主动把新产量留到下个月吗](37_lc_origin_20261220.md) | [结果](validation/lc_evidence_origin_stock_20261220.json) |
| 37a | [下游采购承诺能否从月度订单直接观察](37a_lc_lot_terms.md) | [程序](../scripts/lc_evidence/lot_terms.py) · [结果](validation/lc_evidence_price_clock_20261219.json) |
| 37b | [一个给定的产量和采购承诺组合，能由上月的选择产生吗](37b_lc_pre_state.md) | [程序](../scripts/lc_evidence/pre_state_economy.py) · [结果](validation/lc_evidence_pre_state_20261220.json) · [测试](../tests/test_lc_pre_state.py) |
| 37c | [没有带入存货时，上月高产量需要怎样的前史](37c_lc_pre_capacity.md) | [程序](../scripts/lc_evidence/pre_capacity.py) · [结果](validation/lc_evidence_pre_capacity_20261220.json) · [测试](../tests/test_lc_pre_capacity.py) |
| 38 | [把当期解接回上月，再用市场数据检查量级](38_lc_history_20261220.md) | [程序](../scripts/lc_evidence/price_history.py) · [结果](validation/lc_evidence_price_history_20261220.json) |
| 38a | [换成同品级的价和量，正相关还在吗](38a_lc_grade_match.md) | [程序](../scripts/lc_evidence/grade_match.py) · [结果](validation/lc_evidence_grade_match_20261220.json) · [测试](../tests/test_lc_grade_match.py) |
| 38b | [高产量起点能否由上一期的生产和资产选择共同生成](38b_lc_pre_wealth.md) | [程序](../scripts/lc_evidence/pre_wealth.py) · [结果](validation/lc_evidence_pre_wealth_20261220.json) · [测试](../tests/test_lc_pre_wealth.py) |
| 38c | [碳酸锂价格与产量谁先变化](38c_lc_weekly_link.md) | [结果](validation/lc_evidence_weekly_link_20261220.json) |
| 38d | [用产量下降和价格高低同时检查生产条件](38d_lc_price_bounds.md) | [程序](../scripts/lc_evidence/price_bounds.py) · [结果](validation/lc_evidence_price_bounds_20261220.json) |
| 39 | [放出手里的货，价格与生产能同向多久](39_lc_release_20261220.md) | [程序](../scripts/lc_evidence/carry_suffix_check.py) · [结果](validation/lc_evidence_release_20261220.json) · [测试](../tests/test_lc_storage_paths.py) |
| 39a | [持货实验在什么状态下首次超差](39a_lc_suffix_stress.md) | [程序](../scripts/lc_evidence/suffix_stress.py) · [结果](validation/lc_evidence_carry_choice_20261220.json) · [测试](../tests/test_lc_suffix_stress.py) |
| 39b | [共同出货过程与每条路径各自的波动](39b_lc_transition_20261220.md) | [程序](../scripts/lc_evidence/transition_split.py) · [结果](validation/lc_evidence_transition_split_20261220.json) · [测试](../tests/test_lc_transition_switch.py) |
| 39c | [工艺构成和统计口径能解释价量关系转向吗](39c_lc_early_check.md) | [程序](../scripts/lc_evidence/early_check.py) · [结果](validation/lc_evidence_early_check_20261220.json) · [测试](../tests/test_lc_early_check.py) |
| 40 | [有了留货解，上月报价还能成立吗](40_lc_pricing_20261220.md) | [程序](../scripts/lc_evidence/quote_ledger.py) · [结果](validation/lc_evidence_edge_quote_20261220.json) · [测试](../tests/test_lc_prior_quote.py) |
| 40a | [上月的抵押约束能否解释期货报价偏差](40a_lc_prior_slack.md) | [程序](../scripts/lc_evidence/prior_slack.py) · [结果](validation/lc_evidence_prior_slack_20261220.json) · [测试](../tests/test_lc_prior_slack.py) |
| 40b | [为何 2.30 倍产量的留货起点也过不了上一期检验](40b_lc_pre_limit.md) | [程序](../scripts/lc_evidence/pre_limit.py) · [结果](validation/lc_evidence_pre_limit_20261220.json) · [测试](../tests/test_lc_pre_limit.py) |
| 41 | [连续冲击后转向，冻结政策还能满足原方程吗](41_lc_extension_20261220.md) | [结果](validation/lc_evidence_stress_recheck_20261220.json) · [测试](../tests/test_lc_transition_switch.py) |
| 41a | [连续冲击转向后，冻结政策 C 为何仍有三处超差](41a_lc_turn_precision.md) | [程序](../scripts/lc_evidence/stress_tail.py) · [结果](validation/lc_evidence_turn_precision_20261220.json) · [测试](../tests/test_lc_turn_precision.py) |
| 42 | [用实际递推得到的实物和资产组合检验冲击转向](42_lc_turn_20261220.md) | [程序](../scripts/lc_evidence/turn_cross.py) · [结果](validation/lc_evidence_turn_replay_20261220.json) |
| 42b | [把每年相同月份的产量和现货变化放在一起比](42b_lc_calendar_20261220.md) | [程序](../scripts/lc_evidence/calendar_split.py) · [结果](validation/lc_evidence_calendar_split_20261220.json) · [测试](../tests/test_lc_calendar_split.py) |
| 42c | [把取价规则、产量版本和新数值解放在一起复核](42c_lc_calendar_bounds.md) | [程序](../scripts/lc_evidence/calendar_box.py) · [结果](validation/lc_evidence_calendar_box_20261220.json) · [测试](../tests/test_lc_calendar_box.py) |

[返回分主题目录](#分主题目录)

<a name="section-43"></a>

### 43–46m　生产排期、交货义务与库存货权

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 43 | [企业排产、实际交货与零库存的联合检验](43_lc_production_20261220.md) | [程序](../scripts/lc_evidence/outlook.py) · [结果](validation/lc_evidence_outlook_20261220.json) |
| 43a | [红星发展的提纯线为什么没有随锂价持续增产](43a_lc_plant_event.md) | [程序](../scripts/lc_evidence/plant_event.py) · [结果](validation/lc_evidence_plant_event_20261220.json) · [测试](../tests/test_lc_plant_event.py) |
| 43b | [两家盐湖提锂企业的停复产、产销和月度开工](43b_lc_brine_line.md) | [程序](../scripts/lc_evidence/brine_line.py) · [结果](validation/lc_evidence_brine_line_20261220.json) · [测试](../tests/test_lc_brine_line.py) |
| 43c | [同一家企业的采购和领用为何会反向变化](43c_lc_order_cycle.md) | [程序](../scripts/lc_evidence/order_cycle.py) · [结果](validation/lc_evidence_order_cycle_20261220.json) · [测试](../tests/test_lc_order_cycle.py) |
| 43d | [产量环比低于预告，实际少产了多少](43d_lc_outlook_levels.md) | [程序](../scripts/lc_evidence/outlook_levels.py) · [结果](validation/lc_evidence_outlook_levels_20261220.json) |
| 43e | [换一家调查机构，结论还成立吗](43e_lc_association_check.md) | [程序](../scripts/lc_evidence/association_check.py) · [结果](validation/lc_evidence_association_check_20261220.json) · [测试](../tests/test_lc_cross_outlook.py) |
| 43f | [预留一单位现货至少要避免多少履约损失](43f_lc_stock_service.md) | [程序](../scripts/lc_evidence/stock_service.py) · [结果](validation/lc_evidence_stock_service_20261220.json) |
| 43g | [排产、实际产量和生产端出货能否互换](43g_lc_delivery_gap.md) | [程序](../scripts/lc_evidence/delivery_gap.py) · [结果](validation/lc_evidence_delivery_gap_20261220.json) · [测试](../tests/test_lc_association_check.py) |
| 43h | [排产与实绩能否共用一个上月产量](43h_lc_survey_rounding.md) | [程序](../scripts/lc_evidence/survey_rounding.py) · [结果](validation/lc_evidence_survey_rounding_20261220.json) · [测试](../tests/test_lc_survey_rounding.py) |
| 43i | [即使允许事后构造排产预估，能同时贴近价格和实际产量吗](43i_lc_information_limit.md) | [程序](../scripts/lc_evidence/information_limit.py) · [结果](validation/lc_evidence_information_limit_20261220.json) · [测试](../tests/test_lc_information_limit.py) |
| 44 | [企业会主动留货，为什么价量仍不同向](44_lc_operations_20261220.md) | — |
| 44a | [同一笔碳酸锂订单，按自产和按合计产量看会得出什么结论](44a_lc_tolling.md) | [程序](../scripts/lc_evidence/tolling.py) · [结果](validation/lc_evidence_tolling_20261220.json) · [测试](../tests/test_lc_tolling.py) |
| 44b | [库存有多少已经排给客户，迟交损失能否解释留货](44b_lc_delivery_rights.md) | [程序](../scripts/lc_evidence/delivery_rights.py) · [结果](validation/lc_evidence_delivery_rights_20261220.json) |
| 44c | [排产预告能提前告诉我们什么](44c_lc_schedule_clock.md) | [程序](../scripts/lc_evidence/schedule_clock.py) · [结果](validation/lc_evidence_schedule_clock_20261220.json) · [测试](../tests/test_lc_schedule_clock.py) |
| 44d | [排产和提前交货怎样改变生产、持货与价格](44d_lc_operations_grid.md) | [程序](../scripts/lc_evidence/operations.py) · [结果](validation/lc_evidence_operations_20261220.json) |
| 44e | [把冶炼厂库存按固定比例折算，能同时对上存量和月度变化吗](44e_lc_stock_shape.md) | [程序](../scripts/lc_evidence/stock_shape.py) · [结果](validation/lc_evidence_stock_shape_20261220.json) · [测试](../tests/test_lc_stock_shape.py) |
| 44f | [没有期初存货时，产业方会不会自愿留货](44f_lc_operating_risk.md) | [程序](../scripts/lc_evidence/operations_jets.py) · [结果](validation/lc_evidence_operations_risk_20261220.json) |
| 44g | [只放大冲击能够解释多少价量波动](44g_lc_variance_limits.md) | [程序](../scripts/lc_evidence/operations_share.py) · [结果](validation/lc_evidence_lead_test_20261219.json) |
| 45 | [谁决定生产，订单何时兑现，厂里的货归谁](45_lc_ownership_20261220.md) | [测试](../tests/test_lc_ownership.py) |
| 45a | [赣州吉锐的增产由谁下单，厂里的货归谁](45a_lc_production_owner.md) | [程序](../scripts/lc_evidence/production_owner.py) · [结果](validation/lc_evidence_production_owner_20261220.json) · [测试](../tests/test_lc_production_owner.py) |
| 45b | [留在厂里的碳酸锂，究竟有多少可以另售](45b_lc_inventory_title.md) | [程序](../scripts/lc_evidence/inventory_title.py) · [结果](validation/lc_evidence_inventory_title_20261220.json) · [测试](../tests/test_lc_inventory_title.py) |
| 45c | [签合同时锁定了什么，什么时候才算交货](45c_lc_order_timing.md) | [程序](../scripts/lc_evidence/order_timing.py) · [结果](validation/lc_evidence_order_timing_20261220.json) · [测试](../tests/test_lc_order_timing.py) |
| 45d | [订单描述公布时，价格和排产已经走到哪一步](45d_lc_order_language.md) | [程序](../scripts/lc_evidence/order_language.py) · [结果](validation/lc_evidence_order_language_20261220.json) |
| 45e | [要改变全国价量方向，有多少产量必须另行解释](45e_lc_owner_mix.md) | [程序](../scripts/lc_evidence/owner_mix.py) · [结果](validation/lc_evidence_owner_mix_20261220.json) |
| 45f | [从冶炼厂库存到可以自主调配的存货](45f_lc_stock_partition.md) | [程序](../scripts/lc_evidence/stock_partition.py) · [结果](validation/lc_evidence_stock_partition_20261220.json) |
| 45g | [能否从长单金额和年度入库量反推出收货时间](45g_lc_receipt_bounds.md) | [程序](../scripts/lc_evidence/receipt_bounds.py) · [结果](validation/lc_evidence_receipt_bounds_20261220.json) |
| 45h | [2 月库存偏高，能否只用调查日期解释](45h_lc_stock_calendar_guard.md) | [程序](../scripts/lc_evidence/stock_calendar_guard.py) · [结果](validation/lc_evidence_stock_calendar_guard_20261220.json) · [测试](../tests/test_lc_stock_calendar_guard.py) |
| 46 | [订单怎样变成产量，什么货可以卖](46_lc_contracts_20261220.md) | — |
| 46a | [把签约、到货、受托加工和自主生产分开](46a_lc_batch.md) | [程序](../scripts/lc_evidence/batch.py) · [结果](validation/lc_evidence_batch_grid_20261220.json) |
| 46b | [同样是涨价，为什么企业对产量的反应不同](46b_lc_batch_risk.md) | [程序](../scripts/lc_evidence/batch_jets.py) · [结果](validation/lc_evidence_batch_risk_20261220.json) |
| 46c | [下游排产公布以后，能更早看清碳酸锂产量和价格吗](46c_lc_forward_orders.md) | [程序](../scripts/lc_evidence/forward_orders.py) · [结果](validation/lc_evidence_forward_orders_20261220.json) · [测试](../tests/test_lc_forward_orders.py) |
| 46d | [库存要留多久，手上的订单能否解释这些货](46d_lc_stock_turnover.md) | [程序](../scripts/lc_evidence/batch.py) · [结果](validation/lc_evidence_stock_turnover_20261220.json) · [测试](../tests/test_lc_stock_turnover.py) |
| 46e | [同月到期的期货能否替代采购锁价](46e_lc_lock_equivalence.md) | [程序](../scripts/lc_evidence/lock_equivalence.py) · [结果](validation/lc_evidence_lock_equivalence_20261220.json) · [测试](../tests/test_lc_lock_equivalence.py) |
| 46f | [仅凭价格和总产量能否分开加工占比与切换成本](46f_lc_toll_identification.md) | [程序](../scripts/lc_evidence/batch.py) · [结果](validation/lc_evidence_batch_grid_20261220.json) · [测试](../tests/test_lc_toll_identification.py) |
| 46g | [提前生产时，谁能决定这批货明天卖给谁](46g_lc_reserved.md) | [程序](../scripts/lc_evidence/reserved.py) · [结果](validation/lc_evidence_reserved_grid_20261220.json) |
| 46h | [一月预制能覆盖多少冶炼厂库存](46h_lc_reserved_matching.md) | [程序](../scripts/lc_evidence/reserved.py) · [结果](validation/lc_evidence_reserved_grid_20261220.json) · [测试](../tests/test_lc_reserved_matching.py) |
| 46i | [重配冲击方差能否同时对上价量方向与波动](46i_lc_dispatch_bounds.md) | [程序](../scripts/lc_evidence/dispatch_bounds.py) · [结果](validation/lc_evidence_batch_grid_20261220.json) · [测试](../tests/test_lc_dispatch_bounds.py) |
| 46j | [已有交货义务时，库存边界和金融误差在哪里出现](46j_lc_frozen_stock.md) | [程序](../scripts/lc_evidence/reserved_jets.py) · [结果](validation/lc_evidence_reserved_risk_20261220.json) |
| 46k | [库存到零后，企业要一起调整哪些决策](46k_lc_switch.md) | [程序](../scripts/lc_evidence/reserved_switch.py) · [结果](validation/lc_evidence_reserved_switch_20261220.json) |
| 46l | [订单消息分月到达，价格和产量就会同向吗](46l_lc_batch_news.md) | [程序](../scripts/lc_evidence/batch_news.py) · [结果](validation/lc_evidence_batch_news_20261220.json) |
| 46m | [产销存能对上，能否分清哪批货属于客户](46m_lc_title_filing.md) | [程序](../scripts/lc_evidence/title_filing.py) · [结果](validation/lc_evidence_title_filing_20261220.json) · [测试](../tests/test_lc_title_filing.py) |

[返回分主题目录](#分主题目录)

<a name="section-47"></a>

### 47–54e　排产偏差、开机决策与产能口径

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 47 | [价量方向的差异出现在排产还是执行](47_lc_production_plans_20261220.md) | — |
| 47a | [26 号方案的误差集中在生产商低财富状态](47a_lc_reserved_precision.md) | [程序](../scripts/lc_evidence/reserved_precision.py) · [结果](validation/lc_evidence_reserved_precision_20261220.json) |
| 47b | [价格上涨时，增加的是原定产量还是超计划产量](47b_lc_schedule_split.md) | [程序](../scripts/lc_evidence/schedule_split.py) · [结果](validation/lc_evidence_schedule_split_20261220.json) · [测试](../tests/test_lc_schedule_split.py) |
| 47c | [模型在哪一步把价量方向算反了](47c_lc_plan_innovations.md) | [程序](../scripts/lc_evidence/plan_innovations.py) · [结果](validation/lc_evidence_plan_innovations_20261220.json) · [测试](../tests/test_lc_plan_innovations.py) |
| 47d | [报告发布时，整月现货价格能否改进排产预告](47d_lc_plan_price_replay.md) | [程序](../scripts/lc_evidence/plan_price_replay.py) · [结果](validation/lc_evidence_plan_price_replay_20261220.json) · [测试](../tests/test_lc_plan_price_replay.py) |
| 47e | [改用月底报价，价格和排产还同向吗](47e_lc_plan_clock.md) | [程序](../scripts/lc_evidence/plan_clock.py) · [结果](validation/lc_evidence_plan_clock_20261220.json) · [测试](../tests/test_lc_plan_clock.py) |
| 47f | [改排成本可以让价量同向吗](47f_lc_schedule_inertia.md) | [程序](../scripts/lc_evidence/schedule_inertia.py) · [结果](validation/lc_evidence_schedule_inertia_20261220.json) · [测试](../tests/test_lc_schedule_inertia.py) |
| 47g | [低财富附近再展开一次，能否修复 26 号政策](47g_lc_wealth_rule.md) | [程序](../scripts/lc_evidence/wealth_center.py) · [结果](validation/lc_evidence_wealth_rule_20261220.json) |
| 47h | [换成已通过常规检查的七阶政策，排产贡献会反向吗](47h_lc_plan_archives.md) | [程序](../scripts/lc_evidence/plan_archives.py) · [结果](validation/lc_evidence_plan_archives_20261220.json) |
| 48 | [价格反转时，企业的计划和实际完工差在哪里](48_lc_scheduling_20261220.md) | — |
| 48a | [月前就能看到的排产，和月内读到的数字一样吗](48a_lc_plan_vintages.md) | [程序](../scripts/lc_evidence/plan_vintages.py) · [结果](validation/lc_evidence_plan_vintages_20261220.json) · [测试](../tests/test_lc_plan_vintages.py) |
| 48b | [厂家库存里，哪些货能留到下月](48b_lc_plant_coverage.md) | [程序](../scripts/lc_evidence/plant_coverage.py) · [结果](validation/lc_evidence_plant_coverage_20261220.json) · [测试](../tests/test_lc_plant_coverage.py) |
| 48c | [压力路径上，库存和产能方程为何会一起超差](48c_lc_stress_channels.md) | [程序](../scripts/lc_evidence/stress_channels.py) · [结果](validation/lc_evidence_stress_channels_20261220.json) · [测试](../tests/test_lc_stress_channels.py) |
| 48d | [企业收到当月消息后再改排，价格和产量能否同向](48d_lc_early_schedule.md) | [程序](../scripts/lc_evidence/early_schedule.py) · [结果](validation/lc_evidence_early_schedule_20261220.json) · [测试](../tests/test_lc_early_schedule.py) |
| 48e | [一笔订单会占用多少库存，又要交多久](48e_lc_firm_orders.md) | [程序](../scripts/lc_evidence/firm_orders.py) · [结果](validation/lc_evidence_firm_orders_20261220.json) · [测试](../tests/test_lc_firm_orders.py) |
| 48f | [上月价格与本月执行偏差的关系](48f_lc_schedule_envelope.md) | [程序](../scripts/lc_evidence/schedule_envelope.py) · [结果](validation/lc_evidence_schedule_envelope_20261220.json) · [测试](../tests/test_lc_schedule_envelope.py) |
| 48g | [用企业产销存检查“机动库存始终为零”](48g_lc_firm_stock_clearance.md) | [程序](../scripts/lc_evidence/firm_stock_clearance.py) · [结果](validation/lc_evidence_firm_stock_clearance_20261220.json) · [测试](../tests/test_lc_firm_stock_clearance.py) |
| 48h | [核准 2023 年 5 月预告单位后，哪一个月仍然偏离](48h_lc_plan_units.md) | [程序](../scripts/lc_evidence/plan_units.py) · [结果](validation/lc_evidence_plan_units_20261220.json) · [测试](../tests/test_lc_plan_units.py) |
| 48i | [2023 年 6 月多产的 4,141 吨，哪些产线可能贡献了增量](48i_lc_restart_event.md) | [程序](../scripts/lc_evidence/restart_event.py) · [结果](validation/lc_evidence_restart_event_20261220.json) · [测试](../tests/test_lc_restart_event.py) |
| 48j | [把排产、交货和结存放到同一条时间线上](48j_lc_enterprise_20261220.md) | — |
| 49 | [R26 离线修正能否通过新的压力路径](49_lc_r26_stress_20261220.md) | [程序](../scripts/lc_evidence/firm_nodes.py) · [结果](validation/lc_evidence_firm_validation_20261220.json) |
| 50a | [把产能、开机和单线负荷拆开](50a_lc_active_lines.md) | [程序](../scripts/lc_evidence/active_lines.py) · [结果](validation/lc_evidence_active_lines_20261220.json) · [测试](../tests/test_lc_active_lines.py) |
| 50b | [知道部分当月消息后，再调整排产](50b_lc_active_revision.md) | [程序](../scripts/lc_evidence/active_revision.py) · [结果](validation/lc_evidence_active_revision_20261220.json) · [测试](../tests/test_lc_active_revision.py) |
| 50c | [报告上的开工率，能否解释模型中的开机决策](50c_lc_line_observation.md) | [程序](../scripts/lc_evidence/line_observation.py) · [结果](validation/lc_evidence_active_lines_20261220.json) |
| 51 | [提前两个月加工，能否把调查库存对上](51_lc_custody.md) | [程序](../scripts/lc_evidence/batch_custody.py) · [结果](validation/lc_evidence_batch_custody_20261220.json) · [测试](../tests/test_lc_batch_custody.py) |
| 51c | [两月备货能解释库存的水平和变化吗](51c_lc_custody_review.md) | [程序](../scripts/lc_evidence/batch_custody.py) · [结果](validation/lc_evidence_custody_review_20261220.json) · [测试](../tests/test_lc_custody_review.py) |
| 52 | [建设安排会不会使产能变得过快](52_lc_production_20261220.md) | [程序](../scripts/lc_evidence/start_rigidity.py) · [结果](validation/lc_evidence_start_rigidity_20261220.json) · [测试](../tests/test_lc_start_rigidity.py) |
| 52c | [复核开机、改排和建设调整的边际成本](52c_lc_line_review.md) | [程序](../scripts/lc_evidence/active_lines.py) · [结果](validation/lc_evidence_line_review_20261220.json) · [测试](../tests/test_lc_line_review.py) |
| 53c | [对第 114 组开机决策的独立核算](53c_lc_operating_crosscheck.md) | [程序](../scripts/lc_evidence/operating_crosscheck.py) · [结果](validation/lc_evidence_operating_crosscheck_20261220.json) · [测试](../tests/test_lc_operating_crosscheck.py) |
| 54 | [把价格与产量方向对上以后，还能解释排产吗](54_lc_joint_windows.md) | [程序](../scripts/lc_evidence/operating_moments.py) · [结果](validation/lc_evidence_operating_moments_20261220.json) |
| 54c | [开工率的分母怎样核对](54c_lc_line_denominator.md) | [程序](../scripts/lc_evidence/line_denominator.py) · [结果](validation/lc_evidence_line_denominator_20261220.json) |
| 54d | [价格波动尺度放开以后，联合约束还剩什么](54d_lc_moment_review.md) | [结果](validation/lc_evidence_moment_review_20261220.json) |
| 54e | [三工艺同月对照：产能、利用率与价格持续性](54e_lc_line_aligned.md) | [程序](../scripts/lc_evidence/line_aligned.py) · [结果](validation/lc_evidence_line_aligned_20261220.json) · [测试](../tests/test_lc_line_aligned.py) |

[返回分主题目录](#分主题目录)

<a name="section-55"></a>

### 55–61c　生产计划、公开预告与合同定价

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 55 | [54–55　从企业什么时候决定生产，到月报什么时候能看见](55_lc_announcement_20261220.md) | — |
| 55a | [公开预告可以直接当作企业的内部计划吗](55a_lc_announcement_gap.md) | [程序](../scripts/lc_evidence/announcement_gap.py) · [结果](validation/lc_evidence_announcement_gap_20261220.json) |
| 55b | [只看创新有几种取值，能否复原逐月预告](55b_lc_discrete_signal.md) | [程序](../scripts/lc_evidence/discrete_signal.py) · [结果](validation/lc_evidence_discrete_signal_20261220.json) · [测试](../tests/test_lc_discrete_signal.py) |
| 55c | [货发出后还在账上，货在账上能否另售](55c_lc_title_flow.md) | [程序](../scripts/lc_evidence/title_flow.py) · [结果](validation/lc_evidence_title_flow_20261220.json) · [测试](../tests/test_lc_title_flow.py) |
| 56 | [53、56　开机、改排和建设安排能把价量方向纠正多少](56_lc_operating_20261220.md) | [程序](../scripts/lc_evidence/operating_jets.py) · [结果](validation/lc_evidence_common_seven_20261220.json) |
| 56c | [什么时候可以把月内改排合并为一次偏离成本](56c_lc_revision_identity.md) | [结果](validation/lc_evidence_revision_identity_20261220.json) |
| 56d | [同样多的厂内库存，为什么一家能另售，另一家不能](56d_lc_inventory_switch.md) | [程序](../scripts/lc_evidence/inventory_switch.py) · [结果](validation/lc_evidence_inventory_switch_20261220.json) · [测试](../tests/test_lc_inventory_switch.py) |
| 57 | [在厂多少货，要给谁、哪天交](57_lc_delivery_20261220.md) | [程序](../scripts/lc_evidence/rolling_shipments.py) · [结果](validation/lc_evidence_rolling_shipments_20261220.json) |
| 57c | [碳酸锂采购信息能提前多久进入生产决策](57c_lc_procurement_clock.md) | [程序](../scripts/lc_evidence/procurement_clock.py) · [结果](validation/lc_evidence_procurement_clock_20261220.json) · [测试](../tests/test_lc_procurement_clock.py) |
| 57d | [旧货能结转、订单能改签时，哪些交付界限仍成立](57d_lc_rolling_review.md) | [程序](../scripts/lc_evidence/rolling_shipments.py) · [结果](validation/lc_evidence_rolling_shipments_20261220.json) · [测试](../tests/test_lc_rolling_review.py) |
| 58 | [57–58　月初计划影响生产，但不能代替公开预告](58_lc_schedules_20261220.md) | [程序](../scripts/lc_evidence/scheduled_commitment.py) · [结果](validation/lc_evidence_planning_review_20261220.json) · [测试](../tests/test_lc_planning_review.py) |
| 58c | [排产准备成本改善了什么](58c_lc_prepared_lines.md) | [程序](../scripts/lc_evidence/scheduled_commitment.py) · [结果](validation/lc_evidence_prepared_lines_20261220.json) · [测试](../tests/test_lc_prepared_lines.py) |
| 58d | [为什么预告本身和预告误差要同时检查](58d_lc_forecast_variance.md) | [程序](../scripts/lc_evidence/information_blocks.py) · [结果](validation/lc_evidence_information_blocks_20261220.json) |
| 58e | [当期消息可以相关，生产商能据此推断什么](58e_lc_signal_geometry.md) | [程序](../scripts/lc_evidence/information_blocks.py) · [结果](validation/lc_evidence_signal_geometry_20261220.json) · [测试](../tests/test_lc_signal_geometry.py) |
| 59 | [涨价时，为什么有时增产、有时减产](59_lc_responses_20261220.md) | [结果](validation/lc_evidence_operating_response_20261220.json) |
| 60 | [60–61　按货权、用途和定价时点核对企业材料](60_lc_contracts_20261220.md) | — |
| 60c | [同一批碳酸锂既是受托加工，又被指定用于履约](60c_lc_toll_overlap.md) | [程序](../scripts/lc_evidence/toll_overlap.py) · [结果](validation/lc_evidence_toll_overlap_20261220.json) · [测试](../tests/test_lc_toll_overlap.py) |
| 60d | [改变受托比例后，什么仍然一样，什么对不上](60d_lc_toll_equivalence.md) | [程序](../scripts/lc_evidence/toll_equivalence.py) · [结果](validation/lc_evidence_toll_equivalence_20261220.json) · [测试](../tests/test_lc_toll_equivalence.py) |
| 61c | [锂矿采购、到货与点价的时间差](61c_lc_mineral_clock.md) | [程序](../scripts/lc_evidence/mineral_clock.py) · [结果](validation/lc_evidence_mineral_clock_20261220.json) · [测试](../tests/test_lc_mineral_clock.py) |

[返回分主题目录](#分主题目录)

<a name="section-62"></a>

### 62–73　需求与原料消息、价量传导与去库

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 62 | [同一历史下，今天的新消息怎样改变产量和价格](62_lc_channels_20261220.md) | [程序](../scripts/lc_evidence/conditional_forks.py) · [结果](validation/lc_evidence_conditional_channels_20261220.json) |
| 63 | [是哪一项生产决策改变了价量关系](63_lc_separate_20261220.md) | [结果](validation/lc_evidence_separated_check_20261220.json) |
| 64 | [成本分月进入生产，能否解释价格和排产的延续](64_lc_cost_calendar_20261220.md) | [结果](validation/lc_evidence_cost_review_20261220.json) |
| 64c | [月均价的持续性有多少来自同一天的价格变化](64c_lc_price_overlap.md) | [程序](../scripts/lc_evidence/price_overlap.py) · [结果](validation/lc_evidence_price_overlap_20261220.json) · [测试](../tests/test_lc_price_overlap.py) |
| 64d | [同月消息可以任意相关，能同时满足价格持续性和产能限制吗](64d_lc_cost_frontier.md) | [程序](../scripts/lc_evidence/cost_frontier.py) · [结果](validation/lc_evidence_cost_frontier_20261220.json) |
| 64f | [允许每月消息的波动不同，价格与产能的矛盾还在吗](64f_lc_cost_dispersion.md) | [程序](../scripts/lc_evidence/cost_dispersion.py) · [结果](validation/lc_evidence_cost_dispersion_20261220.json) |
| 65c | [价量同向集中在哪些工艺和月份](65c_lc_route_calendar.md) | [程序](../scripts/lc_evidence/route_calendar.py) · [结果](validation/lc_evidence_route_calendar_20261220.json) · [测试](../tests/test_lc_route_calendar.py) |
| 65d | [锂云母的价量同向来自产能还是利用率](65d_lc_route_utilization.md) | [程序](../scripts/lc_evidence/route_utilization.py) · [结果](validation/lc_evidence_route_utilization_20261220.json) · [测试](../tests/test_lc_route_utilization.py) |
| 65e | [江西云母企业如何排产、交货和持有库存](65e_lc_mica_events.md) | [程序](../scripts/lc_evidence/mica_events.py) · [结果](validation/lc_evidence_mica_events_20261220.json) · [测试](../tests/test_lc_mica_events.py) |
| 65f | [永兴披露的库存能否直接放进月度库存方程](65f_lc_yx_stock.md) | [程序](../scripts/lc_evidence/yx_stock.py) · [结果](validation/lc_evidence_yx_stock_20261220.json) |
| 66 | [同一条消息先影响需求还是先影响原料](66_lc_linked_20261220.md) | [程序](../scripts/lc_evidence/linked_news.py) · [结果](validation/lc_evidence_linked_review_20261220.json) |
| 67 | [连续冲击结束后，开机与改排政策还能否满足原式](67_lc_operating_switch.md) | [程序](../scripts/lc_evidence/operating_switch.py) · [结果](validation/lc_evidence_operating_switch_check_20261220.json) |
| 68 | [为什么价量同向了，仍难以重现市场的月度波动](68_lc_market_scale.md) | [程序](../scripts/lc_evidence/market_band.py) · [结果](validation/lc_evidence_market_band_20261220.json) · [测试](../tests/test_lc_market_band.py) |
| 69 | [把调查多算的货看成固定底仓，账能否对上](69_lc_stock_bridge.md) | [程序](../scripts/lc_evidence/stock_bridge.py) · [结果](validation/lc_evidence_stock_bridge_20261220.json) · [测试](../tests/test_lc_stock_bridge.py) |
| 70 | [万润签下大额碳酸锂采购合同前，现货涨得更快吗](70_lc_wanrun_timing.md) | [程序](../scripts/lc_evidence/wanrun_timing.py) · [结果](validation/lc_evidence_wanrun_timing_20261220.json) · [测试](../tests/test_lc_wanrun_timing.py) |
| 71 | [涨价与去库的联系有多强](71_lc_stock_comovement.md) | [程序](../scripts/lc_evidence/stock_comovement.py) · [结果](validation/lc_evidence_stock_comovement_20261220.json) · [测试](../tests/test_lc_stock_comovement.py) |
| 72 | [同样是涨价去库，订单和原料消息怎样区分](72_lc_stock_channels.md) | [程序](../scripts/lc_evidence/stock_channels.py) · [结果](validation/lc_evidence_stock_channels_20261220.json) · [测试](../tests/test_lc_stock_channels.py) |
| 73 | [2026 年 12 月 20 日　碳酸锂结构实验核验与下一步选择](73_lc_experiment_status.md) | [程序](../scripts/lc_evidence/market_comparison_chart.py) |

[返回分主题目录](#分主题目录)

<a name="section-74"></a>

### 74–89　留货决策、原料计价与期现升贴水

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 74 | [厂库减少的货，在下游和其他环节看得到吗](74_lc_flow_scope.md) | [程序](../scripts/lc_evidence/flow_scope.py) · [结果](validation/lc_evidence_flow_scope_20261222.json) · [测试](../tests/test_lc_flow_scope.py) |
| 75 | [电池级报价特有的误差能解释价格振幅偏小吗](75_lc_quote_scale.md) | [程序](../scripts/lc_evidence/quote_scale.py) · [结果](validation/lc_evidence_quote_scale_20261222.json) · [测试](../tests/test_lc_quote_scale.py) |
| 76 | [机动库存调整慢一些，能否改善价量与价库关系](76_lc_stock_adjustment.md) | [程序](../scripts/lc_evidence/stock_adjust.py) · [结果](validation/lc_evidence_stock_adjust_linear_20261222.json) · [测试](../tests/test_lc_stock_adjust.py) |
| 77 | [月内交付提前会让工厂多留货吗](77_lc_delivery_timing.md) | [程序](../scripts/lc_evidence/delivery_timing.py) · [结果](validation/lc_evidence_delivery_timing_20261222.json) · [测试](../tests/test_lc_delivery_timing.py) |
| 78 | [把留货收益和期货报价放进同一笔账](78_lc_basis_service.md) | [程序](../scripts/lc_evidence/basis_service.py) · [结果](validation/lc_evidence_basis_service_20261222.json) · [测试](../tests/test_lc_basis_service.py) |
| 79 | [按合约到期日对齐，上月涨跌和次月升贴水如何联系](79_lc_expiry_clock.md) | [程序](../scripts/lc_evidence/expiry_clock.py) · [结果](validation/lc_evidence_expiry_clock_20261222.json) · [测试](../tests/test_lc_expiry_clock.py) |
| 79a | [2026 年 12 月 22 日　库存调整和期现价格的阶段核验](79a_lc_mechanism_status.md) | — |
| 80 | [原料结算价跟随锂盐报价，企业还会在涨价时增产吗](80_lc_ore_index.md) | [程序](../scripts/lc_evidence/ore_index.py) · [结果](validation/lc_evidence_ore_index_paths_20261222.json) |
| 81 | [锂精矿的合同价格何时跟着碳酸锂变动](81_lc_ore_terms.md) | [程序](../scripts/lc_evidence/ore_terms.py) · [结果](validation/lc_evidence_ore_terms_20261222.json) · [测试](../tests/test_lc_ore_terms.py) |
| 82 | [库存改善之后，还能解释逐月期现报价吗](82_lc_chain_response.md) | [程序](../scripts/lc_evidence/chain_response.py) · [结果](validation/lc_evidence_chain_response_20261222.json) · [测试](../tests/test_lc_ore_index.py) |
| 83 | [原料用哪个月的价格，和企业留货决策有什么关系](83_lc_lag_invoice.md) | [程序](../scripts/lc_evidence/lag_invoice.py) · [结果](validation/lc_evidence_lag_invoice_20261222.json) · [测试](../tests/test_lc_ore_index.py) |
| 84 | [二十期能否区分当期共动与下一期预测](84_lc_short_chain.md) | [程序](../scripts/lc_evidence/short_chain.py) · [结果](validation/lc_evidence_short_chain_20261222.json) |
| 85 | [把冲击放大，机动库存能否支持相应的价格变化](85_lc_innovation_capacity.md) | [程序](../scripts/lc_evidence/innovation_capacity.py) · [结果](validation/lc_evidence_innovation_capacity_20261222.json) · [测试](../tests/test_lc_innovation_capacity.py) |
| 86 | [哪几项生产决策不能同时满足](86_lc_price_wedge.md) | [程序](../scripts/lc_evidence/price_wedge.py) · [结果](validation/lc_evidence_price_wedge_20261222.json) · [测试](../tests/test_lc_innovation_capacity.py) |
| 87 | [2025 年 8 月合约的重要性来自样本终点吗](87_lc_expiry_tail.md) | [程序](../scripts/lc_evidence/expiry_tail.py) · [结果](validation/lc_evidence_expiry_tail_20261222.json) · [测试](../tests/test_lc_innovation_capacity.py) |
| 88 | [为什么矿区停采的月份，三工艺碳酸锂合计产量还会增加](88_lc_summer_routes.md) | [程序](../scripts/lc_evidence/summer_routes.py) · [结果](validation/lc_evidence_summer_routes_20261222.json) · [测试](../tests/test_lc_summer_routes.py) |
| 89 | [2026 年 12 月 22 日　进入正式估计之前还缺哪一步](89_lc_mechanism_decision.md) | [结果](validation/lc_evidence_stock_adjust_paths_20261222.json) |

[返回分主题目录](#分主题目录)

<a name="section-90"></a>

### 90–106　分工艺供给、委外加工与订单交付

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 90 | [同样卖碳酸锂，外购原料成本差能解释两条工艺的开工变化吗](90_lc_route_margin.md) | [程序](../scripts/lc_evidence/route_margin.py) · [结果](validation/lc_evidence_route_margin_20261222.json) · [测试](../tests/test_lc_route_margin.py) |
| 91 | [统计产能中能用于生产的比例，要变化多少才能解释跨年分化](91_lc_route_capacity.md) | [程序](../scripts/lc_evidence/route_capacity.py) · [结果](validation/lc_evidence_route_capacity_20261222.json) |
| 92 | [工艺、委外和分批交付怎样进入同一套随机决策](92_lc_dispatch_equilibrium.md) | [程序](../scripts/lc_evidence/route_dispatch.py) |
| 93 | [把下游订单描述和盐厂生产放到同一张日历上](93_lc_route_news.md) | [程序](../scripts/lc_evidence/route_news.py) · [结果](validation/lc_evidence_route_news_20261222.json) · [测试](../tests/test_lc_route_news.py) |
| 94 | [预制备货能否单独解释厂库水平](94_lc_advance_limit.md) | [程序](../scripts/lc_evidence/advance_limit.py) · [结果](validation/lc_evidence_advance_limit_20261222.json) · [测试](../tests/test_lc_advance_limit.py) |
| 95 | [一条共同的原料信号，能否解释三种工艺分化](95_lc_route_dimension.md) | [程序](../scripts/lc_evidence/route_dimension.py) · [结果](validation/lc_evidence_route_dimension_20261222.json) · [测试](../tests/test_lc_dispatch_bounds_joint.py) |
| 96 | [价量相关为何反向，调整冲击方差能否补齐](96_lc_dispatch_moments.md) | [程序](../scripts/lc_evidence/dispatch_moments.py) · [结果](validation/lc_evidence_dispatch_moments_20261222.json) · [测试](../tests/test_lc_dispatch_bounds_joint.py) |
| 97 | [2026 年 12 月 22 日　分工艺、订单、库存与期现价格的联合核验](97_lc_dispatch_review.md) | [程序](../scripts/lc_evidence/dispatch_paths.py) · [结果](validation/lc_evidence_dispatch_joint_20261222.json) · [测试](../tests/test_lc_dispatch_joint.py) |
| 98 | [27 个月样本能否解释价量相关反向](98_lc_dispatch_sampling.md) | [程序](../scripts/lc_evidence/dispatch_sampling.py) · [结果](validation/lc_evidence_dispatch_sampling_20261222.json) · [测试](../tests/test_lc_dispatch_sampling.py) |
| 99 | [扣除调查产能和固定季节差异，工艺分化仍有多大](99_lc_intensity_dimension.md) | [程序](../scripts/lc_evidence/intensity_dimension.py) · [结果](validation/lc_evidence_intensity_dimension_20261222.json) · [测试](../tests/test_lc_intensity_dimension.py) |
| 100 | [只增加三种独立于需求的工艺供给变化，能否解释分化](100_lc_dispatch_contrast.md) | [程序](../scripts/lc_evidence/dispatch_contrast.py) · [结果](validation/lc_evidence_dispatch_contrast_20261222.json) · [测试](../tests/test_lc_dispatch_joint.py) |
| 101 | [边际增产由哪条工艺承担](101_lc_marginal_routes.md) | [程序](../scripts/lc_evidence/marginal_routes.py) · [结果](validation/lc_evidence_marginal_screen_20261223.json) |
| 102 | [材料排产能提前区分哪条锂盐生产线会增产吗](102_lc_plan_composition.md) | [程序](../scripts/lc_evidence/plan_composition.py) · [结果](validation/lc_evidence_plan_composition_20261223.json) · [测试](../tests/test_lc_plan_composition.py) |
| 103 | [两套厂库数能否由同一批货的提货时差解释](103_lc_pickup_bridge.md) | [程序](../scripts/lc_evidence/pickup_bridge.py) · [结果](validation/lc_evidence_pickup_bridge_20261223.json) · [测试](../tests/test_lc_pickup_bridge.py) |
| 104 | [连续冲击下，如何保留债券财富并提高政策精度](104_lc_wealth_tail.md) | [程序](../scripts/lc_evidence/wealth_tail.py) · [结果](validation/lc_evidence_wealth_tail_20261223.json) · [测试](../tests/test_lc_wealth_tail.py) |
| 105 | [即使每月任选开工与委外比例，能否解释调查产量构成](105_lc_marginal_region.md) | [程序](../scripts/lc_evidence/marginal_region.py) · [结果](validation/lc_evidence_marginal_region_20261223.json) |
| 106 | [夜间实验第一轮　分工艺接单与库存交付](106_lc_marginal_report.md) | [程序](../scripts/lc_evidence/marginal_audit.py) · [结果](validation/lc_evidence_marginal_report_20261223.json) |

[返回分主题目录](#分主题目录)

<a name="section-107"></a>

### 107–122　需求预告、产线停复工与期现联合检验

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 107 | [报价先后能否解释当期涨跌与期货升贴水反向](107_lc_quote_alignment.md) | [程序](../scripts/lc_evidence/quote_alignment.py) · [结果](validation/lc_evidence_quote_alignment_20261223.json) · [测试](../tests/test_lc_quote_alignment.py) |
| 108 | [让每种工艺单独停机或满产，能否解释产量份额](108_lc_marginal_bounds.md) | [程序](../scripts/lc_evidence/marginal_bounds.py) · [结果](validation/lc_evidence_marginal_bounds_20261223.json) · [测试](../tests/test_lc_marginal_bounds.py) |
| 109 | [提货解释再核对，假期产量可以查到哪一天](109_lc_stock_cutoff.md) | [程序](../scripts/lc_evidence/stock_cutoff.py) · [结果](validation/lc_evidence_stock_cutoff_20261223.json) · [测试](../tests/test_lc_stock_cutoff.py) |
| 110 | [提前看到需求能否同时解释价量、厂库和升贴水](110_lc_marginal_timing.md) | [程序](../scripts/lc_evidence/marginal_news.py) · [结果](validation/lc_evidence_marginal_timing_20261223.json) · [测试](../tests/test_lc_marginal_timing.py) |
| 111 | [工人与产业链同时改变债券头寸时，近似解能用多远](111_lc_wealth_atlas.md) | [程序](../scripts/lc_evidence/wealth_atlas_centers.py) · [结果](validation/lc_evidence_wealth_atlas_20261223.json) · [测试](../tests/test_lc_wealth_atlas.py) |
| 112 | [得知需求后分两个月兑现，能否同时解释库存和期现价格](112_lc_queued_release.md) | [程序](../scripts/lc_evidence/queued_policy.py) · [结果](validation/lc_evidence_structural_q_20261223.json) |
| 113 | [第二份排产预告能解释期货重新报价吗](113_lc_revision_clock.md) | [程序](../scripts/lc_evidence/revision_clock.py) · [结果](validation/lc_evidence_revision_clock_scope_20261223.json) · [测试](../tests/test_lc_revision_clock.py) |
| 114 | [厂线停复产、试产合格与库存结算的实物核对](114_lc_plant_availability.md) | [程序](../scripts/lc_evidence/plant_availability_sources.py) · [结果](validation/lc_evidence_plant_availability_20261223.json) |
| 115 | [把代加工未结算量加回库存，能否解释价库与期现关系](115_lc_settlement_bridge.md) | [程序](../scripts/lc_evidence/settlement_bridge.py) · [结果](validation/lc_evidence_settlement_bridge_20261223.json) · [测试](../tests/test_lc_settlement_bridge.py) |
| 116 | [期货到期时，模型中的下一期价格对应什么](116_lc_contract_target.md) | [程序](../scripts/lc_evidence/contract_target.py) · [结果](validation/lc_evidence_contract_target_sources_20261223.json) · [测试](../tests/test_lc_contract_target.py) |
| 117 | [厂内有货、客户有货与加工未结算能否分开](117_lc_settlement_stock.md) | [程序](../scripts/lc_evidence/settlement_stock.py) · [结果](validation/lc_evidence_settlement_stock_20261223.json) |
| 118 | [把三条工艺的开工决定分开，能解释多少产量变化](118_lc_independent_plants.md) | [程序](../scripts/lc_evidence/plant_decision.py) · [结果](validation/lc_evidence_structural_p_20261223.json) |
| 119 | [把价格、产量和在厂库存放在同一本账上](119_lc_price_report.md) | [程序](../scripts/lc_evidence/price_identity.py) · [结果](validation/lc_evidence_price_report_20261223.json) · [测试](../tests/test_lc_price_release.py) |
| 120 | [同一条需求消息，为何能同时引出涨价增产和降价增产](120_lc_transmission.md) | [程序](../scripts/lc_evidence/transmission_paths.py) · [结果](validation/lc_evidence_transmission_20261223.json) · [测试](../tests/test_lc_transmission_release.py) |
| 121 | [停产消息怎样改变排产、库存和期现价格](121_lc_outage_news.md) | [程序](../scripts/lc_evidence/plant_decision.py) · [结果](validation/lc_evidence_outage_news_20261223.json) |
| 121b | [加入停产前两个月，检验哪些时间安排有辨别力](121b_lc_outage_evidence.md) | [程序](../scripts/lc_evidence/outage_sources.py) · [结果](validation/lc_evidence_outage_evidence_20261223.json) |
| 122 | [同一批月份里，价量、厂库和升贴水能否一起解释](122_lc_target_precision.md) | [程序](../scripts/lc_evidence/target_precision.py) · [结果](validation/lc_evidence_target_precision_20261223.json) · [测试](../tests/test_lc_target_precision.py) |

[返回分主题目录](#分主题目录)

<a name="section-123"></a>

### 123–140　订单分期、设备冲击与工艺分化

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 123 | [需求消息可以分期兑现，联合偏差能否消失](123_lc_news_span.md) | [程序](../scripts/lc_evidence/news_span.py) · [结果](validation/lc_evidence_news_span_20261223.json) · [测试](../tests/test_lc_news_span.py) |
| 124 | [到期报价偏差究竟能说明什么](124_lc_forecast_boundary.md) | [程序](../scripts/lc_evidence/forecast_boundary.py) · [结果](validation/lc_evidence_forecast_boundary_20261223.json) · [测试](../tests/test_lc_forecast_boundary.py) |
| 125 | [把同一条需求消息分三个月兑现，能否同时解释四个方向](125_lc_timing_simplex.md) | [程序](../scripts/lc_evidence/timing_simplex.py) · [结果](validation/lc_evidence_timing_simplex_20261223.json) · [测试](../tests/test_lc_timing_simplex.py) |
| 126 | [订单逐月兑现与月内改排产能否解释四项市场关系](126_lc_policy_calendar.md) | [程序](../scripts/lc_evidence/policy_calendar.py) · [结果](validation/lc_evidence_policy_calendar_m_20261223.json) · [测试](../tests/test_lc_calendar_release.py) |
| 127 | [月初到第十个交易日，升贴水和现货涨跌为什么由负相关变成正相关](127_lc_within_quote.md) | [程序](../scripts/lc_evidence/within_quote.py) · [结果](validation/lc_evidence_within_quote_20261223.json) · [测试](../tests/test_lc_within_quote.py) |
| 128 | [兼容产线要有多大，才足以改变分工艺产量](128_lc_mixed_lines.md) | [程序](../scripts/lc_evidence/mixed_lines.py) · [结果](validation/lc_evidence_mixed_lines_20261223.json) · [测试](../tests/test_lc_mixed_lines.py) |
| 129 | [可售货、卖方备货和客户货能否解释两套厂库调查](129_lc_stock_joint_mask.md) | [程序](../scripts/lc_evidence/policy_calendar.py) · [结果](validation/lc_evidence_stock_joint_mask_20261223.json) · [测试](../tests/test_lc_stock_joint_mask.py) |
| 130 | [仓单量能解释月内升贴水变化吗](130_lc_warrant_clock.md) | [程序](../scripts/lc_evidence/warrant_clock.py) · [结果](validation/lc_evidence_warrant_clock_20261223.json) · [测试](../tests/test_lc_warrant_clock.py) |
| 131 | [检修、产品切换和盐湖爬坡能为生产模型提供哪些约束](131_lc_plant_actuals.md) | [程序](../scripts/lc_evidence/plant_actuals.py) · [结果](validation/lc_evidence_plant_actuals_20261223.json) · [测试](../tests/test_lc_plant_actuals.py) |
| 132 | [需求分期与分工艺开工同时进入均衡](132_lc_plant_queue.md) | [程序](../scripts/lc_evidence/plant_queue.py) · [结果](validation/lc_evidence_plant_queue_20261223.json) · [测试](../tests/test_lc_plant_queue.py) |
| 133 | [把样本缩到同样长，能解释多少偏差](133_lc_joint_distance.md) | [程序](../scripts/lc_evidence/joint_distance.py) · [结果](validation/lc_evidence_joint_distance_scope_20261223.json) · [测试](../tests/test_lc_joint_distance.py) |
| 134 | [允许调整委外加工比例后，能识别多少客户库存](134_lc_toll_choice.md) | [程序](../scripts/lc_evidence/toll_choice.py) · [结果](validation/lc_evidence_toll_choice_20261223.json) |
| 135 | [独立的分工艺设备消息能补上相对产量波动吗](135_lc_availability_mix.md) | [程序](../scripts/lc_evidence/availability_mix.py) · [结果](validation/lc_evidence_availability_mix_20261223.json) · [测试](../tests/test_lc_availability_mix.py) |
| 136 | [需求分期兑现时，分工艺设备消息能解释哪些价量关系](136_lc_queued_availability.md) | [程序](../scripts/lc_evidence/queued_availability_path.py) · [结果](validation/lc_evidence_queued_availability_20261223.json) · [测试](../tests/test_lc_queued_availability.py) |
| 138 | [月长、单月和报价日能否解释价量缺口](138_lc_month_sensitivity.md) | [程序](../scripts/lc_evidence/month_sensitivity.py) · [结果](validation/lc_evidence_month_sensitivity_scope_20261223.json) · [测试](../tests/test_lc_month_sensitivity.py) |
| 139 | [把设备消息改得更稀疏，能解释样本增加四个月后的变化吗](139_lc_window_risk.md) | [程序](../scripts/lc_evidence/window_risk.py) · [结果](validation/lc_evidence_window_risk_scope_20261223.json) · [测试](../tests/test_lc_window_risk.py) |
| 140 | [价格的变动集中在新增月份，产量的变动留在前段](140_lc_increment.md) | [程序](../scripts/lc_evidence/increment.py) · [结果](validation/lc_evidence_increment_scope_20261223.json) · [测试](../tests/test_lc_increment.py) |

[返回分主题目录](#分主题目录)

<a name="section-141"></a>

### 141–153　矿源供应、原料储备与期货持仓约束

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 141 | [2025 年夏季，矿山消息来得及解释哪些变化](141_lc_summer_timing.md) | [程序](../scripts/lc_evidence/summer_timing_sources.py) · [结果](validation/lc_evidence_summer_timing_scope_20261223.json) · [测试](../tests/test_lc_summer_timing.py) |
| 142 | [2025 年初产量为何大起大落，价格却跟得很弱](142_lc_winter_output.md) | [程序](../scripts/lc_evidence/winter_output_sources.py) · [结果](validation/lc_evidence_winter_output_20261223.json) · [测试](../tests/test_lc_winter_output.py) |
| 143 | [矿山供货减少与冶炼产线停工要分开处理](143_lc_feed_access.md) | [程序](../scripts/lc_evidence/feed_access.py) · [结果](validation/lc_evidence_feed_scope_20261223.json) · [测试](../tests/test_lc_feed_response.py) |
| 144 | [矿源少到货时，原料储备能缓冲多久](144_lc_feed_boundary.md) | [程序](../scripts/lc_evidence/feed_access.py) · [结果](validation/lc_evidence_feed_boundary_20261223.json) · [测试](../tests/test_lc_feed_boundary.py) |
| 145 | [把原料采购和分线生产放回随机均衡](145_lc_feed_review.md) | [程序](../scripts/lc_evidence/feed_jet.py) · [结果](validation/lc_evidence_feed_review_20261223.json) |
| 146 | [用次月合约给模型持仓定一个数量上限](146_lc_position_capacity.md) | [程序](../scripts/lc_evidence/position_sources.py) · [结果](validation/lc_evidence_position_capacity_20261223.json) · [测试](../tests/test_lc_position_capacity.py) |
| 147 | [原料储备与首月期货结算能否分开判断](147_lc_feed_settlement.md) | [程序](../scripts/lc_evidence/feed_settlement.py) · [结果](validation/lc_evidence_feed_settlement_20261223.json) · [测试](../tests/test_lc_feed_settlement.py) |
| 148 | [交割价不等于到期现货，能否解释偏大的期货持仓](148_lc_contract_hedge.md) | [程序](../scripts/lc_evidence/contract_hedge.py) · [结果](validation/lc_evidence_contract_hedge_20261223.json) · [测试](../tests/test_lc_contract_hedge.py) |
| 149 | [逐合约日终持仓能否支持规模检验](149_lc_position_bars.md) | [程序](../scripts/lc_evidence/position_bars.py) · [结果](validation/lc_evidence_position_bars_20261223.json) · [测试](../tests/test_lc_position_bars.py) |
| 150 | [原料与开工政策能走多远](150_lc_feed_tail.md) | [程序](../scripts/lc_evidence/feed_tail.py) · [结果](validation/lc_evidence_feed_domain_20261223.json) · [测试](../tests/test_lc_feed_tail.py) |
| 151 | [把同一个修正带到全部后继决策](151_lc_feed_projection.md) | [程序](../scripts/lc_evidence/feed_points.py) · [结果](validation/lc_evidence_feed_outcomes_20261223.json) · [测试](../tests/test_lc_projected_release.py) |
| 153 | [能解释价量波动的冲击组合，需要多少期货持仓](153_lc_feed_frontier.md) | [程序](../scripts/lc_evidence/feed_frontier.py) · [结果](validation/lc_evidence_feed_frontier_20261223.json) · [测试](../tests/test_lc_feed_frontier_dual.py) |

[返回分主题目录](#分主题目录)

<a name="section-154"></a>

### 154–171　库存归属、履约备货与期货结算

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 154 | [厂库和产量反向，能否只用货权和销账时间解释](154_lc_feed_book.md) | [程序](../scripts/lc_evidence/feed_book.py) · [结果](validation/lc_evidence_feed_book_20261223.json) · [测试](../tests/test_lc_feed_book_independent.py) |
| 155 | [月表的量库反向会不会只是一条短历史的巧合](155_lc_feed_sampling.md) | [程序](../scripts/lc_evidence/feed_sampling.py) · [结果](validation/lc_evidence_feed_sampling_20261223.json) · [测试](../tests/test_lc_feed_sampling.py) |
| 156 | [如果提货速度随行情变化，一个共同变量够不够](156_lc_feed_common.md) | [程序](../scripts/lc_evidence/feed_common.py) · [结果](validation/lc_evidence_feed_common_20261223.json) · [测试](../tests/test_lc_feed_common.py) |
| 157 | [价格、排产和三类成品库存](157_lc_feed_accounts.md) | [程序](../scripts/lc_evidence/feed_accounts.py) · [结果](validation/lc_evidence_feed_accounts_20261223.json) |
| 158 | [提前把货做出来，对下游值多少钱](158_lc_feed_cost.md) | [程序](../scripts/lc_evidence/feed_advance_cost.py) · [结果](validation/lc_evidence_feed_advance_cost_20261223.json) |
| 159 | [企业预付款、锁价和实物备货能否画等号](159_lc_advance_contracts.md) | [程序](../scripts/lc_evidence/advance_contracts.py) · [结果](validation/lc_evidence_advance_contracts_20261223.json) · [测试](../tests/test_lc_advance_contracts.py) |
| 160 | [碳酸锂机制实验进展｜2026 年 12 月 23 日](160_lc_research_decision.md) | — |
| 161 | [签约时先锁价，能少用多少期货](161_lc_feed_embedded.md) | [程序](../scripts/lc_evidence/feed_embedded.py) · [结果](validation/lc_evidence_feed_embedded_20261223.json) · [测试](../tests/test_lc_feed_embedded.py) |
| 162 | [备货要求提前，会把哪一个月的生产拉起来](162_lc_feed_staging.md) | [程序](../scripts/lc_evidence/feed_staging.py) · [结果](validation/lc_evidence_feed_staging_20261223.json) · [测试](../tests/test_lc_feed_staging.py) |
| 163 | [按真实价格波动放大以后，还剩多少可售货和委外能力](163_lc_feed_scale.md) | [结果](validation/lc_evidence_feed_scale_20261223.json) |
| 164 | [一条订单消息能否同时改变需求、成本和备货时间](164_lc_feed_link.md) | [程序](../scripts/lc_evidence/feed_link.py) · [结果](validation/lc_evidence_feed_link_20261223.json) · [测试](../tests/test_lc_feed_link.py) |
| 165 | [为什么下个月的涨跌会卡住期货方程](165_lc_feed_forecast.md) | [结果](validation/lc_evidence_feed_centering_20261223.json) |
| 166 | [如果夏季消息突然变大，能解释多少](166_lc_feed_event.md) | [程序](../scripts/lc_evidence/feed_event.py) · [结果](validation/lc_evidence_feed_event_20261223.json) · [测试](../tests/test_lc_feed_event.py) |
| 167 | [先核对合约付多少钱，再解释风险溢价](167_lc_feed_predictable.md) | [结果](validation/lc_evidence_feed_predictable_20261223.json) · [测试](../tests/test_lc_feed_predictable.py) |
| 168 | [把一段市场记录与许多条模拟历史分开比较](168_lc_feed_windows.md) | [结果](validation/lc_evidence_feed_windows_20261223.json) · [测试](../tests/test_lc_feed_windows.py) |
| 169 | [多头持有到交割，期货盈亏与收货成本怎样对账](169_lc_feed_cashflows.md) | [程序](../scripts/lc_evidence/feed_cashflows.py) · [结果](validation/lc_evidence_feed_cashflows_20261223.json) · [测试](../tests/test_lc_feed_cashflows.py) |
| 170 | [临时互借班次，能否把委外订单做完](170_lc_line_recourse.md) | [程序](../scripts/lc_evidence/line_recourse.py) · [结果](validation/lc_evidence_line_recourse_20261223.json) · [测试](../tests/test_lc_line_recourse.py) |
| 171 | [期货报价能否预测现货，与能否减小采购预算偏差](171_lc_quote_use.md) | [程序](../scripts/lc_evidence/quote_use.py) · [结果](validation/lc_evidence_quote_use_20261223.json) · [测试](../tests/test_lc_quote_use.py) |

[返回分主题目录](#分主题目录)

<a name="section-172"></a>

### 172–189　工艺选择、产线调度与高库存检验

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 172 | [哪种生产假设值得保留，哪种偏差不能靠厂库口径消除](172_lc_panel_choice.md) | [程序](../scripts/lc_evidence/panel_choice.py) · [结果](validation/lc_evidence_panel_choice_20261223.json) · [测试](../tests/test_lc_panel_choice.py) |
| 173 | [厂库中有多少货能直接进入生产企业的库存决策](173_lc_stock_branch.md) | [程序](../scripts/lc_evidence/feed_audit.py) · [结果](validation/lc_evidence_stock_branch_20261223.json) · [测试](../tests/test_lc_stock_branch.py) |
| 174 | [两条线的产量此消彼长，为什么期货升贴水可以不变](174_lc_neutral_routing.md) | [程序](../scripts/lc_evidence/neutral_routing.py) · [结果](validation/lc_evidence_neutral_routing_20261223.json) · [测试](../tests/test_lc_neutral_routing.py) |
| 175 | [不同工艺独立调配能解释价格与产量的共同变化吗](175_lc_route_association.md) | [程序](../scripts/lc_evidence/route_association.py) · [结果](validation/lc_evidence_route_association_20261223.json) · [测试](../tests/test_lc_route_association.py) |
| 176 | [价格与工艺相对增速为何换符号](176_lc_route_calendar_split.md) | [程序](../scripts/lc_evidence/route_calendar_split.py) · [结果](validation/lc_evidence_route_calendar_split_20261223.json) · [测试](../tests/test_lc_route_calendar_split.py) |
| 177 | [下一轮实验共用哪一套碳酸锂模型](177_lc_main_candidate.md) | [程序](../scripts/lc_evidence/main_candidate.py) · [结果](validation/lc_evidence_main_candidate_20261223.json) · [测试](../tests/test_lc_main_candidate.py) |
| 178 | [去掉 2025 年 8 月，工作基准还占优吗](178_lc_candidate_omission.md) | [程序](../scripts/lc_evidence/candidate_omission.py) · [结果](validation/lc_evidence_candidate_omission_20261223.json) · [测试](../tests/test_lc_candidate_omission.py) |
| 179 | [辉石增产需要多少开动能力和额外原料](179_lc_line_availability.md) | [程序](../scripts/lc_evidence/line_availability.py) · [结果](validation/lc_evidence_line_availability_20261223.json) · [测试](../tests/test_lc_line_availability.py) |
| 180 | [哪几个月必须退出加急分支，待提货要占多少](180_lc_stock_switch_count.md) | [程序](../scripts/lc_evidence/stock_switch_count.py) · [结果](validation/lc_evidence_stock_switch_count_20261223.json) · [测试](../tests/test_lc_stock_switch_count.py) |
| 181 | [正常交货窗口和临时开工能改变多少当月产量](181_lc_contingent_read.md) | [程序](../scripts/lc_evidence/contingent.py) · [结果](validation/lc_evidence_contingent_read_20261223.json) · [测试](../tests/test_lc_contingent_read.py) |
| 182 | [提前一个月知道交货窗口和云母线降载，企业会不会改变排产](182_lc_notice_read.md) | [程序](../scripts/lc_evidence/notice_tree.py) · [结果](validation/lc_evidence_notice_read_20261223.json) · [测试](../tests/test_lc_notice_read.py) |
| 183 | [提高期初可售库存能否替代赶工](183_lc_stock_ladder.md) | [程序](../scripts/lc_evidence/stock_ladder.py) · [结果](validation/lc_evidence_stock_ladder_20261223.json) · [测试](../tests/test_lc_stock_ladder.py) |
| 184 | [把恢复生产的月份也放进随机均衡求解](184_lc_notice_extension.md) | [程序](../scripts/lc_evidence/notice_extension.py) · [结果](validation/lc_evidence_notice_extension_20261223.json) · [测试](../tests/test_lc_notice_extension.py) |
| 185 | [恢复原政策后，自营与委外专线能否分别满足约束](185_lc_dedicated_replay.md) | [程序](../scripts/lc_evidence/dedicated_replay.py) · [结果](validation/lc_evidence_dedicated_replay_20261223.json) · [测试](../tests/test_lc_dedicated_replay.py) |
| 186 | [若月表不计待提货，至少要有多少可售库存](186_lc_free_stock_floor.md) | [程序](../scripts/lc_evidence/free_stock_floor.py) · [结果](validation/lc_evidence_stock_ladder_20261223.json) · [测试](../tests/test_lc_free_stock_floor.py) |
| 187 | [把恢复 G6 后的第四个决策月全部展开](187_lc_terminal_sweep.md) | [程序](../scripts/lc_evidence/terminal_sweep.py) · [结果](validation/lc_evidence_terminal_sweep_20261223.json) · [测试](../tests/test_lc_terminal_sweep.py) |
| 188 | [如果大部分厂库已经划出，月底之后最少要等几天才能提清](188_lc_custody_clock.md) | [程序](../scripts/lc_evidence/custody_clock.py) · [结果](validation/lc_evidence_custody_clock_20261223.json) · [测试](../tests/test_lc_custody_clock.py) |
| 189 | [库存与生产线复核后的模型取舍](189_lc_operating_choice.md) | — |

[返回分主题目录](#分主题目录)

<a name="section-190"></a>

### 190–200　连续降载、原料替代与库存缓冲

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 190 | [厂库差额能否只由盘点时间解释](190_lc_title_scope.md) | [程序](../scripts/lc_evidence/title_scope.py) · [结果](validation/lc_evidence_title_scope_20261223.json) · [测试](../tests/test_lc_title_scope.py) |
| 191 | [矿山停采多久，锂盐厂还能生产多久](191_lc_supply_duration.md) | [程序](../scripts/lc_evidence/supply_duration.py) · [结果](validation/lc_evidence_supply_duration_20261223.json) · [测试](../tests/test_lc_supply_duration.py) |
| 192 | [连续替代八个月，辉石线要增开多少、谁来供料](192_lc_supply_frontier.md) | [程序](../scripts/lc_evidence/supply_frontier.py) · [结果](validation/lc_evidence_supply_frontier_20261223.json) · [测试](../tests/test_lc_supply_frontier.py) |
| 193 | [云母降载多久，辉石能否接上](193_lc_duration_read.md) | [程序](../scripts/lc_evidence/duration_solve.py) · [结果](validation/lc_evidence_duration_read_20261223.json) · [测试](../tests/test_lc_duration_read.py) |
| 194 | [高库存能让企业暂停加急多久](194_lc_high_read.md) | [程序](../scripts/lc_evidence/high_solve.py) · [结果](validation/lc_evidence_high_read_20261223.json) · [测试](../tests/test_lc_high_read.py) |
| 195 | [按最终现货价重算持仓财富](195_lc_settled_read.md) | [程序](../scripts/lc_evidence/settled_tail.py) · [结果](validation/lc_evidence_settled_read_20261223.json) · [测试](../tests/test_lc_settled_read.py) |
| 196 | [终端二阶近似的步长诊断（C 版）](196_lc_joint_read.md) | [程序](../scripts/lc_evidence/curvature.py) · [结果](validation/lc_evidence_joint_read_20261223.json) · [测试](../tests/test_lc_joint_read.py) |
| 197 | [库存如何改变连续降载与矿料约束的影响](197_lc_robust_read.md) | [程序](../scripts/lc_evidence/robust_curve.py) · [结果](validation/lc_evidence_robust_read_20261223.json) · [测试](../tests/test_lc_robust_read.py) |
| 198 | [库存的缓冲作用是否只来自生产企业变富](198_lc_funding_read.md) | [程序](../scripts/lc_evidence/funding_solve.py) · [结果](validation/lc_evidence_funding_read_20261223.json) · [测试](../tests/test_lc_funding_read.py) |
| 199 | [末期消费调整怎样进入债券和库存误差](199_lc_terminal_terms.md) | [程序](../scripts/lc_evidence/terminal_terms.py) · [结果](validation/lc_evidence_terminal_terms_20261223.json) · [测试](../tests/test_lc_terminal_terms.py) |
| 199b | [第四个月的超差是否集中在极端历史](199b_lc_terminal_census.md) | [程序](../scripts/lc_evidence/terminal_census.py) · [结果](validation/lc_evidence_terminal_census_20261223.json) · [测试](../tests/test_lc_terminal_census.py) |
| 200 | [高库存、货权与供给限制后的模型选择](200_lc_model_choice.md) | — |

[返回分主题目录](#分主题目录)

<a name="section-201"></a>

### 201–215　高库存过渡、长期求解与市场对照

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 201 | [高库存消化后，能否接回原有随机政策](201_lc_return_domain.md) | [程序](../scripts/lc_evidence/return_domain.py) · [结果](validation/lc_evidence_return_domain_20261223.json) · [测试](../tests/test_lc_return_domain.py) |
| 202 | [让第四个月的决策也接受原方程检验](202_lc_bridge_read.md) | [程序](../scripts/lc_evidence/continuation.py) · [结果](validation/lc_evidence_bridge_read_20261223.json) |
| 203 | [把后继决策的误差带回当期](203_lc_lookahead.md) | [程序](../scripts/lc_evidence/lookahead.py) · [结果](validation/lc_evidence_lookahead_20261223.json) · [测试](../tests/test_lc_linked_rule.py) |
| 204 | [从高库存开局到长期规则](204_lc_linked_rule.md) | [程序](../scripts/lc_evidence/shift_tail.py) · [结果](validation/lc_evidence_linked_rule_20261223.json) |
| 205 | [在同一组创新上比较长期延续](205_lc_paired_exit.md) | [程序](../scripts/lc_evidence/paired_exit.py) · [结果](validation/lc_evidence_paired_exit_20261223.json) |
| 206 | [修正延续规则后再做四量联合检验](206_lc_linked_market.md) | [程序](../scripts/lc_evidence/linked_market.py) · [结果](validation/lc_evidence_linked_market_20261223.json) |
| 207 | [价格和产量接近时，库存与期货升贴水还能对上吗](207_lc_market_joint.md) | [程序](../scripts/lc_evidence/market_joint.py) · [结果](validation/lc_evidence_market_joint_20261223.json) · [测试](../tests/test_lc_market_joint.py) |
| 208 | [库存与升贴水为何在 G6 中高度同向](208_lc_basis_parts.md) | [程序](../scripts/lc_evidence/basis_parts.py) · [结果](validation/lc_evidence_basis_parts_20261223.json) · [测试](../tests/test_lc_basis_parts.py) |
| 209 | [模型生成的 15 个月样本能否覆盖市场观测](209_lc_matched_windows.md) | [程序](../scripts/lc_evidence/matched_windows.py) · [结果](validation/lc_evidence_matched_windows_20261223.json) · [测试](../tests/test_lc_matched_windows.py) |
| 210 | [从第 60 个月继续到第 120 个月](210_lc_extension.md) | [程序](../scripts/lc_evidence/extension.py) · [结果](validation/lc_evidence_extension_20261223.json) |
| 211 | [长期误差集中在哪些状态](211_lc_tail_diagnosis.md) | [程序](../scripts/lc_evidence/tail_diagnosis.py) · [结果](validation/lc_evidence_tail_diagnosis_20261223.json) |
| 212 | [扩大训练范围能否修复原有失败状态](212_lc_wider_probe.md) | [程序](../scripts/lc_evidence/wider_tail.py) · [结果](validation/lc_evidence_wider_probe_20261223.json) |
| 213 | [当前模型取舍与可用范围](213_lc_selection.md) | — |
| 214 | [扩大远期状态覆盖后，从开局重算 120 个月](214_lc_long_rule.md) | [程序](../scripts/lc_evidence/long_rule.py) · [结果](validation/lc_evidence_long_rule_20261223.json) |
| 215 | [120 期延续政策能否同时解释价量、厂库和升贴水](215_lc_long_market.md) | [程序](../scripts/lc_evidence/long_market.py) · [结果](validation/lc_evidence_long_market_20261223.json) · [测试](../tests/test_lc_long_market.py) |

[返回分主题目录](#分主题目录)

<a name="section-216"></a>

### 216–227　调库成本、排产预告与升贴水

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 216 | [批次、发货验收和盘点月长能否解释厂库偏差](216_lc_pickup_observation.md) | [程序](../scripts/lc_evidence/pickup_observation.py) · [结果](validation/lc_evidence_pickup_observation_20261224.json) · [测试](../tests/test_lc_pickup_observation.py) |
| 217 | [厂库增加时，次月现货真的跟着涨吗](217_lc_realized_gap.md) | [程序](../scripts/lc_evidence/realized_gap.py) · [结果](validation/lc_evidence_realized_gap_20261224.json) · [测试](../tests/test_lc_realized_gap.py) |
| 218 | [把可售库存的调整成本和持有成本分开核对](218_lc_storage_scale.md) | [程序](../scripts/lc_evidence/storage_scale.py) · [结果](validation/lc_evidence_storage_scale_20261224.json) · [测试](../tests/test_lc_storage_scale.py) |
| 219 | [上月厂库能否解释当月期货升贴水](219_lc_quote_inventory.md) | [程序](../scripts/lc_evidence/quote_inventory.py) · [结果](validation/lc_evidence_quote_inventory_20261224.json) · [测试](../tests/test_lc_quote_inventory.py) |
| 220 | [降低调库成本，能同时改善价量、价库和升贴水吗](220_lc_stock_tradeoff.md) | [程序](../scripts/lc_evidence/stock_tradeoff.py) · [结果](validation/lc_evidence_stock_tradeoff_20261224.json) · [测试](../tests/test_lc_stock_tradeoff.py) |
| 221 | [降低持货费能否解释库存与升贴水的偏差](221_lc_carry_level.md) | [程序](../scripts/lc_evidence/carry_level.py) · [结果](validation/lc_evidence_carry_level_20261224.json) · [测试](../tests/test_lc_carry_level.py) |
| 222 | [同一组冲击下重求三套库存政策](222_lc_stock_selection.md) | [程序](../scripts/lc_evidence/stock_refit.py) · [结果](validation/lc_evidence_stock_selection_20261224.json) · [测试](../tests/test_lc_stock_selection.py) |
| 223 | [合同提前备货能否同时解释厂库规模与下月生产](223_lc_ready_share.md) | [程序](../scripts/lc_evidence/ready_share.py) · [结果](validation/lc_evidence_ready_share_20261224.json) · [测试](../tests/test_lc_ready_share.py) |
| 224 | [上月厂库与本月产量的关系出现在排产还是执行](224_lc_stock_schedule.md) | [程序](../scripts/lc_evidence/stock_schedule.py) · [结果](validation/lc_evidence_stock_schedule_20261224.json) · [测试](../tests/test_lc_stock_schedule.py) |
| 225 | [把生产月内的新消息计入预告，能解释排产与实际的偏离吗](225_lc_schedule_information.md) | [程序](../scripts/lc_evidence/schedule_information.py) · [结果](validation/lc_evidence_schedule_information_20261224.json) · [测试](../tests/test_lc_schedule_information.py) |
| 226 | [独立起始冲击下的 120 个月联合检验](226_lc_stock_extension.md) | [程序](../scripts/lc_evidence/stock_extension.py) · [结果](validation/lc_evidence_stock_extension_20261224.json) · [测试](../tests/test_lc_stock_extension.py) |
| 227 | [厂库、排产与定价检验后的模型取舍](227_lc_stock_decision.md) | — |

[返回分主题目录](#分主题目录)

<a name="section-228"></a>

### 228–242　合同改期、生产偏差与报价时点

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 228 | [山西东拓的交货账能否从月末追到发货日](228_lc_contract_balance.md) | [程序](../scripts/lc_evidence/contract_balance.py) · [结果](validation/lc_evidence_contract_balance_20261224.json) · [测试](../tests/test_lc_contract_balance.py) |
| 229 | [上月厂库增加后，本月产量会低于预告吗](229_lc_plan_error.md) | [程序](../scripts/lc_evidence/plan_error.py) · [结果](validation/lc_evidence_plan_error_20261224.json) · [测试](../tests/test_lc_plan_error.py) |
| 230 | [到期已备好的货，客户是否愿意再存一个月](230_lc_pickup_option.md) | [程序](../scripts/lc_evidence/pickup_option.py) · [结果](validation/lc_evidence_pickup_option_20261224.json) · [测试](../tests/test_lc_pickup_option.py) |
| 231 | [允许未制成合同货跨月改期，能同时改善排产和价库关系吗](231_lc_call_off_screen.md) | [程序](../scripts/lc_evidence/call_off.py) · [结果](validation/lc_evidence_call_off_screen_20261224.json) · [测试](../tests/test_lc_call_off_screen.py) |
| 232 | [尚未生产的合同货，按原计划执行需要多高的改期费用](232_lc_call_off_margin.md) | [程序](../scripts/lc_evidence/call_off_margin.py) · [结果](validation/lc_evidence_call_off_margin_20261224.json) · [测试](../tests/test_lc_call_off_margin.py) |
| 233 | [一次改期对生产、可售库存和厂内实物的影响](233_lc_call_off_pair.md) | [程序](../scripts/lc_evidence/call_off_tree.py) · [结果](validation/lc_evidence_call_off_pair_20261224.json) · [测试](../tests/test_lc_call_off_pair.py) |
| 234 | [厂库增加后，是下月预告偏高，还是产量回落](234_lc_week_dispatch.md) | [程序](../scripts/lc_evidence/week_dispatch.py) · [结果](validation/lc_evidence_week_dispatch_20261224.json) · [测试](../tests/test_lc_week_dispatch.py) |
| 235 | [提前备货计入厂库的比例能否解释市场差距](235_lc_call_off_weight.md) | [程序](../scripts/lc_evidence/market_joint.py) · [结果](validation/lc_evidence_call_off_weight_20261224.json) · [测试](../tests/test_lc_call_off_weight.py) |
| 236 | [从原件取回五个月的第十日价格与厂库区间](236_lc_late_overlap.md) | [程序](../scripts/lc_evidence/late_overlap.py) · [结果](validation/lc_evidence_late_overlap_20261225.json) · [测试](../tests/test_lc_late_overlap.py) |
| 237 | [排产偏离和库存调整共用生产资源，能改善哪些关系](237_lc_joint_adjust.md) | [程序](../scripts/lc_evidence/joint_adjust.py) · [结果](validation/lc_evidence_joint_comparison_first_20261225.json) · [测试](../tests/test_lc_joint_comparison.py) |
| 238 | [上月厂库增加后，企业会继续增库吗](238_lc_plan_stock_sign.md) | [程序](../scripts/lc_evidence/plan_stock_sign.py) · [结果](validation/lc_evidence_plan_stock_sign_20261225.json) · [测试](../tests/test_lc_plan_stock_sign.py) |
| 239 | [早期市场的价量和价库关系能否延续到后段](239_lc_late_signs.md) | [程序](../scripts/lc_evidence/late_signs.py) · [结果](validation/lc_evidence_late_signs_20261225.json) · [测试](../tests/test_lc_late_signs.py) |
| 240 | [现货涨幅与升贴水的关系为何在后期翻向](240_lc_quote_split.md) | [程序](../scripts/lc_evidence/quote_split.py) · [结果](validation/lc_evidence_quote_split_20261225.json) · [测试](../tests/test_lc_quote_split.py) |
| 241 | [现货涨幅与期货升贴水的关系会随取价日改变吗](241_lc_quote_clock_check.md) | [程序](../scripts/lc_evidence/quote_clock_check.py) · [结果](validation/lc_evidence_quote_clock_check_20261225.json) · [测试](../tests/test_lc_quote_clock_check.py) |
| 242 | [日线末档与合约最后交易日相差几天](242_lc_expiry_verify.md) | [程序](../scripts/lc_evidence/expiry_verify.py) · [结果](validation/lc_evidence_expiry_verify_20261225.json) · [测试](../tests/test_lc_expiry_verify.py) |

[返回分主题目录](#分主题目录)

<a name="section-243"></a>

### 243–254　远期误差、厂库调查与样本延长

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 243 | [远期财富偏离后，怎样保持原均衡精度](243_lc_rule_coverage.md) | [结果](validation/lc_evidence_rule_coverage_20261225.json) |
| 244 | [高库存起步，远期政策能否接回开局](244_lc_ratio_bridge.md) | [程序](../scripts/lc_evidence/ratio_bridge.py) · [结果](validation/lc_evidence_ratio_bridge_20261225.json) · [测试](../tests/test_lc_ratio_bridge.py) |
| 245 | [同一月的两份厂库调查为何给出不同信号](245_lc_survey_clock.md) | [程序](../scripts/lc_evidence/survey_clock.py) · [结果](validation/lc_evidence_survey_clock_20261225.json) · [测试](../tests/test_lc_survey_clock.py) |
| 246 | [两家厂库调查相差一个月吗](246_lc_survey_extension.md) | [程序](../scripts/lc_evidence/survey_extension.py) · [结果](validation/lc_evidence_survey_extension_20261225.json) · [测试](../tests/test_lc_survey_extension.py) |
| 247 | [两家分别统计多少履约货，能否解释厂库方向分歧](247_lc_survey_mix.md) | [程序](../scripts/lc_evidence/survey_mix.py) · [结果](validation/lc_evidence_survey_mix_20261225.json) · [测试](../tests/test_lc_survey_mix.py) |
| 248 | [取回钢联月报后，市场差距集中在哪里](248_lc_reported_market.md) | [程序](../scripts/lc_evidence/reported_market.py) · [结果](validation/lc_evidence_reported_market_20261225.json) · [测试](../tests/test_lc_reported_market.py) |
| 249 | [只改冲击方差和相关性，能否消除市场差距](249_lc_moment_span.md) | [程序](../scripts/lc_evidence/moment_span.py) · [结果](validation/lc_evidence_moment_span_20261225.json) · [测试](../tests/test_lc_moment_span.py) |
| 250 | [把市场差距写成可直接复算的五项组合](250_lc_simple_contrast.md) | [程序](../scripts/lc_evidence/simple_contrast.py) · [结果](validation/lc_evidence_simple_contrast_20261225.json) · [测试](../tests/test_lc_simple_contrast.py) |
| 251 | [钢联冶炼厂月度库存续查至 2026 年 6 月](251_lc_survey_followup.md) | [程序](../scripts/lc_evidence/survey_followup.py) · [结果](validation/lc_evidence_survey_followup_20261225.json) · [测试](../tests/test_lc_survey_followup.py) |
| 252 | [从同一份通惠周报补齐 2026 年 3 至 6 月的分工艺产量](252_lc_production_followup.md) | [程序](../scripts/lc_evidence/production_followup.py) · [结果](validation/lc_evidence_production_followup_20261225.json) · [测试](../tests/test_lc_production_followup.py) |
| 253 | [2026 年 3 至 6 月的生产和厂库是否延续原有关系](253_lc_recent_four.md) | [程序](../scripts/lc_evidence/recent_four.py) · [结果](validation/lc_evidence_recent_four_20261225.json) · [测试](../tests/test_lc_recent_four.py) |
| 254 | [月末实绩里有多少信息在报价时还不可见](254_lc_within_month.md) | [程序](../scripts/lc_evidence/within_month.py) · [结果](validation/lc_evidence_within_month_20261225.json) · [测试](../tests/test_lc_within_month.py) |

[返回分主题目录](#分主题目录)

<a name="section-255"></a>

### 255–268　六组长期复算、排产信息与市场检验

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 255 | [把过渡期前瞻从三层加至四层](255_lc_deep_bridge.md) | [程序](../scripts/lc_evidence/deep_bridge.py) · [结果](validation/lc_evidence_deep_bridge_20261225.json) · [测试](../tests/test_lc_deep_bridge.py) |
| 256 | [六套生产与库存决策的长期复算](256_lc_ratio_joint.md) | [程序](../scripts/lc_evidence/ratio_joint.py) · [结果](validation/lc_evidence_ratio_joint_20261225.json) · [测试](../tests/test_lc_ratio_joint.py) |
| 257 | [钢联国内碳酸锂排产与实绩延至 2026 年 6 月](257_lc_forecast_extension.md) | [程序](../scripts/lc_evidence/forecast_extension.py) · [结果](validation/lc_evidence_forecast_extension_20261225.json) · [测试](../tests/test_lc_forecast_extension.py) |
| 258 | [同月两段报价是否只反映各自新到的消息](258_lc_quote_updates.md) | [程序](../scripts/lc_evidence/quote_updates.py) · [结果](validation/lc_evidence_quote_updates_20261225.json) · [测试](../tests/test_lc_quote_updates.py) |
| 259 | [增库之后，排产预告与实际产量分别发生了什么](259_lc_execution.md) | [程序](../scripts/lc_evidence/execution.py) · [结果](validation/lc_evidence_execution_20261225.json) · [测试](../tests/test_lc_execution.py) |
| 259b | [排产与增库的负向联系是否来自上月产量这个分母](259b_lc_plan_levels.md) | [程序](../scripts/lc_evidence/plan_levels.py) · [结果](validation/lc_evidence_plan_levels_20261225.json) · [测试](../tests/test_lc_plan_levels.py) |
| 260 | [库存增加后，企业会调低生产计划吗](260_lc_internal_plans.md) | [程序](../scripts/lc_evidence/internal_plans.py) · [结果](validation/lc_evidence_internal_plans_20261225.json) · [测试](../tests/test_lc_internal_plans.py) |
| 261 | [过渡期改为逐期拟合全部决策](261_lc_refit_bridge.md) | [程序](../scripts/lc_evidence/refit_bridge.py) · [结果](validation/lc_evidence_refit_bridge_20261225.json) · [测试](../tests/test_lc_refit_bridge.py) |
| 262 | [当期消息与先前状态怎样改变价量和库存关系](262_lc_plan_branches.md) | [程序](../scripts/lc_evidence/plan_branches.py) · [结果](validation/lc_evidence_plan_branch_read_20261225.json) · [测试](../tests/test_lc_plan_branch_read.py) |
| 263 | [训练时的开局与冻结后重求的开局](263_lc_opening_link.md) | [程序](../scripts/lc_evidence/opening_link.py) · [结果](validation/lc_evidence_opening_link_20261225.json) · [测试](../tests/test_lc_opening_link.py) |
| 264 | [排产预告公布前，市场能看见哪一期厂库](264_lc_available_stocks.md) | [程序](../scripts/lc_evidence/available_stocks.py) · [结果](validation/lc_evidence_available_stocks_20261225.json) · [测试](../tests/test_lc_available_stocks.py) |
| 265 | [提高数值精度后再对照实际市场](265_lc_market_candidates.md) | [程序](../scripts/lc_evidence/market_candidates.py) · [结果](validation/lc_evidence_market_candidates_20261225.json) · [测试](../tests/test_lc_market_candidates.py) |
| 266 | [高库存开局的过渡期统一使用逐期二次基底](266_lc_uniform_bridge.md) | [程序](../scripts/lc_evidence/uniform_bridge.py) · [结果](validation/lc_evidence_uniform_bridge_20261225.json) · [测试](../tests/test_lc_uniform_bridge.py) |
| 267 | [区分两批合同货后，库存与排产的关系是否会反向](267_lc_plan_ownership.md) | [程序](../scripts/lc_evidence/plan_ownership.py) · [结果](validation/lc_evidence_plan_ownership_20261225.json) · [测试](../tests/test_lc_plan_ownership.py) |
| 268 | [把厂库报告的公布顺序移入同一路径](268_lc_schedule_calendar.md) | [程序](../scripts/lc_evidence/schedule_calendar.py) · [结果](validation/lc_evidence_schedule_calendar_20261225.json) · [测试](../tests/test_lc_schedule_calendar.py) |

[返回分主题目录](#分主题目录)

<a name="section-269"></a>

### 269–282　库存压力、产量去向与联合匹配

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 269 | [给定订单和原计划，多一批可售库存会怎样](269_lc_inherited_inventory.md) | [程序](../scripts/lc_evidence/inherited_inventory.py) · [结果](validation/lc_evidence_inherited_inventory_read_20261225.json) · [测试](../tests/test_lc_inherited_inventory_read.py) |
| 270 | [单独改变期初库存后，企业到底会不会减产](270_lc_inventory_reset.md) | [程序](../scripts/lc_evidence/inherited_inventory.py) · [结果](validation/lc_evidence_inventory_reset_20261225.json) · [测试](../tests/test_lc_inventory_reset.py) |
| 271 | [四项相关各自落入范围，能否来自同一套市场结果](271_lc_market_overlap.md) | [程序](../scripts/lc_evidence/market_overlap.py) · [结果](validation/lc_evidence_market_overlap_20261225.json) · [测试](../tests/test_lc_market_overlap.py) |
| 272 | [把下月必须加工的合同货单独列出来](272_lc_due_news.md) | [程序](../scripts/lc_evidence/due_news.py) · [结果](validation/lc_evidence_due_news_20261225.json) · [测试](../tests/test_lc_due_news.py) |
| 273 | [下月计划提高，为什么预计实际生产反而下降](273_lc_plan_gap.md) | [程序](../scripts/lc_evidence/plan_gap.py) · [结果](validation/lc_evidence_plan_gap_20261225.json) · [测试](../tests/test_lc_plan_gap.py) |
| 274 | [新旧两批合同货可以分别计入任意比例吗](274_lc_market_shares.md) | [程序](../scripts/lc_evidence/market_shares.py) · [结果](validation/lc_evidence_market_shares_20261225.json) · [测试](../tests/test_lc_market_shares.py) |
| 275 | [能否用同一套库存口径解释两个窗口](275_lc_shared_clock.md) | [程序](../scripts/lc_evidence/shared_clock.py) · [结果](validation/lc_evidence_shared_clock_20261225.json) · [测试](../tests/test_lc_shared_clock.py) |
| 276 | [期初库存压力测试中的超差位置](276_lc_stock_support.md) | [程序](../scripts/lc_evidence/stock_support.py) · [结果](validation/lc_evidence_stock_support_20261225.json) · [测试](../tests/test_lc_stock_support.py) |
| 277 | [给定同一批超差状态，误差来自哪一步](277_lc_failure_rules.md) | [程序](../scripts/lc_evidence/failure_rules.py) · [结果](validation/lc_evidence_failure_rules_20261225.json) · [测试](../tests/test_lc_failure_rules.py) |
| 278 | [移除投影能否改善另一批状态](278_lc_stock_transfer.md) | [程序](../scripts/lc_evidence/stock_transfer.py) · [结果](validation/lc_evidence_stock_transfer_20261225.json) · [测试](../tests/test_lc_stock_transfer.py) |
| 279 | [增库与下月增产同向，产量用在了哪里](279_lc_output_ledger.md) | [程序](../scripts/lc_evidence/output_ledger.py) · [结果](validation/lc_evidence_output_ledger_20261225.json) · [测试](../tests/test_lc_output_ledger.py) |
| 280 | [厂库和下月产量的方向差异来自统计范围吗](280_lc_output_scope.md) | [程序](../scripts/lc_evidence/output_scope.py) · [结果](validation/lc_evidence_output_scope_20261225.json) · [测试](../tests/test_lc_output_scope.py) |
| 281 | [按可观察的厂库变化重算产量去向](281_lc_stock_balance.md) | [程序](../scripts/lc_evidence/stock_balance.py) · [结果](validation/lc_evidence_stock_balance_20261225.json) · [测试](../tests/test_lc_stock_balance.py) |
| 282 | [固定的货权统计范围能解释厂库相对产量的下降吗](282_lc_stock_months.md) | [程序](../scripts/lc_evidence/stock_months.py) · [结果](validation/lc_evidence_stock_months_20261225.json) · [测试](../tests/test_lc_stock_months.py) |

[返回分主题目录](#分主题目录)

<a name="section-283"></a>

### 283–289　库存与财富覆盖、长程验证及实验取舍

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 283 | [把额外可售货纳入拟合能否减少误差](283_lc_augmented_stock.md) | [程序](../scripts/lc_evidence/augmented_stock.py) · [结果](validation/lc_evidence_augmented_stock_20261225.json) · [测试](../tests/test_lc_augmented_stock.py) |
| 284 | [库存相对产量下降，厂库与产量各变了多少](284_lc_stock_scale.md) | [程序](../scripts/lc_evidence/stock_scale.py) · [结果](validation/lc_evidence_stock_scale_20261225.json) · [测试](../tests/test_lc_stock_scale.py) |
| 285 | [库存和金融头寸同时偏离时的数值覆盖](285_lc_wealth_stock.md) | [程序](../scripts/lc_evidence/wealth_stock.py) · [结果](validation/lc_evidence_wealth_stock_20261225.json) · [测试](../tests/test_lc_wealth_stock.py) |
| 286 | [新校正能否覆盖最初的全部超差点](286_lc_failure_return.md) | [程序](../scripts/lc_evidence/failure_return.py) · [结果](validation/lc_evidence_failure_return_20261225.json) · [测试](../tests/test_lc_failure_return.py) |
| 287 | [用新候选自己走完 240 个月](287_lc_candidate_paths.md) | [程序](../scripts/lc_evidence/candidate_paths.py) · [结果](validation/lc_evidence_candidate_paths_20261225.json) · [测试](../tests/test_lc_candidate_paths.py) |
| 288 | [同月生产扩张来自开工率还是生产规模](288_lc_route_scale.md) | [程序](../scripts/lc_evidence/route_scale.py) · [结果](validation/lc_evidence_route_scale_20261225.json) · [测试](../tests/test_lc_route_scale.py) |
| 289 | [2026 年 12 月 25 日实验取舍记录](289_lc_experiment_decision.md) | — |

[返回分主题目录](#分主题目录)

<a name="section-290"></a>

### 290–318　锂辉石扩张、开工率与生产日历

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 290 | [锂辉石提锂的增产，有多少来自同厂产品切换](290_lc_sc_lines.md) | [程序](../scripts/lc_evidence/sc_lines.py) · [结果](validation/lc_evidence_sc_lines_20261225.json) · [测试](../tests/test_lc_sc_lines.py) |
| 291 | [锂辉石原料能否解释产线扩张](291_lc_sc_feed.md) | [程序](../scripts/lc_evidence/sc_feed.py) · [结果](validation/lc_evidence_sc_feed_20261225.json) · [测试](../tests/test_lc_sc_feed.py) |
| 292 | [锂辉石扩张能否从产能图上得到验证](292_lc_sc_denominator.md) | [程序](../scripts/lc_evidence/sc_denominator.py) · [结果](validation/lc_evidence_sc_denominator_20261225.json) · [测试](../tests/test_lc_sc_denominator.py) |
| 293 | [扩展库存训练后，原路径和存量压力点能否全部通过](293_lc_sc_repeat.md) | [程序](../scripts/lc_evidence/sc_paths.py) · [结果](validation/lc_evidence_sc_repeat_20261225.json) · [测试](../tests/test_lc_sc_repeat.py) |
| 294 | [加工负荷和采购到货分别变得更难调整](294_lc_sc_solution.md) | [程序](../scripts/lc_evidence/sc_supply.py) · [结果](validation/lc_evidence_sc_solution_20261225.json) · [测试](../tests/test_lc_sc_solution.py) |
| 295 | [生产规模扩大能解释月度价量关系吗](295_lc_sc_growth.md) | [程序](../scripts/lc_evidence/sc_growth.py) · [结果](validation/lc_evidence_sc_growth_20261225.json) · [测试](../tests/test_lc_sc_growth.py) |
| 296 | [锂辉石线有空余机时，原料能不能跟上](296_lc_sc_entry_read.md) | [程序](../scripts/lc_evidence/sc_paths.py) · [结果](validation/lc_evidence_sc_entry_read_20261225.json) · [测试](../tests/test_lc_sc_entry_read.py) |
| 297 | [原料紧张时，哪些锂盐厂在动用库存](297_lc_sc_rawstock.md) | [程序](../scripts/lc_evidence/sc_rawstock.py) · [结果](validation/lc_evidence_sc_rawstock_20261225.json) · [测试](../tests/test_lc_sc_rawstock.py) |
| 298 | [氢氧化锂减了多少，能判断转产碳酸锂有多大吗](298_lc_sc_switch.md) | [程序](../scripts/lc_evidence/sc_switch.py) · [结果](validation/lc_evidence_sc_switch_20261225.json) · [测试](../tests/test_lc_sc_switch.py) |
| 299 | [产量改用日均或按产能调整，能否同时解释价格、厂库和期现价差](299_lc_sc_market.md) | [程序](../scripts/lc_evidence/sc_targets.py) · [结果](validation/lc_evidence_sc_market_20261225.json) · [测试](../tests/test_lc_sc_market.py) |
| 300 | [同样下月多开一部分时段，提前知道能做什么](300_lc_sc_notice_read.md) | [程序](../scripts/lc_evidence/sc_notice.py) · [结果](validation/lc_evidence_sc_notice_read_20261225.json) · [测试](../tests/test_lc_sc_notice_read.py) |
| 301 | [把实测扩产幅度给足，能覆盖多少同比增产](301_lc_sc_limits.md) | [程序](../scripts/lc_evidence/sc_limits.py) · [结果](validation/lc_evidence_sc_limits_20261225.json) · [测试](../tests/test_lc_sc_limits.py) |
| 302 | [增加加工时段压低价格，为什么价量还会同向](302_lc_sc_covariance.md) | [程序](../scripts/lc_evidence/sc_covariance.py) · [结果](validation/lc_evidence_sc_covariance_20261225.json) · [测试](../tests/test_lc_sc_covariance.py) |
| 303 | [公开排产能解释碳酸锂价量同向吗](303_lc_sc_plan_signal.md) | [程序](../scripts/lc_evidence/sc_plan_signal.py) · [结果](validation/lc_evidence_sc_plan_signal_20261225.json) · [测试](../tests/test_lc_sc_plan_signal.py) |
| 304 | [把行业排产预告当作企业上月计划，能同时解释价格和产量吗](304_lc_sc_signal_link.md) | [程序](../scripts/lc_evidence/sc_signal_link.py) · [结果](validation/lc_evidence_sc_signal_link_20261225.json) · [测试](../tests/test_lc_sc_signal_link.py) |
| 305 | [供给重解与十二组市场对照的取舍](305_lc_sc_decision.md) | — |
| 306 | [新种子下连续运行三百六十个月](306_lc_sc_fresh_read.md) | [程序](../scripts/lc_evidence/sc_fresh.py) · [结果](validation/lc_evidence_sc_fresh_read_20261225.json) · [测试](../tests/test_lc_sc_fresh_read.py) |
| 307 | [把产能变化算足以后，月度负荷还会波动多少](307_lc_sc_util_floor.md) | [程序](../scripts/lc_evidence/sc_util_floor.py) · [结果](validation/lc_evidence_sc_util_floor_20261225.json) · [测试](../tests/test_lc_sc_util_floor.py) |
| 308 | [年产能能直接限制月产量吗？海南星之海的爬坡和转产](308_lc_sc_firm_counter.md) | [程序](../scripts/lc_evidence/sc_firm_counter.py) · [结果](validation/lc_evidence_sc_firm_counter_20261225.json) · [测试](../tests/test_lc_sc_firm_counter.py) |
| 309 | [共同扩张之外，两类工艺的产量在怎样变动](309_lc_sc_mix.md) | [程序](../scripts/lc_evidence/sc_mix.py) · [结果](validation/lc_evidence_sc_mix_20261225.json) · [测试](../tests/test_lc_sc_mix.py) |
| 310 | [扩大金融资产覆盖能否消除调货方案尾部的超差](310_lc_sc_tail_read.md) | [程序](../scripts/lc_evidence/sc_tail.py) · [结果](validation/lc_evidence_sc_tail_read_20261225.json) · [测试](../tests/test_lc_sc_tail_read.py) |
| 311 | [不同工艺的扩产，能解释锂辉石与其他工艺的相对波动吗](311_lc_sc_relative_floor.md) | [程序](../scripts/lc_evidence/sc_relative_floor.py) · [结果](validation/lc_evidence_sc_relative_floor_20261225.json) · [测试](../tests/test_lc_sc_relative_floor.py) |
| 312 | [锂辉石与其他工艺为何仍然同涨同跌](312_lc_sc_synchrony.md) | [程序](../scripts/lc_evidence/plant_decision.py) · [结果](validation/lc_evidence_sc_synchrony_20261225.json) · [测试](../tests/test_lc_sc_synchrony.py) |
| 313 | [辉石增产、其他路线减产，为什么环比仍高度相关](313_lc_sc_event_mix.md) | [程序](../scripts/lc_evidence/sc_event_mix.py) · [结果](validation/lc_evidence_sc_event_mix_20261225.json) · [测试](../tests/test_lc_sc_event_mix.py) |
| 314 | [锂辉石生产约束与主模型取舍](314_lc_sc_decision.md) | — |
| 315 | [扩大合成训练范围后，市场对照结论有没有改变](315_lc_sc_tail_market.md) | [程序](../scripts/lc_evidence/sc_tail_market.py) · [结果](validation/lc_evidence_sc_tail_market_20261225.json) · [测试](../tests/test_lc_sc_tail_market.py) |
| 316 | [进口折量要跨月留多少，才能同时容纳碳酸锂和冶炼氢氧化锂](316_lc_sc_buffer_floor.md) | [程序](../scripts/lc_evidence/sc_buffer_floor.py) · [结果](validation/lc_evidence_sc_buffer_floor_20261225.json) · [测试](../tests/test_lc_sc_buffer_floor.py) |
| 317 | [加密基准政策的高阶近似](317_lc_sc_rich_read.md) | [程序](../scripts/lc_evidence/sc_rich.py) · [结果](validation/lc_evidence_sc_rich_read_20261225.json) · [测试](../tests/test_lc_sc_rich_read.py) |
| 318 | [加密近似在期初库存压力下是否更可靠](318_lc_sc_rich_grid.md) | [程序](../scripts/lc_evidence/sc_rich_grid.py) · [结果](validation/lc_evidence_sc_rich_grid_20261225.json) · [测试](../tests/test_lc_sc_rich_grid.py) |

[返回分主题目录](#分主题目录)

<a name="section-319"></a>

### 319–330　实测月表、工艺构成与同源市场对照

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 319 | [真实数据怎样进入本轮实验](319_lc_emp_calendar.md) | [程序](../scripts/lc_evidence/emp_calendar.py) · [结果](validation/lc_evidence_emp_calendar_20261225.json) · [测试](../tests/test_lc_emp_calendar.py) |
| 320 | [用实际产量确定工艺权重，追溯开工率和版本差异](320_lc_emp_routes.md) | [程序](../scripts/lc_evidence/emp_routes.py) · [结果](validation/lc_evidence_emp_routes_20261225.json) · [测试](../tests/test_lc_emp_routes.py) |
| 321 | [期货报价这一天，能看到哪一期厂库](321_lc_emp_market.md) | [程序](../scripts/lc_evidence/emp_market_data.py) · [结果](validation/lc_evidence_emp_market_20261225.json) · [测试](../tests/test_lc_emp_market.py) |
| 322 | [矿价与排产分别能解释哪一部分生产变化](322_lc_emp_inputs.md) | [程序](../scripts/lc_evidence/emp_inputs_panel.py) · [结果](validation/lc_evidence_emp_inputs_20261225.json) · [测试](../tests/test_lc_emp_inputs.py) |
| 323 | [工艺分化在开工率里能看到多少](323_lc_emp_split.md) | [程序](../scripts/lc_evidence/emp_split.py) · [结果](validation/lc_evidence_emp_split_20261225.json) · [测试](../tests/test_lc_emp_split.py) |
| 324 | [分工艺产量能否分清作业能力与到料约束](324_lc_emp_screen.md) | [程序](../scripts/lc_evidence/emp_supply.py) · [结果](validation/lc_evidence_emp_screen_20261225.json) |
| 325 | [用历史工艺构成重解，能同时解释价格、产量、库存和升贴水吗](325_lc_emp_paired.md) | [程序](../scripts/lc_evidence/emp_anchor.py) · [结果](validation/lc_evidence_emp_paired_20261225.json) · [测试](../tests/test_lc_emp_paired.py) |
| 326 | [2026 年下半年工艺构成与原有固定权重的距离](326_lc_emp_late.md) | [程序](../scripts/lc_evidence/emp_late.py) · [结果](validation/lc_evidence_emp_late_20261225.json) · [测试](../tests/test_lc_emp_late.py) |
| 327 | [分工艺供给候选的独立实数复核](327_lc_emp_supply_audit.md) | [程序](../scripts/lc_evidence/emp_supply.py) · [结果](validation/lc_evidence_emp_screen_20261225.json) · [测试](../tests/test_lc_emp_supply_audit.py) |
| 328 | [海关进口、国内矿山产量和锂盐厂开工能否区分缺料与设备约束](328_lc_emp_ore.md) | [程序](../scripts/lc_evidence/emp_ore_data.py) · [结果](validation/lc_evidence_emp_ore_20261225.json) · [测试](../tests/test_lc_emp_ore.py) |
| 329 | [完整产量时序能多识别多少供给信息](329_lc_emp_shape.md) | [程序](../scripts/lc_evidence/emp_shape.py) · [结果](validation/lc_evidence_emp_shape_20261225.json) · [测试](../tests/test_lc_emp_shape.py) |
| 330 | [2026 年 7 至 11 月能增加几次联合检验](330_lc_emp_validation.md) | [程序](../scripts/lc_evidence/emp_validation.py) · [结果](validation/lc_evidence_emp_validation_20261225.json) · [测试](../tests/test_lc_emp_validation.py) |

[返回分主题目录](#分主题目录)

<a name="section-331"></a>

### 331–338　生产约束、工艺冲击与联合识别

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 331 | [临时增加开工机时和增加可到原料，有什么不同](331_lc_emp_event.md) | [程序](../scripts/lc_evidence/emp_event.py) · [结果](validation/lc_evidence_emp_event_20261225.json) · [测试](../tests/test_lc_emp_event.py) |
| 332 | [补原料账和作业记录，比单纯延长产量序列有用吗](332_lc_emp_discrim.md) | [程序](../scripts/lc_evidence/emp_discrim.py) · [结果](validation/lc_evidence_emp_shape_20261225.json) · [测试](../tests/test_lc_emp_discrim.py) |
| 333 | [真实市场的差距能否只靠改变冲击强弱消除](333_lc_emp_span.md) | [程序](../scripts/lc_evidence/emp_span.py) · [结果](validation/lc_evidence_emp_span_20261225.json) · [测试](../tests/test_lc_emp_span.py) |
| 334 | [矿在谁手里，哪一天才能投料](334_lc_emp_rawstock.md) | [程序](../scripts/lc_evidence/emp_rawstock.py) · [结果](validation/lc_evidence_emp_rawstock_20261225.json) · [测试](../tests/test_lc_emp_rawstock.py) |
| 335 | [同月冲击相关能解释哪些市场关系](335_lc_emp_covariance.md) | [程序](../scripts/lc_evidence/emp_covariance.py) · [结果](validation/lc_evidence_emp_covariance_20261225.json) · [测试](../tests/test_lc_emp_covariance.py) |
| 336 | [短窗口自身的波动能解释第 335 节的差距吗](336_lc_emp_spread.md) | [程序](../scripts/lc_evidence/emp_spread.py) · [结果](validation/lc_evidence_emp_spread_20261225.json) · [测试](../tests/test_lc_emp_spread.py) |
| 337 | [报价之后才到达的信息能解释多少市场差距](337_lc_emp_visibility.md) | [程序](../scripts/lc_evidence/emp_covariance.py) · [结果](validation/lc_evidence_emp_visibility_20261225.json) · [测试](../tests/test_lc_emp_visibility.py) |
| 338 | [实际现货相对上月合约的偏差有多大](338_lc_emp_gap.md) | [程序](../scripts/lc_evidence/emp_gap_rule.py) · [结果](validation/lc_evidence_emp_gap_20261225.json) · [测试](../tests/test_lc_emp_gap.py) |

[返回分主题目录](#分主题目录)

<a name="section-339"></a>

### 339–347　216 价格增补、报价差异与共同冲击

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 339 | [把 216 价格库接到研究月历](339_lc_emp216.md) | [程序](../scripts/lc_evidence/emp216.py) · [结果](validation/lc_evidence_emp216_20261225.json) · [测试](../tests/test_lc_emp216_xml.py) |
| 340 | [216 能否把原报价日延长至 7 月](340_lc_emp216_clock.md) | [程序](../scripts/lc_evidence/emp216_clock.py) · [结果](validation/lc_evidence_emp216_20261225.json) · [测试](../tests/test_lc_emp216_clock.py) |
| 341 | [216 价格库对原有月表补了哪些日期](341_lc_emp216_monthly.md) | [程序](../scripts/lc_evidence/emp216_monthly.py) · [结果](validation/lc_evidence_emp216_monthly_20261225.json) · [测试](../tests/test_lc_emp216_monthly.py) |
| 342 | [换用 216 的 Wind 电池级报价，原来的偏差还在吗](342_lc_emp216_source.md) | [程序](../scripts/lc_evidence/emp216_source.py) · [结果](validation/lc_evidence_emp216_source_20261225.json) · [测试](../tests/test_lc_emp216_source.py) |
| 343 | [锂盐相对报价与次月生产结构](343_lc_emp216_grade.md) | [程序](../scripts/lc_evidence/emp216_grade.py) · [结果](validation/lc_evidence_emp216_grade_20261225.json) · [测试](../tests/test_lc_emp216_grade.py) |
| 344 | [用前期原料报价校准波动量级，期现差距还剩多少](344_lc_emp_costscale.md) | [程序](../scripts/lc_evidence/emp_costscale.py) · [结果](validation/lc_evidence_emp_costscale_20261225.json) · [测试](../tests/test_lc_emp_costscale.py) |
| 345 | [换用第二套现货报价后，哪些跨月差距仍然存在](345_lc_emp216_dynamic.md) | [程序](../scripts/lc_evidence/emp216_dynamic.py) · [结果](validation/lc_evidence_emp216_dynamic_20261225.json) · [测试](../tests/test_lc_emp216_dynamic.py) |
| 346 | [价格和实物量能否由同一段冲击历史解释](346_lc_emp_pathfit.md) | [程序](../scripts/lc_evidence/emp_pathfit.py) · [结果](validation/lc_evidence_emp_pathfit_20261225.json) · [测试](../tests/test_lc_emp_pathfit.py) |
| 347 | [按自然日折算产量，会消除跨月差距吗](347_lc_emp_daily.md) | [程序](../scripts/lc_evidence/emp_daily.py) · [结果](validation/lc_evidence_emp_daily_20261225.json) · [测试](../tests/test_lc_emp_daily.py) |

[返回分主题目录](#分主题目录)

<a name="section-348"></a>

### 348–351　钢联调查、成本口径与下游排产

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 348 | [钢联补充包与原研究库逐项对照](348_lc_emp_steel.md) | [程序](../scripts/lc_evidence/emp_steel.py) · [结果](validation/lc_evidence_emp_steel_20261225.json) · [测试](../tests/test_lc_emp_steel.py) |
| 349 | [锂矿发运、港存和贸易商可售库存能说明多少到厂情况](349_lc_emp_steel_feed.md) | [程序](../scripts/lc_evidence/emp_steel_feed.py) · [结果](validation/lc_evidence_emp_steel_feed_20261225.json) · [测试](../tests/test_lc_emp_steel_feed.py) |
| 350 | [两条矿石路线的即期成本和利润能否还原同一售价](350_lc_emp_steel_cost.md) | [程序](../scripts/lc_evidence/emp_steel_cost_source.py) · [结果](validation/lc_evidence_emp_steel_cost_20261225.json) · [测试](../tests/test_lc_emp_steel_cost.py) |
| 351 | [磷酸铁锂计划提前多久可见，碳酸锂耗用能核对到哪一步](351_lc_emp_steel_demand.md) | [程序](../scripts/lc_evidence/emp_steel_demand.py) · [结果](validation/lc_evidence_emp_steel_demand_20261225.json) · [测试](../tests/test_lc_emp_steel_demand.py) |

[返回分主题目录](#分主题目录)

<a name="section-352"></a>

### 352–357　长期路径复核、误差来源与数值精度

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 352 | [增加高次项后，债券 Euler 方程仍在少数月份超差](352_lc_emp_refine.md) | [程序](../scripts/lc_evidence/emp_refine.py) · [结果](validation/lc_evidence_emp_resolution_20261225.json) · [测试](../tests/test_lc_emp_resolution.py) |
| 353 | [为什么同一条路径在后段重复超差](353_lc_emp_wealth_check.md) | [程序](../scripts/lc_evidence/emp_refine.py) · [结果](validation/lc_evidence_emp_wealth_check_20261225.json) · [测试](../tests/test_lc_emp_wealth_check.py) |
| 354 | [用长路径选择训练点，原失败路径能恢复吗](354_lc_emp_proposals.md) | [程序](../scripts/lc_evidence/emp_proposals.py) · [结果](validation/lc_evidence_emp_resolution_20261225.json) · [测试](../tests/test_lc_emp_resolution.py) |
| 355 | [两类排产公告之间，实际留下多少个交易日](355_lc_emp_steel_timing.md) | [程序](../scripts/lc_evidence/emp_steel_timing_source.py) · [结果](validation/lc_evidence_emp_steel_timing_20261225.json) · [测试](../tests/test_lc_emp_steel_timing.py) |
| 356 | [成本归属与求解精度分别改变了什么](356_lc_emp_cross.md) | [程序](../scripts/lc_evidence/emp_cross.py) · [结果](validation/lc_evidence_emp_cross_20261225.json) · [测试](../tests/test_lc_emp_cross.py) |
| 357 | [更新数据后，哪些模型结论可以保留](357_lc_emp_decision.md) | — |

[返回分主题目录](#分主题目录)

<a name="section-358"></a>

### 358–368　库存货权、报价时点与实测波动

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 358 | [报价时能看到哪些库存，哪一环节的变化与升贴水有关](358_lc_live_stock.md) | [程序](../scripts/lc_evidence/live_stock.py) · [结果](validation/lc_evidence_live_stock_20261225.json) · [测试](../tests/test_lc_live_stock.py) |
| 359 | [钢联排产对随后调研产量有多少增量信息](359_lc_live_plan.md) | [程序](../scripts/lc_evidence/live_plan.py) · [结果](validation/lc_evidence_live_plan_20261225.json) · [测试](../tests/test_lc_live_plan.py) |
| 360 | [用同厂产量检验转产解释](360_lc_live_line.md) | [结果](validation/lc_evidence_live_line_20261225.json) |
| 361 | [厂库变化与期现升贴水反向，和两张期货的价差也反向吗](361_lc_live_curve.md) | [程序](../scripts/lc_evidence/live_curve_data.py) · [结果](validation/lc_evidence_live_curve_20261225.json) · [测试](../tests/test_lc_live_curve.py) |
| 362 | [冻结政策能产生多大的同合约重新定价](362_lc_live_bounds.md) | [程序](../scripts/lc_evidence/live_branches.py) · [结果](validation/lc_evidence_live_bounds_20261225.json) · [测试](../tests/test_lc_live_hull_check.py) |
| 363 | [冶炼端、下游库存与两段价差](363_lc_live_split.md) | [程序](../scripts/lc_evidence/live_split.py) · [结果](validation/lc_evidence_live_split_20261225.json) · [测试](../tests/test_lc_live_split.py) |
| 364 | [用主比较期之前的调查量确定下游初始库存的量级](364_lc_live_cover.md) | [程序](../scripts/lc_evidence/live_cover.py) · [结果](validation/lc_evidence_live_cover_20261225.json) · [测试](../tests/test_lc_live_cover.py) |
| 365 | [单独给下游留出备货决策，能解释库存与跨月价差吗](365_lc_live_buffer.md) | [程序](../scripts/lc_evidence/live_buffer.py) · [结果](validation/lc_evidence_live_buffer_20261225.json) · [测试](../tests/test_lc_live_buffer.py) |
| 366 | [下游库存与跨月价差的关系集中在哪些时段](366_lc_live_clock.md) | [程序](../scripts/lc_evidence/live_clock.py) · [结果](validation/lc_evidence_live_clock_20261225.json) · [测试](../tests/test_lc_live_clock.py) |
| 367 | [下游数据能给需求权重冲击多大的尺度](367_lc_live_demand.md) | [程序](../scripts/lc_evidence/live_demand.py) · [结果](validation/lc_evidence_live_demand_20261225.json) · [测试](../tests/test_lc_live_demand.py) |
| 368 | [同日期现报价对下游备货决策有哪些硬约束](368_lc_live_rent.md) | [程序](../scripts/lc_evidence/live_rent_data.py) · [结果](validation/lc_evidence_live_rent_20261225.json) · [测试](../tests/test_lc_live_rent.py) |

[返回分主题目录](#分主题目录)

<a name="section-369"></a>

### 369–379　实测冲击尺度、产能边界与库存选择

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 369 | [把冲击大小和相关性放开，能同时配平价格和实物量吗](369_lc_live_cone.md) | [程序](../scripts/lc_evidence/live_cone.py) · [结果](validation/lc_evidence_live_cone_20261225.json) · [测试](../tests/test_lc_live_cone.py) |
| 370 | [用前期需求和成本波动重解后，能同时解释价格、产量和两环节库存吗](370_lc_live_scale.md) | [程序](../scripts/lc_evidence/live_scale.py) · [结果](validation/lc_evidence_live_scale_20261225.json) · [测试](../tests/test_lc_live_scale.py) |
| 371 | [放入实际波动标尺后，有限期树在哪里失效](371_lc_live_tree.md) | [程序](../scripts/lc_evidence/live_tree.py) · [结果](validation/lc_evidence_live_tree_20261225.json) |
| 372 | [把三条路线的自营和委外上限写进生产决策](372_lc_live_cap.md) | [程序](../scripts/lc_evidence/live_cap.py) · [结果](validation/lc_evidence_live_conditional_372_20261225.json) |
| 373 | [沿需求和成本冲击幅度追踪四期均衡](373_lc_live_continuation.md) | [程序](../scripts/lc_evidence/live_continuation.py) · [结果](validation/lc_evidence_live_conditional_373_20261225.json) |
| 374 | [长假前后，库存变化在哪次调查中出现](374_lc_live_week.md) | [结果](validation/lc_evidence_live_week_20261225.json) |
| 375 | [让零库存由持有决策产生](375_lc_live_floor.md) | [程序](../scripts/lc_evidence/live_floor.py) · [结果](validation/lc_evidence_live_conditional_375_20261225.json) |
| 376 | [特殊间隔能解释六项市场统计的联合偏差吗](376_lc_live_mask.md) | [程序](../scripts/lc_evidence/live_mask.py) · [结果](validation/lc_evidence_live_mask_20261225.json) |
| 377 | [当前模型需要的期货头寸与市场持仓有多大差距](377_lc_live_interest.md) | [程序](../scripts/lc_evidence/live_interest_run.py) · [结果](validation/lc_evidence_live_interest_20261225.json) · [测试](../tests/test_lc_live_interest.py) |
| 378 | [冲击幅度增加到一半附近，数值解向哪边延伸](378_lc_live_arc.md) | [程序](../scripts/lc_evidence/live_arc.py) · [结果](validation/lc_evidence_live_conditional_378_20261225.json) |
| 379 | [把持仓量限制在历史市场可容纳的范围，价量联动会变吗](379_lc_live_limits.md) | [程序](../scripts/lc_evidence/live_limits.py) · [结果](validation/lc_evidence_live_limits_20261225.json) |

[返回分主题目录](#分主题目录)

<a name="section-380"></a>

### 380–389　持仓上限、订单兑现与同合约定价

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 380 | [合约数量受限时，企业怎样调整机动库存](380_lc_live_quota.md) | [程序](../scripts/lc_evidence/live_quota.py) · [结果](validation/lc_evidence_live_conditional_380_20261225.json) |
| 381 | [给定同一冲击幅度，折返前后是否指向不同的四期解](381_lc_live_branches.md) | [程序](../scripts/lc_evidence/live_branches_equal.py) · [结果](validation/lc_evidence_live_branches_equal_20261225.json) · [测试](../tests/test_lc_live_branches_equal.py) |
| 382 | [前期数据能否区分需求新闻的兑现节奏](382_lc_live_news.md) | [程序](../scripts/lc_evidence/live_news.py) · [结果](validation/lc_evidence_live_news_20261225.json) · [测试](../tests/test_lc_live_news.py) |
| 383 | [为什么有货在库，企业仍选择不留机动库存](383_lc_live_zero.md) | [程序](../scripts/lc_evidence/live_zero.py) · [结果](validation/lc_evidence_live_zero_20261225.json) · [测试](../tests/test_lc_live_zero.py) |
| 384 | [调整需求兑现时间，能同时解释下月的现货和同约期货吗](384_lc_live_timing.md) | [程序](../scripts/lc_evidence/live_timing.py) · [结果](validation/lc_evidence_live_timing_20261225.json) · [测试](../tests/test_lc_live_timing.py) |
| 385 | [需求消息一次进入还是分两次进入，库存反应有什么不同](385_lc_live_timedtree.md) | [程序](../scripts/lc_evidence/live_timedtree.py) · [结果](validation/lc_evidence_live_timedtree_20261225.json) |
| 386 | [哪些观测有助区分需求、运营成本和建设投入价格](386_lc_live_angles.md) | [程序](../scripts/lc_evidence/live_timing.py) · [结果](validation/lc_evidence_live_angles_20261225.json) · [测试](../tests/test_lc_live_angles.py) |
| 387 | [期限延长一个月后，触零历史和加工费是否仍可行](387_lc_live_deep.md) | [程序](../scripts/lc_evidence/live_deep.py) · [结果](validation/lc_evidence_live_deep_20261225.json) · [测试](../tests/test_lc_live_deep_report.py) |
| 388 | [调查现货与交割结算的口径差异，能解释两项价格偏差吗](388_lc_live_delivery.md) | [程序](../scripts/lc_evidence/live_delivery.py) · [结果](validation/lc_evidence_live_delivery_20261225.json) · [测试](../tests/test_lc_live_delivery.py) |
| 389 | [只看三张同到期合约，曲线形状与模型相符吗](389_lc_live_striptest.md) | [程序](../scripts/lc_evidence/live_striptest.py) · [结果](validation/lc_evidence_live_striptest_20261225.json) · [测试](../tests/test_lc_live_striptest.py) |

[返回分主题目录](#分主题目录)

<a name="section-390"></a>

### 390–396a　月度市场重放、生产计划与联合误差

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 390 | [把前期固定的需求和成本代理对齐到 17 个月的真实市场](390_lc_live_replay_data.md) | [程序](../scripts/lc_evidence/live_replay_data.py) · [结果](validation/lc_evidence_live_replay_data_20261225.json) · [测试](../tests/test_lc_live_replay_data.py) |
| 391 | [让真实需求和成本决定各条历史的权重，价量能否同时改善](391_lc_live_replay.md) | [程序](../scripts/lc_evidence/live_replay.py) · [结果](validation/lc_evidence_live_replay_20261225.json) · [测试](../tests/test_lc_live_replay.py) |
| 392 | [收盘与结算差异能否解释期限价差的偏差](392_lc_live_intraday.md) | [程序](../scripts/lc_evidence/live_intraday.py) · [结果](validation/lc_evidence_live_intraday_20261225.json) · [测试](../tests/test_lc_live_intraday.py) |
| 393 | [产量和库存偏差能否由自然日、工艺构成和调查分母解释](393_lc_live_activity.md) | [程序](../scripts/lc_evidence/live_activity.py) · [结果](validation/lc_evidence_live_activity_20261225.json) |
| 394 | [调整需求和成本进入的月份，能否同时解释价格、产量与库存](394_lc_live_offset.md) | [程序](../scripts/lc_evidence/live_replay.py) · [结果](validation/lc_evidence_live_offset_20261225.json) · [测试](../tests/test_lc_live_offset.py) |
| 395 | [货权不同能解释冶炼端库存偏差吗](395_lc_live_ownership.md) | [程序](../scripts/lc_evidence/live_ownership.py) · [结果](validation/lc_evidence_live_ownership_20261225.json) · [测试](../tests/test_lc_live_ownership.py) |
| 396 | [排产公告对产量以外的市场变化有多少帮助](396_lc_live_announced.md) | [程序](../scripts/lc_evidence/live_announced.py) · [结果](validation/lc_evidence_live_announced_20261225.json) · [测试](../tests/test_lc_live_announced.py) |
| 396a | [按真实市场检验后，保留哪些机制](396a_lc_live_decision.md) | [结果](validation/lc_evidence_live_replay_20261225.json) |

[返回分主题目录](#分主题目录)

<a name="section-397"></a>

### 397–405　调查库存、生产约束与价量覆盖

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 397 | [提高期初冶炼库存后，哪些条件树能通过核验](397_lc_live_opening.md) | [程序](../scripts/lc_evidence/live_opening.py) · [结果](validation/lc_evidence_live_opening_20261225.json) |
| 398 | [期初库存接近调查值后，市场变化能否同时解释](398_lc_live_opening_replay.md) | [程序](../scripts/lc_evidence/live_opening_replay.py) · [结果](validation/lc_evidence_live_opening_replay_20261225.json) · [测试](../tests/test_lc_live_opening_replay.py) |
| 399 | [相同期初实物库存下的三期均衡复核](399_lc_live_opening_fold.md) | [程序](../scripts/lc_evidence/live_opening_fold.py) · [结果](validation/lc_evidence_live_opening_fold_20261225.json) · [测试](../tests/test_lc_live_opening_fold.py) |
| 400 | [生产线遇到限制时，末期产量还能沿用原来的线性目标吗](400_lc_live_endogenous_leaf.md) | [程序](../scripts/lc_evidence/live_endogenous_leaf.py) · [结果](validation/lc_evidence_live_endogenous_leaf_20261225.json) |
| 401 | [允许每月重排全部路径权重，哪些市场组合仍达不到](401_lc_live_envelope.md) | [程序](../scripts/lc_evidence/live_envelope.py) · [结果](validation/lc_evidence_live_envelope_20261225.json) · [测试](../tests/test_lc_live_envelope.py) |
| 402 | [给定现货价格涨跌幅，产量至少还差多少](402_lc_live_supply_gap.md) | [程序](../scripts/lc_evidence/live_supply_gap.py) · [结果](validation/lc_evidence_live_supply_gap_20261225.json) · [测试](../tests/test_lc_live_supply_gap.py) |
| 403 | [冶炼端持续去库时，实物出库与生产相差多少](403_lc_live_offtake.md) | [程序](../scripts/lc_evidence/live_offtake.py) · [结果](validation/lc_evidence_live_offtake_20261225.json) · [测试](../tests/test_lc_live_offtake.py) |
| 404 | [期初有较多库存时，模型为什么急于出库](404_lc_live_release.md) | [程序](../scripts/lc_evidence/live_release.py) · [结果](validation/lc_evidence_live_release_20261225.json) · [测试](../tests/test_lc_live_release.py) |
| 405 | [四月高库存的下降，有多少取决于期末库存规则](405_lc_live_flat_end.md) | [程序](../scripts/lc_evidence/live_flat_end.py) · [结果](validation/lc_evidence_live_flat_end_20261225.json) · [测试](../tests/test_lc_live_flat_end.py) |

[返回分主题目录](#分主题目录)

<a name="section-406"></a>

### 406–410　排产、工艺成本与期现价差

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 406 | [把排产计划直接带入生产决策，能解释价量同升吗](406_lc_live_schedule_state.md) | [程序](../scripts/lc_evidence/live_schedule_state.py) · [结果](validation/lc_evidence_live_schedule_state_20261225.json) · [测试](../tests/test_lc_live_schedule_report.py) |
| 407 | [逐月继承调查库存后，库存变化和升贴水能否一起改善](407_lc_live_dated_opening.md) | [程序](../scripts/lc_evidence/live_dated_opening.py) · [结果](validation/lc_evidence_live_dated_opening_20261225.json) · [测试](../tests/test_lc_live_dated_report.py) |
| 408 | [辉石相对云母的矿价，能提前解释工艺间的错位吗](408_lc_live_relative_ore.md) | [程序](../scripts/lc_evidence/live_relative_ore.py) · [结果](validation/lc_evidence_live_relative_ore_20261225.json) · [测试](../tests/test_lc_live_relative_ore.py) |
| 409 | [分别计入锂辉石和锂云母成本，产量偏差能缩小多少](409_lc_live_ore_event.md) | [程序](../scripts/lc_evidence/live_ore_event.py) · [结果](validation/lc_evidence_live_ore_event_20261225.json) · [测试](../tests/test_lc_live_ore_report.py) |
| 410 | [双矿成本变化后，升贴水与模型风险溢价如何区分](410_lc_live_ore_pricing.md) | [程序](../scripts/lc_evidence/live_ore_pricing.py) · [结果](validation/lc_evidence_live_ore_pricing_20261225.json) · [测试](../tests/test_lc_live_ore_pricing.py) |

[返回分主题目录](#分主题目录)

<a name="section-411"></a>

### 411–418　逐月延续、借款限制与跨期一致性

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 411 | [逐月继承决策后，模型能连续走完样本吗](411_lc_live_roll.md) | [程序](../scripts/lc_evidence/live_roll.py) · [结果](validation/lc_evidence_live_roll_20261225.json) · [测试](../tests/test_lc_live_roll_report.py) |
| 412 | [逐月重算时，谁的预算先触及下限](412_lc_live_roll_failure.md) | [程序](../scripts/lc_evidence/live_roll_failure.py) · [结果](validation/lc_evidence_live_roll_failure_20261225.json) · [测试](../tests/test_lc_live_roll_failure.py) |
| 413 | [让下游在借款上限处做决策，逐月重算能多走几步](413_lc_live_credit.md) | [程序](../scripts/lc_evidence/live_credit.py) · [结果](validation/lc_evidence_live_credit_20261225.json) · [测试](../tests/test_lc_live_credit_verify.py) |
| 414 | [逐月延续后，哪些当期条件不再成立](414_lc_live_roll_gap.md) | [程序](../scripts/lc_evidence/live_roll_gap.py) · [结果](validation/lc_evidence_live_roll_gap_20261225.json) · [测试](../tests/test_lc_live_roll_gap.py) |
| 415 | [同时处理下游借款约束和末期产量，逐月重解能延续多久](415_lc_live_combined.md) | [程序](../scripts/lc_evidence/live_combined.py) · [结果](validation/lc_evidence_live_combined_20261225.json) · [测试](../tests/test_lc_live_combined_verify.py) |
| 416 | [同一组继承状态下，需求和成本信息能改善下个月的价量对照吗](416_lc_live_carry_signal.md) | [程序](../scripts/lc_evidence/live_carry_signal.py) · [结果](validation/lc_evidence_live_carry_signal_20261225.json) · [测试](../tests/test_lc_live_carry_signal.py) |
| 417 | [同时执行借款下限与末期产量条件，六期树能否通过](417_lc_live_deep_credit.md) | [程序](../scripts/lc_evidence/live_deep_credit.py) · [结果](validation/lc_evidence_live_deep_credit_20261225.json) · [测试](../tests/test_lc_live_deep_credit.py) |
| 418 | [让四部门共同调整末端消费，能否消除逐月重规划的偏差？](418_lc_live_sharing.md) | [程序](../scripts/lc_evidence/live_sharing.py) · [结果](validation/lc_evidence_live_sharing_20261225.json) · [测试](../tests/test_lc_live_sharing.py) |

[返回分主题目录](#分主题目录)

<a name="section-419"></a>

### 419–423a　信息时点、抽样与实际排产

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 419 | [只看到以前月份的需求和成本，能判断本月的价量变化吗](419_lc_live_filter.md) | [程序](../scripts/lc_evidence/live_filter.py) · [结果](validation/lc_evidence_live_filter_20261225.json) · [测试](../tests/test_lc_live_filter.py) |
| 420 | [从提前两期改为提前一期，判断为什么变了](420_lc_live_revision.md) | [程序](../scripts/lc_evidence/live_revision.py) · [结果](validation/lc_evidence_live_revision_20261225.json) · [测试](../tests/test_lc_live_revision.py) |
| 421 | [保留上月的库存和头寸，实际排产还能改善产量判断吗](421_lc_live_inherited_plan.md) | [程序](../scripts/lc_evidence/live_inherited_plan.py) · [结果](validation/lc_evidence_live_inherited_plan_20261225.json) · [测试](../tests/test_lc_live_inherited_plan.py) |
| 422 | [末期劳动者无法继续借款时，滚动判断能接上几组](422_lc_live_worker.md) | [程序](../scripts/lc_evidence/live_worker.py) · [结果](validation/lc_evidence_live_worker_20261225.json) · [测试](../tests/test_lc_live_worker.py) |
| 423 | [逐月抽样时，最新的冲击为什么容易集中在少数几种组合](423_lc_live_signal_sampling.md) | [程序](../scripts/lc_evidence/live_signal_sampling.py) · [结果](validation/lc_evidence_live_signal_sampling_20261225.json) · [测试](../tests/test_lc_live_signal_sampling.py) |
| 423a | [真实价量、库存和升贴水对模型提出了哪些限制](423a_lc_live_decision.md) | [程序](../scripts/lc_evidence/live_market_public.py) |

[返回分主题目录](#分主题目录)

<a name="section-424"></a>

### 424–429　真实供给与开工决策

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 424 | [换一种抽样方法，滚动判断会不会改善](424_lc_live_strata.md) | [程序](../scripts/lc_evidence/live_strata.py) · [结果](validation/lc_evidence_live_strata_20261225.json) · [测试](../tests/test_lc_live_strata.py) |
| 425 | [剔除自然日和扩张趋势后，排产能否同时解释产量和价格](425_lc_live_plant_scale.md) | [程序](../scripts/lc_evidence/live_plant_scale.py) · [结果](validation/lc_evidence_live_plant_scale_20261225.json) · [测试](../tests/test_lc_live_plant_scale.py) |
| 426 | [前期估出的产线扩张速度能延续多久](426_lc_live_scale_path.md) | [程序](../scripts/lc_evidence/live_scale_path.py) · [结果](validation/lc_evidence_live_scale_path_20261225.json) · [测试](../tests/test_lc_live_scale_path.py) |
| 427 | [扣除模型已有的扩产后，排产对价量的解释有多大变化](427_lc_live_expansion_net.md) | [程序](../scripts/lc_evidence/live_expansion_net.py) · [结果](validation/lc_evidence_live_expansion_net_20261225.json) · [测试](../tests/test_lc_live_expansion_net.py) |
| 428 | [换入排产后，升贴水误差主要来自现货还是期货](428_lc_live_contract_effect.md) | [程序](../scripts/lc_evidence/live_contract_effect.py) · [结果](validation/lc_evidence_live_contract_effect_20261225.json) · [测试](../tests/test_lc_live_contract_effect.py) |
| 429 | [行业扩张能直接转为当月产量吗](429_lc_live_scale_decision.md) | [程序](../scripts/lc_evidence/live_scale_decision.py) · [结果](validation/lc_evidence_live_scale_decision_20261225.json) · [测试](../tests/test_lc_live_scale_decision.py) |

[返回分主题目录](#分主题目录)

<a name="section-430"></a>

### 430–435　供需消息、库存与价格时点

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 430 | [同一份排产计划下，需求消息能解释价格和产量同时上升吗](430_lc_live_joint_news.md) | [程序](../scripts/lc_evidence/live_joint_news.py) · [结果](validation/lc_evidence_live_joint_news_20261225.json) · [测试](../tests/test_lc_live_joint_news.py) |
| 430a | [能否在月初前看见磷酸铁锂排产的增长方向](430a_lc_live_predemand.md) | [程序](../scripts/lc_evidence/live_predemand.py) · [结果](validation/lc_evidence_live_predemand_20261225.json) · [测试](../tests/test_lc_live_predemand.py) |
| 431 | [排产、执行偏差和统计范围如何影响价量同向变化](431_lc_live_comovement.md) | [程序](../scripts/lc_evidence/live_comovement.py) · [结果](validation/lc_evidence_live_comovement_20261225.json) · [测试](../tests/test_lc_live_comovement.py) |
| 432 | [需求走强时价量同升，为何合在一起却呈负相关](432_lc_live_factor_mix.md) | [程序](../scripts/lc_evidence/live_factor_mix.py) · [结果](validation/lc_evidence_live_factor_mix_20261225.json) · [测试](../tests/test_lc_live_factor_mix.py) |
| 433 | [排产公告前后，同一份碳酸锂期货合约如何变化](433_lc_live_plan_clock.md) | [程序](../scripts/lc_evidence/live_plan_clock.py) · [结果](validation/lc_evidence_live_plan_clock_20261225.json) · [测试](../tests/test_lc_live_plan_clock.py) |
| 434 | [实际公告能否满足企业上期的计划条件](434_lc_live_notice_foc.md) | [程序](../scripts/lc_evidence/live_notice_foc.py) · [结果](validation/lc_evidence_live_notice_foc_20261225.json) · [测试](../tests/test_lc_live_notice_foc.py) |
| 435 | [上期已启用的产线能解释本月供给吗](435_lc_live_running_lines.md) | [程序](../scripts/lc_evidence/live_running_lines.py) · [结果](validation/lc_evidence_live_running_lines_20261225.json) · [测试](../tests/test_lc_live_running_lines.py) |

[返回分主题目录](#分主题目录)

<a name="section-436"></a>

### 436–440a　内生计划与联合市场检验

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 436 | [从企业决策中同时读出计划、预期产量和期货信息](436_lc_live_internal_plan.md) | [程序](../scripts/lc_evidence/live_internal_plan.py) · [结果](validation/lc_evidence_live_internal_plan_20261225.json) · [测试](../tests/test_lc_live_internal_plan.py) |
| 437 | [如何同时使用已公布的排产和上月升贴水](437_lc_live_dated_signals.md) | [程序](../scripts/lc_evidence/live_dated_signals.py) · [结果](validation/lc_evidence_live_dated_signals_20261225.json) · [测试](../tests/test_lc_live_dated_signals.py) |
| 438 | [期价以外的价格变化与排产执行偏差能否同时解释](438_lc_live_innovation_pair.md) | [程序](../scripts/lc_evidence/live_innovation_pair.py) · [结果](validation/lc_evidence_live_innovation_pair_20261225.json) · [测试](../tests/test_lc_live_innovation_pair.py) |
| 439 | [公告排产和上月升贴水能否同时对应到模型中的状态](439_lc_live_parent_support.md) | [程序](../scripts/lc_evidence/live_parent_support.py) · [结果](validation/lc_evidence_live_parent_support_20261225.json) · [测试](../tests/test_lc_live_parent_support.py) |
| 440 | [已有排产和上月升贴水后，模型还能改善多少](440_lc_live_anchor_compare.md) | [程序](../scripts/lc_evidence/live_anchor_compare.py) · [结果](validation/lc_evidence_live_anchor_compare_20261225.json) · [测试](../tests/test_lc_live_anchor_compare.py) |
| 440a | [从真实公告和期货报价判断哪些机制值得保留](440a_lc_live_decision.md) | — |

[返回分主题目录](#分主题目录)

<a name="section-441"></a>

### 441–447a　需求兑现、库存货权与观测范围

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 441 | [把需求提前到当月或前两月，六期均衡能否接续](441_lc_live_arrival.md) | [程序](../scripts/lc_evidence/live_arrival.py) · [结果](validation/lc_evidence_live_arrival_20261225.json) · [测试](../tests/test_lc_live_arrival.py) |
| 442 | [需求何时兑现会改变库存方向，能否改善市场对照](442_lc_live_arrival_market.md) | [程序](../scripts/lc_evidence/live_arrival_market.py) · [结果](validation/lc_evidence_live_arrival_market_20261225.json) · [测试](../tests/test_lc_live_arrival_market.py) |
| 443 | [同一组历史能否同时解释排产、价量、厂库与期现升贴水](443_lc_live_joint_clock.md) | [程序](../scripts/lc_evidence/live_joint_clock.py) · [结果](validation/lc_evidence_live_joint_clock_20261225.json) · [测试](../tests/test_lc_live_joint_clock.py) |
| 444 | [下游预告排产时，锂盐厂库已经在变化吗](444_lc_live_lfp_stock.md) | [程序](../scripts/lc_evidence/live_lfp_stock.py) · [结果](validation/lc_evidence_live_lfp_stock_20261225.json) · [测试](../tests/test_lc_live_lfp_stock.py) |
| 445 | [为什么产量和厂库有时高度同步，有时几乎无关](445_lc_live_stock_channels.md) | [程序](../scripts/lc_evidence/live_stock_channels.py) · [结果](validation/lc_evidence_live_stock_channels_20261225.json) · [测试](../tests/test_lc_live_stock_channels.py) |
| 446 | [增产当月，冶炼厂库存和可供流出的数量怎样变化](446_lc_live_survey_balance.md) | [程序](../scripts/lc_evidence/live_survey_balance.py) · [结果](validation/lc_evidence_live_survey_balance_20261225.json) · [测试](../tests/test_lc_live_survey_balance.py) |
| 447 | [报价、产量和货权口径放宽后，还有几个月无法同时解释](447_lc_live_observed_sets.md) | [程序](../scripts/lc_evidence/live_observed_sets.py) · [结果](validation/lc_evidence_live_observed_sets_20261225.json) · [测试](../tests/test_lc_live_observed_sets.py) |
| 447a | [需求兑现、厂库货权和真实市场联合约束](447a_lc_live_decision.md) | [程序](../scripts/lc_evidence/live_paired_public.py) · [结果](validation/lc_evidence_live_paired_public_20261225.json) |

[返回分主题目录](#分主题目录)

<a name="section-448"></a>

### 448–451　公告前报价与产量兑现

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 448 | [换一份厂库调查，增产与入库的关系为何反向](448_lc_live_inventory_clock.md) | [程序](../scripts/lc_evidence/live_inventory_clock.py) · [结果](validation/lc_evidence_live_inventory_clock_20261225.json) · [测试](../tests/test_lc_live_inventory_clock.py) |
| 449 | [排产公告发出前，期货价格已经更新了多少](449_lc_live_prequote.md) | [程序](../scripts/lc_evidence/live_prequote.py) · [结果](validation/lc_evidence_live_prequote_20261225.json) · [测试](../tests/test_lc_live_prequote.py) |
| 450 | [给定同一笔公告前报价，模型能多解释多少产量、库存与升贴水](450_lc_live_pricing_bridge.md) | [程序](../scripts/lc_evidence/live_pricing_bridge.py) · [结果](validation/lc_evidence_live_pricing_bridge_20261225.json) · [测试](../tests/test_lc_live_pricing_bridge.py) |
| 451 | [价格偏离上月期价时，实产会偏离排产多少](451_lc_live_execution_slope.md) | [程序](../scripts/lc_evidence/live_execution_slope.py) · [结果](validation/lc_evidence_live_execution_slope_20261225.json) · [测试](../tests/test_lc_live_execution_slope.py) |

[返回分主题目录](#分主题目录)

<a name="section-452"></a>

### 452–457　同约消息、厂库与期货升贴水

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 452 | [把公告前的价格消息放回均衡分支，产量与升贴水的结果不同](452_lc_live_dated_children.md) | [程序](../scripts/lc_evidence/live_dated_children.py) · [结果](validation/lc_evidence_live_dated_children_20261225.json) · [测试](../tests/test_lc_live_dated_children.py) |
| 453 | [公告前的期货价格能稳定改善产量判断吗](453_lc_live_output_increment.md) | [程序](../scripts/lc_evidence/live_output_increment.py) · [结果](validation/lc_evidence_live_output_increment_20261225.json) · [测试](../tests/test_lc_live_output_increment.py) |
| 454 | [公告前两张期货的价差能否判断本月升贴水](454_lc_live_curve_bridge.md) | [程序](../scripts/lc_evidence/live_curve_bridge.py) · [结果](validation/lc_evidence_live_curve_bridge_20261225.json) · [测试](../tests/test_lc_live_curve_bridge.py) |
| 455 | [换一份厂库调查，模型的库存判断还成立吗](455_lc_live_stock_target.md) | [程序](../scripts/lc_evidence/live_stock_target.py) · [结果](validation/lc_evidence_live_stock_target_20261225.json) · [测试](../tests/test_lc_live_stock_target.py) |
| 456 | [升贴水偏差来自原定价，还是来自公告前的消息](456_lc_live_basis_increment.md) | [程序](../scripts/lc_evidence/live_basis_increment.py) · [结果](validation/lc_evidence_live_basis_increment_20261225.json) · [测试](../tests/test_lc_live_basis_increment.py) |
| 457 | [升贴水随消息调整时，预期现货与风险补偿各起了什么作用](457_lc_live_basis_expectations.md) | [程序](../scripts/lc_evidence/live_basis_expectations.py) · [结果](validation/lc_evidence_live_basis_expectations_20261225.json) · [测试](../tests/test_lc_live_basis_expectations.py) |

[返回分主题目录](#分主题目录)

<a name="section-458"></a>

### 458–462　两份库存调查的共同约束

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 458 | [同一组模型权重能否兼顾两份厂库调查和期货定价](458_lc_live_survey_mixture.md) | [程序](../scripts/lc_evidence/live_survey_mixture.py) · [结果](validation/lc_evidence_live_survey_mixture_20261225.json) · [测试](../tests/test_lc_live_survey_mixture.py) |
| 459 | [允许厂库在两次周记录之间变动，库存和升贴水能否同时改善](459_lc_live_month_bound.md) | [程序](../scripts/lc_evidence/live_month_bound.py) · [结果](validation/lc_evidence_live_month_bound_20261225.json) · [测试](../tests/test_lc_live_month_bound.py) |
| 460 | [两项指标就能定位库存与升贴水之间的冲突](460_lc_live_survey_bounds.md) | [程序](../scripts/lc_evidence/live_survey_bounds.py) · [结果](validation/lc_evidence_live_survey_bounds_20261225.json) · [测试](../tests/test_lc_live_survey_bounds.py) |
| 461 | [同一笔价格变化为何引出不同的库存和升贴水判断](461_lc_live_news_channels.md) | [程序](../scripts/lc_evidence/live_news_channels.py) · [结果](validation/lc_evidence_live_news_channels_20261225.json) · [测试](../tests/test_lc_live_news_channels.py) |
| 462 | [排产公告前的期货涨跌与随后市场变化](462_lc_live_market_follow.md) | [程序](../scripts/lc_evidence/live_market_follow.py) · [结果](validation/lc_evidence_live_market_follow_20261225.json) · [测试](../tests/test_lc_live_market_follow.py) |

[返回分主题目录](#分主题目录)

<a name="section-463"></a>

### 463–469　客户货权、双合约报价与库存覆盖

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 463 | [把客户库存计入比例从零连续放宽至全部](463_lc_live_custody_range.md) | [程序](../scripts/lc_evidence/live_custody_range.py) · [结果](validation/lc_evidence_live_custody_range_20261225.json) · [测试](../tests/test_lc_live_custody_range.py) |
| 464 | [排产公布时，同时读取两张合约能改善定价吗](464_lc_live_joint_quotes.md) | [程序](../scripts/lc_evidence/live_joint_quotes.py) · [结果](validation/lc_evidence_live_joint_quotes_20261225.json) · [测试](../tests/test_lc_live_joint_quotes.py) |
| 465 | [多看一张期货合约，能否同时改善厂库和升贴水](465_lc_live_joint_inventory.md) | [程序](../scripts/lc_evidence/live_joint_inventory.py) · [结果](validation/lc_evidence_live_joint_inventory_20261225.json) · [测试](../tests/test_lc_live_joint_inventory.py) |
| 466 | [直接检查五个客户库存计入比例](466_lc_live_custody_checks.md) | [程序](../scripts/lc_evidence/live_custody_checks.py) · [结果](validation/lc_evidence_live_custody_checks_20261225.json) · [测试](../tests/test_lc_live_custody_checks.py) |
| 467 | [只改变客户货的计入比例，能解释厂库覆盖月数吗](467_lc_live_coverage_level.md) | [程序](../scripts/lc_evidence/live_coverage_level.py) · [结果](validation/lc_evidence_live_coverage_level_20261225.json) · [测试](../tests/test_lc_live_coverage_level.py) |
| 468 | [库存和升贴水能否同时向正确方向调整](468_lc_live_custody_cone.md) | [程序](../scripts/lc_evidence/live_custody_cone.py) · [结果](validation/lc_evidence_live_custody_cone_20261225.json) · [测试](../tests/test_lc_live_custody_cone.py) |
| 469 | [加入另一交割期报价后，货权与月末差异还能解释多少](469_lc_live_dual_custody.md) | [程序](../scripts/lc_evidence/live_dual_custody.py) · [结果](validation/lc_evidence_live_dual_custody_20261225.json) · [测试](../tests/test_lc_live_dual_custody.py) |

[返回分主题目录](#分主题目录)

<a name="section-470"></a>

### 470–476b　库存周转、生产工艺与可行边界

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 470 | [模型之外补一笔固定库存能否解释水平差距](470_lc_live_inventory_offset.md) | [程序](../scripts/lc_evidence/live_inventory_offset.py) · [结果](validation/lc_evidence_live_inventory_offset_20261225.json) · [测试](../tests/test_lc_live_inventory_offset.py) |
| 471 | [各工艺的固定周转时间能否解释库存差距](471_lc_live_route_turnover.md) | [程序](../scripts/lc_evidence/live_route_turnover.py) · [结果](validation/lc_evidence_live_route_turnover_20261225.json) · [测试](../tests/test_lc_live_route_turnover.py) |
| 472 | [允许客户货低比例计入时，七项误差能否一起下降](472_lc_live_coverage_direction.md) | [程序](../scripts/lc_evidence/live_coverage_direction.py) · [结果](validation/lc_evidence_live_coverage_direction_20261225.json) · [测试](../tests/test_lc_live_coverage_direction.py) |
| 472a | [从真实市场对照回到库存周转和跨期定价](472a_lc_live_decision.md) | — |
| 473 | [期初旧货和月度生产批次能解释多少库存](473_lc_live_cohort_turnover.md) | [程序](../scripts/lc_evidence/live_cohort_turnover.py) · [结果](validation/lc_evidence_live_cohort_turnover_20261225.json) · [测试](../tests/test_lc_live_cohort_turnover.py) |
| 474 | [用前 19 个月的实际产量追溯期初余额](474_lc_live_prior_production.md) | [程序](../scripts/lc_evidence/live_prior_production.py) · [结果](validation/lc_evidence_live_prior_production_20261225.json) · [测试](../tests/test_lc_live_prior_production.py) |
| 475 | [将钢联实产与厂库放在同一笔账上](475_lc_live_survey_turnover.md) | [程序](../scripts/lc_evidence/live_survey_turnover.py) · [结果](validation/lc_evidence_live_survey_turnover_20261225.json) · [测试](../tests/test_lc_live_survey_turnover.py) |
| 475b | [统一生产历史起点后，换用钢联产量能否解释厂库](475b_lc_live_survey_comparator.md) | [程序](../scripts/lc_evidence/live_survey_comparator.py) · [结果](validation/lc_evidence_live_survey_comparator_20261225.json) · [测试](../tests/test_lc_live_survey_comparator.py) |
| 476 | [按生产月区分新旧批次，能否同时解释前后两段库存](476_lc_live_vintage_split.md) | [程序](../scripts/lc_evidence/live_vintage_split.py) · [结果](validation/lc_evidence_live_vintage_split_20261225.json) · [测试](../tests/test_lc_live_vintage_split.py) |
| 476b | [留存率只在一种工艺上变化，哪种方向能与厂库相容](476b_lc_live_route_split.md) | [程序](../scripts/lc_evidence/live_route_split.py) · [结果](validation/lc_evidence_live_route_split_20261225.json) · [测试](../tests/test_lc_live_route_split.py) |

[返回分主题目录](#分主题目录)

<a name="section-477"></a>

### 477–485c　企业交付、库存调查与生产批次

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 477 | [厂库中由模型解释的部分，每月至少要变动多少](477_lc_delivery_balance.md) | [程序](../scripts/lc_evidence/delivery_balance.py) · [结果](validation/lc_evidence_delivery_balance_20261226.json) · [测试](../tests/test_lc_delivery_balance.py) |
| 478 | [更换生产批次的分界月，厂库结论是否改变](478_lc_delivery_calendar.md) | [程序](../scripts/lc_evidence/delivery_calendar.py) · [结果](validation/lc_evidence_delivery_calendar_20261226.json) · [测试](../tests/test_lc_delivery_calendar.py) |
| 479 | [同属盐湖工艺，增产后留在厂内的数量怎样核实](479_lc_delivery_firms.md) | [程序](../scripts/lc_evidence/delivery_firms.py) · [结果](validation/lc_evidence_delivery_firms_20261226.json) · [测试](../tests/test_lc_delivery_firms.py) |
| 481 | [两个月的批次规则能否延续至 2026 年 11 月](481_lc_delivery_extension.md) | [程序](../scripts/lc_evidence/delivery_extension.py) · [结果](validation/lc_evidence_delivery_extension_20261226.json) · [测试](../tests/test_lc_delivery_extension.py) |
| 482 | [周度库存能区分厂库、代持与交货吗](482_lc_delivery_weekly.md) | [程序](../scripts/lc_evidence/delivery_weekly.py) · [结果](validation/lc_evidence_delivery_weekly_20261226.json) · [测试](../tests/test_lc_delivery_weekly.py) |
| 485 | [延续厂库解释，需要多大的工艺份额变化](485_lc_delivery_movement.md) | [程序](../scripts/lc_evidence/delivery_movement.py) · [结果](validation/lc_evidence_delivery_movement_20261226.json) · [测试](../tests/test_lc_delivery_movement.py) |
| 485b | [限制工艺构成，还是限制调整速度](485b_lc_delivery_refinement.md) | [程序](../scripts/lc_evidence/delivery_refinement.py) · [结果](validation/lc_evidence_delivery_refinement_20261226.json) · [测试](../tests/test_lc_delivery_refinement.py) |
| 485c | [钢联补核后，库存解释多了哪些约束](485c_lc_delivery_screen.md) | [程序](../scripts/lc_evidence/delivery_survey_release.py) |

[返回分主题目录](#分主题目录)

<a name="section-489"></a>

### 489　首期创新与上期决策

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 489 | [从已披露的库存出发，企业上月的计划是否成立](489_lc_delivery_arrival.md) | [程序](../scripts/lc_evidence/delivery_arrival_verify.py) · [结果](validation/lc_evidence_delivery_arrival_20261226.json) · [测试](../tests/test_lc_delivery_parent_optimum.py) |

[返回分主题目录](#分主题目录)

<a name="section-498"></a>

### 498–508　耗用、工艺成本与贸易核对

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 498 | [厂库净退出和报告耗用之间还差多少净流](498_lc_delivery_use.md) | [程序](../scripts/lc_evidence/delivery_use.py) · [结果](validation/lc_evidence_delivery_use_20261226.json) · [测试](../tests/test_lc_delivery_use.py) |
| 499 | [月前工艺成本与次月实际产量结构](499_lc_delivery_route.md) | [程序](../scripts/lc_evidence/delivery_route.py) · [结果](validation/lc_evidence_delivery_route_20261226.json) · [测试](../tests/test_lc_delivery_route.py) |
| 503 | [计入贸易后，厂库净退出与报告耗用还差多少](503_lc_delivery_trade.md) | [程序](../scripts/lc_evidence/delivery_trade.py) · [结果](validation/lc_evidence_delivery_trade_20261226.json) · [测试](../tests/test_lc_delivery_trade.py) |
| 504 | [同一祖期能否同时满足交货、劳动与资源约束](504_lc_delivery_prior_resource.md) | [程序](../scripts/lc_evidence/delivery_prior_resource.py) · [测试](../tests/test_lc_delivery_prior_resource.py) |
| 506 | [五周厂外去库能否填上 9 月余差](506_lc_delivery_offsite.md) | [程序](../scripts/lc_evidence/delivery_offsite.py) · [结果](validation/lc_evidence_delivery_offsite_20261226.json) · [测试](../tests/test_lc_delivery_offsite.py) |
| 508 | [直接读出两条工艺的月产能后，哪些产量变化仍需要负荷解释](508_lc_delivery_capacity.md) | [程序](../scripts/lc_evidence/delivery_capacity.py) · [结果](validation/lc_evidence_delivery_capacity_20261226.json) · [测试](../tests/test_lc_delivery_capacity.py) |

[返回分主题目录](#分主题目录)

<a name="section-509"></a>

### 511–519　工艺、库存分项与跨月价量对照

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 511 | [钢联总量与通惠原生量之间，还差哪一项](511_lc_delivery_recycling.md) | [程序](../scripts/lc_evidence/delivery_recycling.py) · [结果](validation/lc_evidence_delivery_recycling_20261226.json) · [测试](../tests/test_lc_delivery_recycling.py) |
| 512 | [哪些锂矿工艺能核到厂和日期](512_lc_delivery_events.md) | [程序](../scripts/lc_evidence/delivery_events.py) · [结果](validation/lc_evidence_delivery_events_20261226.json) · [测试](../tests/test_lc_delivery_events.py) |
| 519 | [价量同向的分支很多，为什么逐月比较仍有偏差](519_lc_delivery_mechanisms.md) | [程序](../scripts/lc_evidence/delivery_signed_release.py) · [结果](validation/lc_evidence_delivery_signs_489_20261226.json) |

[返回分主题目录](#分主题目录)

<a name="section-531"></a>

### 531　上期决策与库存起点

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 531 | [把上期排产和头寸放回模型后，价量偏差缩小了吗](531_lc_delivery_history.md) | [结果](validation/lc_evidence_delivery_closure_20261226.json) |

[返回分主题目录](#分主题目录)

<a name="section-549"></a>

### 549　调查月和实报排产

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 549 | [怎样把排产公告放回价格和库存检验](549_lc_delivery_plans.md) | [结果](validation/lc_evidence_delivery_history_release_20261226.json) |

[返回分主题目录](#分主题目录)

<a name="section-570"></a>

### 570　公告后的条件重解

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 570 | [新排产能否解释产量、库存和价格的共同变化](570_lc_delivery_announcement.md) | [结果](validation/lc_evidence_delivery_update_report_20261226.json) |

[返回分主题目录](#分主题目录)

<a name="section-576"></a>

### 576–1036　历史约束和市场联合核验

| 编号 | 原文 | 复核入口 |
| --- | --- | --- |
| 576 | [产量方向改善以后，为什么库存和价格仍然对不上](576_lc_delivery_worker.md) | [程序](../scripts/lc_evidence/delivery_lag_crosscheck.py) · [结果](validation/lc_evidence_delivery_memory_report_20261226.json) |
| 615 | [把报告耗用、净进口和厂库放回同一张物量账](615_lc_dispatch_gap.md) | [结果](validation/lc_evidence_dispatch_gap_20261227.json) |
| 625 | [605–626　交货、履约库存与期现价格的联合检验](625_lc_dispatch.md) | [程序](../scripts/lc_evidence/dispatch_split.py) · [结果](validation/lc_evidence_dispatch_review_20261227.json) |
| 633 | [629–633　从厂库倒推交货，能分清长单与机动发货吗？](633_lc_dispatch_quantity.md) | [程序](../scripts/lc_evidence/dispatch_quantity_release.py) · [结果](validation/lc_evidence_dispatch_quantity_20261228.json) |
| 635 | [627–628、634–635　六期条件均衡与高库存开端续期](635_lc_dispatch_renewal.md) | [程序](../scripts/lc_evidence/dispatch_renewal.py) · [结果](validation/lc_evidence_dispatch_six_20261228.json) |
| 639 | [636–640、645、647–649　高库存起点的借款边界与随机均衡](639_lc_dispatch_terminal.md) | [结果](validation/lc_evidence_dispatch_high_20261228.json) |
| 643 | [641–643　需求消息何时进入价格和产量](643_lc_dispatch_demand_timing.md) | [结果](validation/lc_evidence_dispatch_demand_panel_20261228.json) |
| 646 | [644、646　对照实际累库月份，随机分支能解释多少](646_lc_dispatch_realized_stock.md) | [结果](validation/lc_evidence_dispatch_distribution_20261228.json) |
| 650 | [650–651　机动发货能否同时解释实测厂库与市场方向](650_lc_dispatch_flex_support.md) | [结果](validation/lc_evidence_dispatch_flex_support_20261228.json) |
| 655 | [654–655　高库存开端的六期条件树与终端借款约束](655_lc_dispatch_warm.md) | [结果](validation/lc_evidence_dispatch_warm_pool_20261228.json) |
| 656 | [656–658、660　产量、合同与实际出厂怎样衔接](656_lc_dispatch_joint.md) | [结果](validation/lc_evidence_dispatch_joint_trace_20261228.json) |
| 661 | [659、661–663｜临时改期改变了谁的生产与发货](661_lc_dispatch_surprise.md) | [结果](validation/lc_evidence_dispatch_defer_20261228.json) |
| 667 | [664–669、671　企业提前知道可以改期，会多接单还是少发货](667_lc_dispatch_notice.md) | [结果](validation/lc_evidence_dispatch_advance_20261228.json) |
| 670 | [670、692–693、696　高库存解向前滚动一期后还成立吗](670_lc_dispatch_renew.md) | [结果](validation/lc_evidence_dispatch_nested_20261228.json) |
| 678 | [672–675、678、681　价量为什么反向，误差集中在哪一步](678_lc_dispatch_schedules.md) | [结果](validation/lc_evidence_dispatch_attribution_20261228.json) |
| 680 | [676–677、679–680　为什么物量上可以累库，企业却不愿意持有](680_lc_dispatch_storage.md) | [结果](validation/lc_evidence_dispatch_carry_20261228.json) |
| 682 | [682、687　后续库存可以调整时，企业愿意为下个月留货吗](682_lc_dispatch_carry_path.md) | [结果](validation/lc_evidence_dispatch_storage_path_20261228.json) |
| 688 | [684–686、688　一个市场实际结果，能否落在排产和价量变化的范围里](688_lc_dispatch_production_range.md) | [结果](validation/lc_evidence_dispatch_draw_20261228.json) |
| 694 | [689、690、694　预设两档排产后，增产的货去了哪里](694_lc_dispatch_contingent.md) | [结果](validation/lc_evidence_dispatch_contingent_20261228.json) |
| 697 | [695、697　排产增幅和上期升贴水在哪一步反向](697_lc_dispatch_signal_ceiling.md) | [结果](validation/lc_evidence_dispatch_signal_20261228.json) |
| 700 | [698–700　自然月天数、排产和发货的两种检验](700_lc_dispatch_calendar.md) | [结果](validation/lc_evidence_dispatch_quarter_20261228.json) |
| 702 | [701–702　辉石与云母同时缺矿时，可转受托生产的上限](702_lc_dispatch_overlap.md) | [结果](validation/lc_evidence_dispatch_recourse_20261228.json) |
| 706 | [703–706　下游提前预约提货，能否解释厂库变化](706_lc_dispatch_appointments.md) | [结果](validation/lc_evidence_dispatch_booking_20261228.json) |
| 709 | [707–709　产能开了多少，货能否照常发出](709_lc_dispatch_routes.md) | [结果](validation/lc_evidence_dispatch_native_20261228.json) |
| 710 | [期货升贴水从哪里来](710_lc_dispatch_pricing.md) | [结果](validation/lc_evidence_dispatch_settlement_20261228.json) |
| 711 | [为什么有闲置设备，产量仍然跟不上](711_lc_dispatch_utilization.md) | [结果](validation/lc_evidence_dispatch_utilization_20261228.json) |
| 712 | [订单什么时候变成实际提货](712_lc_dispatch_linked.md) | [结果](validation/lc_evidence_dispatch_linked_20261228.json) |
| 715 | [714–715　放宽持仓上限，能否改善期现定价和厂库表现](715_lc_dispatch_exposure.md) | [程序](../scripts/lc_evidence/dispatch_exposure_positions.py) · [结果](validation/lc_evidence_dispatch_exposure_market_20261228.json) |
| 716 | [716–718　局部区块通过后，为什么上一期又超差](716_lc_dispatch_ancestor.md) | [结果](validation/lc_evidence_dispatch_ancestor_20261228.json) |
| 719 | [三方持仓同时满足限额后，整树能走多远](719_lc_dispatch_feasible.md) | [结果](validation/lc_evidence_dispatch_feasible_20261228.json) |
| 720 | [新增五个交货月份的价格与公告时点](720_lc_dispatch_early.md) | [结果](validation/lc_evidence_dispatch_early_20261228.json) |
| 722 | [721–722　八个高库存后继解出后能否接回原决策](722_lc_dispatch_rolling.md) | [结果](validation/lc_evidence_dispatch_rolling_review_20261229.json) |
| 726 | [延后提货能否同时解释本月累库和下月出库](726_lc_dispatch_absorption.md) | [结果](validation/lc_evidence_dispatch_absorption_20261229.json) |
| 728 | [金融部门净仓为零时，期货风险溢价从哪里来](728_lc_dispatch_financing.md) | [结果](validation/lc_evidence_dispatch_financing_ledger_20261229.json) |
| 732 | [提前提货和跨月欠交能解释多少库存变化](732_lc_dispatch_backlog.md) | [结果](validation/lc_evidence_dispatch_backlog_20261229.json) |
| 733 | [733–734　公告排产、实际生产与联合概率基准](733_lc_dispatch_forecast.md) | [程序](../scripts/lc_evidence/dispatch_forecast_inputs.py) · [结果](validation/lc_evidence_dispatch_forecast_20261229.json) |
| 735 | [735–736　哪些参数能从已有观测中分开](735_lc_dispatch_local_screen.md) | [结果](validation/lc_evidence_dispatch_local_screen_20261229.json) |
| 738 | [耗用增加时，下游会补库还是去库](738_lc_dispatch_downstream.md) | [结果](validation/lc_evidence_dispatch_downstream_20261229.json) |
| 739 | [期货报价、次月现货与交割终值](739_lc_dispatch_delivery_terminal.md) | [结果](validation/lc_evidence_dispatch_delivery_terminal_20261229.json) |
| 740 | [补提旧货能挤掉多少次月新采购](740_lc_dispatch_displacement.md) | [结果](validation/lc_evidence_dispatch_displacement_20261229.json) |
| 741 | [厂库减少的货能否在下游库存中全部找到](741_lc_dispatch_transfer.md) | [程序](../scripts/lc_evidence/dispatch_transfer_evidence.py) · [结果](validation/lc_evidence_dispatch_transfer_20261229.json) |
| 742 | [期初真有货待交，能解释多少连续两月的厂库变化](742_lc_dispatch_legacy_goods.md) | [结果](validation/lc_evidence_dispatch_legacy_goods_20261229.json) |
| 743 | [为什么 2026 年 3—4 月使用旧货仍不够](743_lc_dispatch_legacy_calendar.md) | [结果](validation/lc_evidence_dispatch_legacy_calendar_20261229.json) |
| 746 | [去掉平均升贴水，还能识别金融风险厌恶吗](746_lc_dispatch_local_span.md) | [结果](validation/lc_evidence_dispatch_local_span_20261229.json) |
| 748 | [冻结现货预测，换成交割终值会怎样](748_lc_dispatch_delivery_gap.md) | [结果](validation/lc_evidence_dispatch_delivery_gap_20261229.json) |
| 749 | [下游原料增库对旧货和待提量有什么要求](749_lc_dispatch_buyer_test.md) | [结果](validation/lc_evidence_dispatch_buyer_test_20261229.json) |
| 750 | [扩样和公告措辞能解释排产偏差吗](750_lc_dispatch_plan_vintages.md) | [程序](../scripts/lc_evidence/dispatch_plan_vintages.py) · [结果](validation/lc_evidence_dispatch_plan_vintages_20261229.json) |
| 751 | [排产、执行和价格如何一起变化](751_lc_dispatch_execution_clock.md) | [结果](validation/lc_evidence_dispatch_execution_clock_20261229.json) |
| 752 | [把已付款未提货和机动欠交放进同一条库存路径](752_lc_dispatch_pickup_rights.md) | [结果](validation/lc_evidence_dispatch_pickup_rights_20261229.json) |
| 753 | [把下游接货与当期投入分开，足以解释厂库和正极库存吗](753_lc_dispatch_buyer_carry.md) | [结果](validation/lc_evidence_dispatch_buyer_carry_20261229.json) |
| 754 | [产量来源和厂库来源分别改变了哪些判断](754_lc_dispatch_source_cross.md) | [结果](validation/lc_evidence_dispatch_source_cross_20261229.json) |
| 755 | [同一份计划和一次实产能否同时落在原有产线范围内](755_lc_dispatch_plan_support.md) | [程序](../scripts/lc_evidence/dispatch_plan_support.py) · [结果](validation/lc_evidence_dispatch_plan_support_20261229.json) · [测试](../tests/test_lc_dispatch_plan_support.py) |
| 756 | [月末在途能否单独解释四月正极去库](756_lc_dispatch_transit_bound.md) | [结果](validation/lc_evidence_dispatch_transit_bound_20261229.json) |
| 757 | [复产和发货需要一起调整吗](757_lc_dispatch_flow_support.md) | [结果](validation/lc_evidence_dispatch_flow_support_20261229.json) |
| 759 | [758–759　让首月的发货和用矿真正传到次月](759_lc_dispatch_pair_support.md) | [结果](validation/lc_evidence_dispatch_pair_support_20261229.json) |
| 761 | [760–761　给定排产和期货报价，生产商能否留货](761_lc_dispatch_carry_cap.md) | [结果](validation/lc_evidence_dispatch_carry_cap_20261229.json) |
| 762 | [先区分库存起点差异和留货决策](762_lc_dispatch_opening_scale.md) | [结果](validation/lc_evidence_dispatch_opening_scale_20261229.json) |
| 763 | [两套厂库调查能否仅靠货权口径解释](763_lc_dispatch_common_title.md) | [结果](validation/lc_evidence_dispatch_common_title_20261229.json) |
| 765 | [764–765　上月怎样形成需要的厂库](765_lc_dispatch_parent_stock.md) | [结果](validation/lc_evidence_dispatch_parent_stock_20261229.json) |
| 766 | [同一份排产能覆盖多少个实现](766_lc_dispatch_plan_table.md) | [程序](../scripts/lc_evidence/dispatch_plan_table.py) · [结果](validation/lc_evidence_dispatch_plan_table_20261229.json) · [测试](../tests/test_lc_dispatch_plan_table.py) |
| 767 | [上月少发的货，下月能否补回来](767_lc_dispatch_shipment_reversal.md) | [结果](validation/lc_evidence_dispatch_shipment_reversal_20261229.json) |
| 769 | [768–769　减少盐厂发货后，下游还能按原来的方式生产吗](769_lc_dispatch_receiving_budget.md) | [结果](validation/lc_evidence_dispatch_receiving_budget_20261229.json) |
| 770 | [买方不留原料是否仍是最优选择](770_lc_dispatch_buffer_branch.md) | [结果](validation/lc_evidence_dispatch_buffer_branch_20261229.json) |
| 771 | [上月少接货时，正极厂能否动用旧库存](771_lc_dispatch_buffer_need.md) | [程序](../scripts/lc_evidence/dispatch_buffer_need.py) · [结果](validation/lc_evidence_dispatch_buffer_need_20261229.json) · [测试](../tests/test_lc_dispatch_buffer_need.py) |
| 772 | [下游能否通过储藏原料把接货与投入分开](772_lc_dispatch_buffer_model.md) | [程序](../scripts/lc_evidence/dispatch_buffer_model.py) · [测试](../tests/test_lc_dispatch_buffer_linear.py) |
| 773 | [允许买方提前备料，能否解释盐厂累库](773_lc_dispatch_buffer_solve.md) | [结果](validation/lc_evidence_dispatch_buffer_solve_20261229.json) |
| 774 | [上月基差与随后现货意外如何区分](774_lc_dispatch_prior_spread.md) | [结果](validation/lc_evidence_dispatch_prior_spread_20261229.json) |
| 775 | [产量与厂库的刊载精度能分开三个参数吗](775_lc_dispatch_local_resolution.md) | [程序](../scripts/lc_evidence/dispatch_local_resolution.py) · [结果](validation/lc_evidence_dispatch_local_resolution_20261229.json) · [测试](../tests/test_lc_dispatch_local_resolution.py) |
| 776 | [上月多留已付货，能否形成所需厂库](776_lc_dispatch_parent_pickup.md) | [程序](../scripts/lc_evidence/dispatch_parent_pickup.py) · [结果](validation/lc_evidence_dispatch_parent_pickup_20261229.json) |
| 777 | [提前预留的工位能否落在需要的工艺上](777_lc_dispatch_line_reserve.md) | [程序](../scripts/lc_evidence/dispatch_line_reserve.py) · [结果](validation/lc_evidence_dispatch_line_reserve_20261229.json) · [测试](../tests/test_lc_dispatch_line_reserve.py) |
| 778 | [原开端有多依赖后来公布的排产](778_lc_dispatch_opening_rows.md) | [程序](../scripts/lc_evidence/dispatch_opening_rows.py) · [结果](validation/lc_evidence_dispatch_opening_rows_20261229.json) · [测试](../tests/test_lc_dispatch_opening_rows.py) |
| 779 | [去掉事后公告后，哪几项判断可能改变](779_lc_dispatch_opening_effect.md) | [结果](validation/lc_evidence_dispatch_opening_effect_20261229.json) |
| 780 | [只保留上月报价行，重解三个原案例](780_lc_dispatch_quote_open.md) | [结果](validation/lc_evidence_dispatch_quote_open_20261229.json) |
| 781 | [原 D 的联合误差能靠放大扰动覆盖多少个月](781_lc_dispatch_error_support.md) | [结果](validation/lc_evidence_dispatch_error_support_20261229.json) |
| 782 | [不动后继的继承状态，能否只调整父节点](782_lc_dispatch_inherited_price.md) | [程序](../scripts/lc_evidence/live_quota.py) · [结果](validation/lc_evidence_dispatch_inherited_price_20261229.json) · [测试](../tests/test_lc_dispatch_inherited_price.py) |
| 783 | [现货涨幅和升贴水同时超出条件均值，哪些解释仍有可能](783_lc_dispatch_gap_review.md) | [结果](validation/lc_evidence_dispatch_gap_review_20261229.json) |
| 784 | [同一工艺的自营与受托能否共用班次](784_lc_dispatch_share_slots.md) | [程序](../scripts/lc_evidence/dispatch_share_slots.py) · [结果](validation/lc_evidence_dispatch_share_slots_20261229.json) · [测试](../tests/test_lc_dispatch_share_slots.py) |
| 785 | [同一份需求消息分两个月兑现，能改善期现定价吗](785_lc_dispatch_split_demand.md) | [程序](../scripts/lc_evidence/dispatch_split_demand.py) · [结果](validation/lc_evidence_dispatch_split_demand_20261229.json) |
| 786 | [2025 年 8 月，辉石线需要增加多少生产时间](786_lc_dispatch_spodumene_scope.md) | [程序](../scripts/lc_evidence/dispatch_spodumene_scope.py) · [结果](validation/lc_evidence_dispatch_spodumene_scope_20261229.json) · [测试](../tests/test_lc_dispatch_spodumene_scope.py) |
| 787 | [正极库存减少能约束多少实际领用](787_lc_dispatch_buyer_scope.md) | [程序](../scripts/lc_evidence/dispatch_buyer_scope.py) · [结果](validation/lc_evidence_dispatch_buyer_scope_20261229.json) · [测试](../tests/test_lc_dispatch_buyer_scope.py) |
| 788 | [固定未来现货路径，改变金融估值能解释多少基差](788_lc_dispatch_kernel_bound.md) | [结果](validation/lc_evidence_dispatch_kernel_bound_20261229.json) |
| 790 | [789–790　既有订单下，卖方愿意留货、买方愿意签约吗](790_lc_dispatch_commit_balance.md) | [结果](validation/lc_evidence_dispatch_commit_balance_20261229.json) |
| 791 | [其他市场情形下的发货也可以调整时](791_lc_dispatch_commit_flex.md) | [结果](validation/lc_evidence_dispatch_commit_flex_20261229.json) |
| 792 | [同一套发货安排，能否支持下一批采购决定](792_lc_dispatch_commit_inner.md) | [结果](validation/lc_evidence_dispatch_commit_inner_20261229.json) |
| 793 | [发货量减少时，下游最终产出够不够](793_lc_dispatch_commit_floor.md) | [结果](validation/lc_evidence_dispatch_commit_floor_20261229.json) |
| 794 | [两套调查能否描述同一条产量和厂库路径](794_lc_dispatch_measure_common.md) | [程序](../scripts/lc_evidence/dispatch_measure_common.py) · [结果](validation/lc_evidence_dispatch_measure_common_20261229.json) · [测试](../tests/test_lc_dispatch_measure_common.py) |
| 795 | [实价上端能否缓解两期接货的资源约束](795_lc_dispatch_commit_reprice.md) | [结果](validation/lc_evidence_dispatch_commit_reprice_20261229.json) |
| 796 | [现货重新定价后，首月期货能否与留货和采购相容](796_lc_dispatch_commit_valuation.md) | [结果](validation/lc_evidence_dispatch_commit_valuation_20261229.json) |
| 797 | [同一组交货、留货和报价能否兑现](797_lc_dispatch_commit_profiler.md) | [结果](validation/lc_evidence_dispatch_commit_profiler_20261229.json) |
| 798 | [同规格的合同到货和机动采购能否进入同一投入池](798_lc_dispatch_pool_evidence.md) | [程序](../scripts/lc_evidence/dispatch_model.py) |
| 799 | [能从辉石增产推断电池级碳酸锂增供吗](799_lc_dispatch_grade_mapping.md) | [程序](../scripts/lc_evidence/dispatch_grade_mapping.py) · [结果](validation/lc_evidence_dispatch_grade_mapping_20261229.json) · [测试](../tests/test_lc_dispatch_grade_mapping.py) |
| 800 | [合格实提和机动领用共池后的两期物量支持](800_lc_dispatch_pool_gate.md) | [程序](../scripts/lc_evidence/dispatch_pool_gate.py) · [结果](validation/lc_evidence_dispatch_pool_gate_20261229.json) |
| 801 | [首月定价与发货方案能否离开误差带边缘](801_lc_dispatch_commit_interior.md) | [结果](validation/lc_evidence_dispatch_commit_interior_20261229.json) |
| 802 | [共池签单的两侧必要界与同址比较](802_lc_dispatch_pool_bounds.md) | [程序](../scripts/lc_evidence/dispatch_pool_ceiling.py) · [结果](validation/lc_evidence_dispatch_pool_bounds_20261229.json) |
| 803 | [同规格原料可以混用，生产商会多留货吗](803_lc_dispatch_pool_trial.md) | [结果](validation/lc_evidence_dispatch_pool_trial_20261229.json) |
| 804 | [为什么改变采购方式后，平均升贴水只变了约三个基点](804_lc_dispatch_pool_price.md) | [结果](validation/lc_evidence_dispatch_pool_price_20261229.json) |
| 805 | [修补继承报价和排产后，能否接回原高库存后继](805_lc_dispatch_roll_patch.md) | [结果](validation/lc_evidence_dispatch_roll_patch_20261229.json) |
| 806 | [把期初库存全部用完，国产碳酸锂能否覆盖锂电耗用](806_lc_dispatch_external_supply.md) | [程序](../scripts/lc_evidence/dispatch_external_supply.py) · [结果](validation/lc_evidence_dispatch_external_supply_20261229.json) · [测试](../tests/test_lc_dispatch_external_supply.py) |
| 807 | [全额计入进口后，每个月末的总库存能否对上](807_lc_dispatch_stock_bridge.md) | [程序](../scripts/lc_evidence/dispatch_stock_bridge.py) · [结果](validation/lc_evidence_dispatch_stock_bridge_20261229.json) · [测试](../tests/test_lc_dispatch_stock_bridge.py) |
| 808 | [国产厂门出库可以代表哪一部分锂电耗用](808_lc_dispatch_supply_scope.md) | [程序](../scripts/lc_evidence/dispatch_supply_scope.py) · [结果](validation/lc_evidence_dispatch_supply_scope_20261229.json) · [测试](../tests/test_lc_dispatch_supply_scope.py) |
| 809 | [固定报价日后，30 天期限能否解释原基差误差](809_lc_dispatch_tenor.md) | [程序](../scripts/lc_evidence/dispatch_tenor.py) · [结果](validation/lc_evidence_dispatch_tenor_20261229.json) · [测试](../tests/test_lc_dispatch_tenor.py) |
| 810 | [内部排产为何在月均上总低于实产](810_lc_dispatch_plan_tilt.md) | [结果](validation/lc_evidence_dispatch_plan_tilt_20261229.json) |
| 811 | [把两个交货月接在一起，市场解释能否改善](811_lc_dispatch_dependence.md) | [结果](validation/lc_evidence_dispatch_dependence_20261229.json) |
| 812 | [哪类冲击的跨月联系影响库存与升贴水评分](812_lc_dispatch_dependence_shocks.md) | [结果](validation/lc_evidence_dispatch_dependence_shocks_20261229.json) |
| 813 | [外采锂辉石提前锁单，能否锁住次月到厂量](813_lc_dispatch_arrival_evidence.md) | — |
| 814 | [自营锂辉石到货能否提前一期定量](814_lc_dispatch_arrival_probe.md) | [程序](../scripts/lc_evidence/dispatch_arrival_probe.py) · [结果](validation/lc_evidence_dispatch_arrival_probe_20261229.json) · [测试](../tests/test_lc_dispatch_arrival_probe.py) |
| 815 | [提前确定自营辉石到货，能否改善排产、发货和厂库](815_lc_dispatch_arrival_trial.md) | [程序](../scripts/lc_evidence/dispatch_arrival_model.py) · [结果](validation/lc_evidence_dispatch_arrival_trial_20261229.json) |
| 816 | [V2.0 的基准解如何复算](816_lc_dispatch_v2_reference.md) | [程序](../scripts/lc_evidence/dispatch_v2_state.py) · [结果](validation/lc_evidence_dispatch_v2_reference_20261229.json) |
| 817 | [排产公告会不会只是企业获得新信息后的更新](817_lc_dispatch_v2_signal.md) | [程序](../scripts/lc_evidence/dispatch_v2_signal.py) · [结果](validation/lc_evidence_dispatch_v2_signal_20261229.json) |
| 818 | [同一仓位上限下，换到远月有没有边际好处](818_lc_dispatch_v2_strip.md) | [程序](../scripts/lc_evidence/dispatch_v2_strip.py) · [结果](validation/lc_evidence_dispatch_v2_strip_20261229.json) |
| 819 | [扩到所有可开仓节点后，跨月报价能否改善对照](819_lc_dispatch_v2_calendar_book.md) | [程序](../scripts/lc_evidence/dispatch_v2_book_rows.py) · [结果](validation/lc_evidence_dispatch_v2_calendar_book_20261229.json) |
| 820 | [八个超出实产范围的月份，排产和执行各差在哪里](820_lc_dispatch_v2_support.md) | [程序](../scripts/lc_evidence/dispatch_v2_support.py) · [结果](validation/lc_evidence_dispatch_v2_support_20261229.json) |
| 821 | [长期产业、上市后报价和交付树各回答什么问题](821_lc_dispatch_industry_archive.md) | [程序](../scripts/lc_evidence/dispatch_industry_archive.py) · [结果](validation/lc_evidence_dispatch_industry_archive_20261229.json) |
| 822 | [同一月份里，哪些方向差异来自取价时点和统计范围](822_lc_dispatch_industry_bridge.md) | [程序](../scripts/lc_evidence/dispatch_industry_bridge.py) · [结果](validation/lc_evidence_dispatch_industry_bridge_20261229.json) |
| 823 | [上月需求和矿价能否帮助判断下月锂价和产量](823_lc_dispatch_industry_dynamics.md) | [程序](../scripts/lc_evidence/dispatch_industry_dynamics.py) · [结果](validation/lc_evidence_dispatch_industry_dynamics_20261229.json) |
| 824 | [矿价是在辉石减产之前变化，还是与行业周期共同变化](824_lc_dispatch_industry_placebo.md) | [程序](../scripts/lc_evidence/dispatch_industry_placebo.py) · [结果](validation/lc_evidence_dispatch_industry_placebo_20261229.json) |
| 825 | [下月跨月价差应当与哪两份合约比较](825_lc_dispatch_industry_futures.md) | [程序](../scripts/lc_evidence/dispatch_industry_strip.py) · [结果](validation/lc_evidence_dispatch_industry_futures_20261229.json) |
| 826 | [将同合约基准带回原来 22 个月](826_lc_dispatch_industry_match.md) | [程序](../scripts/lc_evidence/dispatch_industry_match.py) · [结果](validation/lc_evidence_dispatch_industry_match_20261229.json) |
| 827 | [日历控制能解释多少留段误差](827_lc_dispatch_industry_projection.md) | [程序](../scripts/lc_evidence/dispatch_industry_projection.py) · [结果](validation/lc_evidence_dispatch_industry_projection_20261229.json) |
| 828 | [同一对合约到了下个月，原持仓能否支持它们的定价](828_lc_dispatch_industry_third.md) | [程序](../scripts/lc_evidence/dispatch_industry_third.py) · [结果](validation/lc_evidence_dispatch_industry_third_20261229.json) |
| 829 | [固定两份合约后，模型能解释下个月的价差重估吗](829_lc_dispatch_industry_reprice.md) | [程序](../scripts/lc_evidence/dispatch_industry_reprice.py) · [结果](validation/lc_evidence_dispatch_industry_reprice_20261229.json) |
| 830 | [延伸十四个月，逐项检查能否进入原来的检验](830_lc_dispatch_industry_supplement.md) | [结果](validation/lc_evidence_dispatch_industry_supplement_20261229.json) |
| 831 | [铁锂产量与实际价格同涨时，装车结构一定同步吗](831_lc_dispatch_industry_route_demand.md) | [结果](validation/lc_evidence_dispatch_industry_route_demand_20261229.json) |
| 832 | [一个共同规模能否解释三工艺的调查分母](832_lc_dispatch_industry_scale.md) | [结果](validation/lc_evidence_dispatch_industry_scale_20261229.json) |
| 833 | [加入在建和爬坡队列后，哪些产能路径仍可行](833_lc_dispatch_industry_cohorts.md) | [结果](validation/lc_evidence_dispatch_industry_cohorts_20261229.json) |
| 834 | [从统计图直接读取两条产能层，复核建设路径](834_lc_dispatch_industry_direct.md) | [结果](validation/lc_evidence_dispatch_industry_direct_20261229.json) |
| 835 | [允许不同的初始设备后，新增项目还能否按固定比例分配](835_lc_dispatch_industry_invest.md) | [结果](validation/lc_evidence_dispatch_industry_invest_20261229.json) |
| 836 | [同一个月、同一条工艺，两种产能口径能否相容](836_lc_dispatch_industry_overlap.md) | [结果](validation/lc_evidence_dispatch_industry_overlap_20261229.json) |
| 837 | [把冶炼厂和下游月末实物库存向前追溯](837_lc_dispatch_industry_stock_history.md) | [结果](validation/lc_evidence_dispatch_industry_stock_history_20261229.json) |
| 838 | [冶炼厂累库时，是全链增加还是库存向厂内集中](838_lc_dispatch_industry_stock_balance.md) | [结果](validation/lc_evidence_dispatch_industry_stock_balance_20261229.json) |
| 839 | [三条工艺的相对产量和开工率能否同时匹配](839_lc_dispatch_industry_loading.md) | [结果](validation/lc_evidence_dispatch_industry_loading_20261229.json) |
| 840 | [两条线能否每月只给一条线新增项目](840_lc_dispatch_industry_exclusive.md) | [结果](validation/lc_evidence_dispatch_industry_exclusive_20261229.json) |
| 841 | [为什么是五月，这个结论有多稳](841_lc_dispatch_industry_timing_bound.md) | [结果](validation/lc_evidence_dispatch_industry_timing_bound_20261229.json) |
| 842 | [找得到正确的工艺顺序，给它多少概率](842_lc_dispatch_industry_ranking.md) | [结果](validation/lc_evidence_dispatch_industry_ranking_20261229.json) |
| 843 | [库存的位置能帮助判断价格吗](843_lc_dispatch_industry_stock_prices.md) | [结果](validation/lc_evidence_dispatch_industry_stock_prices_20261229.json) |
| 844 | [在同一条历史上核对两环物量](844_lc_dispatch_industry_rings_path.md) | [结果](validation/lc_evidence_dispatch_industry_rings_path_20261229.json) |
| 845 | [损耗可变时仍缺多少物量](845_lc_dispatch_industry_retention.md) | [结果](validation/lc_evidence_dispatch_industry_retention_20261229.json) |
| 846 | [代入实产和成品贸易，两环能否闭合](846_lc_dispatch_industry_external.md) | [结果](validation/lc_evidence_dispatch_industry_external_20261229.json) |
| 847 | [更换调查范围会不会推翻两环判断](847_lc_dispatch_industry_ring_sources.md) | [结果](validation/lc_evidence_dispatch_industry_ring_sources_20261229.json) |
| 848 | [合同实提不变时，机动发货和领用能否分开](848_lc_dispatch_industry_routing.md) | [结果](validation/lc_evidence_dispatch_industry_routing_20261229.json) |
| 849 | [一条历史能否同时解释库存、现货和升贴水](849_lc_dispatch_industry_market_path.md) | [结果](validation/lc_evidence_dispatch_industry_market_path_20261229.json) |
| 850 | [分开能找到，两项放在一起能否沿同一条历史走完](850_lc_dispatch_industry_sequence.md) | [结果](validation/lc_evidence_dispatch_industry_sequence_20261229.json) |
| 851 | [允许现货报价任意偏移，还剩多少联合误差](851_lc_dispatch_industry_numeraire.md) | [结果](validation/lc_evidence_dispatch_industry_numeraire_20261229.json) |
| 852 | [原来的期货报价由谁定价，可调整多少](852_lc_dispatch_industry_kernel.md) | [结果](validation/lc_evidence_dispatch_industry_kernel_20261229.json) |
| 853 | [保留现货路径，只改风险权重能挽回多少失配](853_lc_dispatch_industry_envelope.md) | [结果](validation/lc_evidence_dispatch_industry_envelope_20261229.json) |
| 854 | [能否把次月交割比较从 11 对扩至 20 对](854_lc_dispatch_industry_delivery.md) | [程序](../scripts/lc_evidence/dispatch_industry_delivery.py) · [结果](validation/lc_evidence_dispatch_industry_delivery_20261229.json) · [测试](../tests/test_lc_dispatch_industry_delivery.py) |
| 855 | [滚动期货报价换一天，三月反证还剩多少](855_lc_dispatch_industry_mark_clock.md) | [结果](validation/lc_evidence_dispatch_industry_mark_clock_20261229.json) |
| 856 | [合同先提后，哪些连续三个月还允许机动发货偏离当月领用](856_lc_dispatch_industry_dispatch_span.md) | [结果](validation/lc_evidence_dispatch_industry_dispatch_span_20261229.json) |
| 857 | [固定比例建设下，需要多少转用或停线](857_lc_dispatch_industry_capacity_shift.md) | [结果](validation/lc_evidence_dispatch_industry_capacity_shift_20261229.json) |
| 858 | [同一开端延长一期，第三个月的升贴水变了多少](858_lc_dispatch_industry_depth.md) | [程序](../scripts/lc_evidence/dispatch_industry_depth.py) · [结果](validation/lc_evidence_dispatch_industry_depth_20261229.json) |
| 859 | [把期限换月和同一合约的重新定价分开](859_lc_dispatch_industry_roll_news.md) | [结果](validation/lc_evidence_dispatch_industry_roll_news_20261229.json) |
| 860 | [两条期货腿同向时，模型少了多少共同波动](860_lc_dispatch_industry_curve_move.md) | [结果](validation/lc_evidence_dispatch_industry_curve_move_20261229.json) |
| 861 | [把排产中心和厂库分散度分开核算](861_lc_dispatch_industry_marginal.md) | [结果](validation/lc_evidence_dispatch_industry_marginal_20261229.json) |
| 862 | [主模型取舍与重解条件](862_lc_dispatch_industry_decision.md) | — |
| 863 | [单条工艺停多少可用线时，才会触及原生产槽](863_lc_dispatch_industry_availability.md) | [程序](../scripts/lc_evidence/live_cap.py) · [结果](validation/lc_evidence_dispatch_industry_availability_20261229.json) |
| 864 | [改变首月生产，能消掉两环实物缺口吗](864_lc_dispatch_industry_flow_cap.md) | [结果](validation/lc_evidence_dispatch_industry_flow_cap_20261229.json) |
| 865 | [允许八支后继调整后，父节点的债券条件会怎样变化](865_lc_dispatch_industry_parent_step.md) | [程序](../scripts/lc_evidence/dispatch_industry_parent_step.py) · [结果](validation/lc_evidence_dispatch_industry_parent_step_20261229.json) |
| 866 | [是否只是没有抽到足够大的共同波动](866_lc_dispatch_industry_reach.md) | [结果](validation/lc_evidence_dispatch_industry_reach_20261229.json) |
| 867 | [辉石线检修预告发布时，两份合约的共同涨幅已走了多少](867_lc_dispatch_industry_notice.md) | [程序](../scripts/lc_evidence/dispatch_industry_notice.py) · [结果](validation/lc_evidence_dispatch_industry_notice_20261229.json) |
| 868 | [哪些参数能改变同一合约的重估](868_lc_dispatch_industry_curve_tangent.md) | [结果](validation/lc_evidence_dispatch_industry_curve_tangent_20261229.json) |
| 869 | [共同波动与期限差能否由一个参数分开调节](869_lc_dispatch_industry_screen_curve.md) | [结果](validation/lc_evidence_dispatch_industry_screen_curve_20261229.json) |
| 870 | [提前交货的预期，在三月和四月合约之间留下了吗](870_lc_dispatch_industry_export_date.md) | [结果](validation/lc_evidence_dispatch_industry_export_date_20261229.json) |
| 871 | [电池出口更集中在三月吗](871_lc_dispatch_industry_batteries.md) | [结果](validation/lc_evidence_dispatch_industry_batteries_20261229.json) |
| 872 | [下一次求解要先排除什么](872_lc_dispatch_industry_decision_next.md) | — |
| 873 | [两份期货的共同波动，多少随现货一起变动](873_lc_dispatch_industry_spot_leg.md) | [结果](validation/lc_evidence_dispatch_industry_spot_leg_20261229.json) |
| 874 | [同一段行情里，两份厂库统计给出了不同的价库关系](874_lc_dispatch_industry_stock_moment.md) | [结果](validation/lc_evidence_dispatch_industry_stock_moment_20261229.json) |
| 875 | [拿掉目标排产后，压力月同码重估是否恢复](875_lc_dispatch_industry_opening_clock.md) | [结果](validation/lc_evidence_dispatch_industry_opening_clock_20261229.json) |
| 876 | [价库协方差是否只由一个月带来](876_lc_dispatch_industry_cov_bound.md) | [结果](validation/lc_evidence_dispatch_industry_cov_bound_20261229.json) |
| 877 | [发货与现货调整后，次月期货还能否同时对上](877_lc_dispatch_industry_roll_support.md) | [结果](validation/lc_evidence_dispatch_industry_roll_support_20261229.json) |
| 878 | [放开定价权重，未来现货范围够不够](878_lc_dispatch_industry_payoff_span.md) | [结果](validation/lc_evidence_dispatch_industry_payoff_span_20261229.json) |
| 879 | [改动一个厂库读数，能否解释两项价库关系](879_lc_dispatch_industry_level_error.md) | [结果](validation/lc_evidence_dispatch_industry_level_error_20261229.json) |
| 880 | [联调父子决策后，偏差在哪一层最大](880_lc_dispatch_industry_parent_remainder.md) | [程序](../scripts/lc_evidence/dispatch_industry_parent_remainder.py) · [结果](validation/lc_evidence_dispatch_industry_parent_remainder_20261229.json) · [测试](../tests/test_lc_dispatch_industry_parent_remainder.py) |
| 881 | [要有多少个库存水平偏离，才可能解释波动缺口](881_lc_dispatch_industry_stock_scale.md) | [结果](validation/lc_evidence_dispatch_industry_stock_scale_20261229.json) |
| 882 | [只让高库存第 3 支后继响应继承状态](882_lc_dispatch_industry_child_transport.md) | [程序](../scripts/lc_evidence/dispatch_industry_child_transport.py) · [结果](validation/lc_evidence_dispatch_industry_child_transport_20261229.json) · [测试](../tests/test_lc_dispatch_industry_child_transport.py) |
| 883 | [次月期货重估与第三个月实际现货](883_lc_dispatch_industry_external_terminal.md) | [结果](validation/lc_evidence_dispatch_industry_payoff_span_20261229.json) |
| 884 | [厂商愿意留货时，工人和厂商能否接受同一债价](884_lc_dispatch_industry_joint_debt.md) | [结果](validation/lc_evidence_dispatch_industry_joint_debt_20261229.json) |
| 885 | [按原来的消费比例，下游还有没有钱接货](885_lc_dispatch_industry_receipt_cash.md) | [结果](validation/lc_evidence_dispatch_industry_receipt_cash_20261229.json) |
| 886 | [放开买方的贴现核后，原采购量还能保留吗](886_lc_dispatch_industry_buyer_order.md) | [程序](../scripts/lc_evidence/dispatch_model.py) · [结果](validation/lc_evidence_dispatch_industry_buyer_order_20261229.json) |
| 887 | [实际债价与一个月中债即期曲线的量级](887_lc_dispatch_industry_bond_scale.md) | [结果](validation/lc_evidence_dispatch_industry_bond_scale_20261229.json) |
| 888 | [统一资金价格，能解释多少升贴水偏差](888_lc_dispatch_industry_funded_storage.md) | [结果](validation/lc_evidence_dispatch_industry_funded_storage_20261229.json) |
| 889 | [在模型自己的分支上，联合误差可能有多大](889_lc_dispatch_industry_score_support.md) | [结果](validation/lc_evidence_dispatch_industry_score_support_20261229.json) |
| 890 | [异常月份集中在一小段时间，能解释联合偏差吗](890_lc_dispatch_industry_episode_bound.md) | [结果](validation/lc_evidence_dispatch_industry_episode_bound_20261229.json) |
| 891 | [主模型取舍与下一次重解的条件](891_lc_dispatch_industry_model_gate.md) | — |
| 892 | [早窗损失后的有效线时恢复限制](892_lc_dispatch_hours_recovery.md) | [结果](validation/lc_evidence_dispatch_hours_recovery_20261230.json) |
| 893 | [合同和机动货各推迟一部分，能否同时解释两地库存](893_lc_dispatch_hours_pickup.md) | [程序](../scripts/lc_evidence/dispatch_hours_pickup.py) · [结果](validation/lc_evidence_dispatch_hours_pickup_20261230.json) · [测试](../tests/test_lc_dispatch_hours_pickup.py) |
| 894 | [当期报关折量能覆盖多少矿石路线产出](894_lc_dispatch_hours_ore.md) | [结果](validation/lc_evidence_dispatch_hours_ore_20261230.json) |
| 895 | [辉石线时损失能否把产量、厂库与期货重估同时推向实测值](895_lc_dispatch_hours.md) | [程序](../scripts/lc_evidence/dispatch_tangent.py) · [结果](validation/lc_evidence_dispatch_hours_20261230.json) |
| 896 | [固定上月报价后，六项评分约束几个变动方向](896_lc_dispatch_hours_marks.md) | [结果](validation/lc_evidence_dispatch_hours_marks_20261230.json) |
| 897 | [放开两地调货后，还要改变多少合计用料](897_lc_dispatch_hours_use.md) | [程序](../scripts/lc_evidence/dispatch_hours_use.py) · [结果](validation/lc_evidence_dispatch_hours_use_20261230.json) · [测试](../tests/test_lc_dispatch_hours_use.py) |
| 898 | [已签批次下，辉石工位最多能少用多少时间](898_lc_dispatch_hours_slots.md) | [结果](validation/lc_evidence_dispatch_hours_slots_20261230.json) |
| 899 | [辉石线时的一阶方向能否直接代入有限幅度方程](899_lc_dispatch_hours_faces.md) | [程序](../scripts/lc_evidence/dispatch_hours_faces.py) · [结果](validation/lc_evidence_dispatch_hours_faces_20261230.json) · [测试](../tests/test_lc_dispatch_hours_faces.py) |
| 900 | [同一合约重估能否识别到期现货预期的修正](900_lc_dispatch_hours_expectation.md) | [程序](../scripts/lc_evidence/dispatch_hours_expectation.py) · [结果](validation/lc_evidence_dispatch_hours_expectation_20261230.json) |
| 901 | [用正极完工量能解释全国碳酸锂耗用的转折吗](901_lc_dispatch_hours_demand.md) | [程序](../scripts/lc_evidence/dispatch_hours_demand.py) · [结果](validation/lc_evidence_dispatch_hours_demand_20261230.json) · [测试](../tests/test_lc_dispatch_hours_demand.py) |
| 902 | [用量与产量之比能否排除换算基期的影响](902_lc_dispatch_hours_units.md) | [程序](../scripts/lc_evidence/dispatch_hours_units.py) · [结果](validation/lc_evidence_dispatch_hours_units_20261230.json) |
| 903 | [进出口跨期能否填上两地实物账的缺口](903_lc_dispatch_hours_customs.md) | [结果](validation/lc_evidence_dispatch_hours_customs_20261230.json) |
| 904 | [计入其他库存，能解释合计用量比的缺口吗](904_lc_dispatch_hours_perimeter.md) | [程序](../scripts/lc_evidence/dispatch_hours_perimeter.py) · [结果](validation/lc_evidence_dispatch_hours_perimeter_20261230.json) · [测试](../tests/test_lc_dispatch_hours_perimeter.py) |
| 905 | [另刊全国耗用能否与两环成品物量闭合](905_lc_dispatch_hours_meter.md) | [程序](../scripts/lc_evidence/dispatch_hours_meter.py) · [结果](validation/lc_evidence_dispatch_hours_meter_20261230.json) |
| 906 | [高库存开端的父子层能否共同清算](906_lc_dispatch_hours_splice.md) | [程序](../scripts/lc_evidence/dispatch_hours_splice.py) · [结果](validation/lc_evidence_dispatch_hours_splice_20261230.json) |
| 907 | [能否只调中间一期融资来修复高库存开端的债券条件](907_lc_dispatch_hours_bond_bridge.md) | [程序](../scripts/lc_evidence/dispatch_hours_bond_bridge.py) · [结果](validation/lc_evidence_dispatch_hours_bond_bridge_20261230.json) · [测试](../tests/test_lc_dispatch_hours_bond_bridge.py) |
| 908 | [把已知的下月消息与上月状态分开](908_lc_dispatch_hours_strip.md) | [程序](../scripts/lc_evidence/dispatch_hours_strip.py) · [结果](validation/lc_evidence_dispatch_hours_strip_20261230.json) |
| 909 | [二月和三月从同一个一月开端出发](909_lc_dispatch_hours_common.md) | [程序](../scripts/lc_evidence/dispatch_hours_common.py) · [结果](validation/lc_evidence_dispatch_hours_common_20261230.json) |
| 910 | [报价单行开端的有限位移复核](910_lc_dispatch_hours_secant.md) | [结果](validation/lc_evidence_dispatch_hours_secant_20261230.json) |
| 911 | [需求和材料预告能否直接放进原状态](911_lc_dispatch_hours_queued.md) | [程序](../scripts/lc_evidence/dispatch_hours_queued.py) · [测试](../tests/test_lc_dispatch_hours_queued.py) |
| 912 | [同一个月末，延续和重置会留下怎样的物量差](912_lc_dispatch_hours_reset.md) | [程序](../scripts/lc_evidence/dispatch_hours_reset.py) · [结果](validation/lc_evidence_dispatch_hours_reset_20261230.json) |
| 913 | [固定矿耗能否把两种矿价换算成制盐成本差](913_lc_dispatch_hours_recipes.md) | [程序](../scripts/lc_evidence/dispatch_hours_recipes.py) · [结果](validation/lc_evidence_dispatch_hours_recipes_20261230.json) · [测试](../tests/test_lc_dispatch_hours_recipes.py) |
| 914 | [看到上月三档报价，能分清过去的状态和即将兑现的变化吗](914_lc_dispatch_hours_projection.md) | [程序](../scripts/lc_evidence/dispatch_hours_projection.py) · [结果](validation/lc_evidence_dispatch_hours_projection_20261230.json) |
| 915 | [高库存下改动父决策后，第 3 支还能完整解出吗](915_lc_dispatch_hours_inherit.md) | [程序](../scripts/lc_evidence/dispatch_hours_inherit.py) · [结果](validation/lc_evidence_dispatch_hours_inherit_20261230.json) |
| 916 | [接回第 3 支后，调整其余七支的贴现权重够不够](916_lc_dispatch_hours_weights.md) | [程序](../scripts/lc_evidence/dispatch_hours_weights.py) · [结果](validation/lc_evidence_dispatch_hours_weights_20261230.json) · [测试](../tests/test_lc_dispatch_hours_weights.py) |
| 917 | [全国耗用与正极完工量能否服从同一套单耗](917_lc_dispatch_recipe_intensity.md) | [程序](../scripts/lc_evidence/dispatch_recipe_intensity.py) · [结果](validation/lc_evidence_dispatch_recipe_intensity_20261230.json) |
| 918 | [锂盐投入和用工更难替代时，单位耗用怎样变化](918_lc_dispatch_recipe_screen.md) | [程序](../scripts/lc_evidence/dispatch_recipe.py) · [结果](validation/lc_evidence_dispatch_recipe_screen_20261230.json) |
| 919 | [更强的材料与用工互补能否在原树上解出](919_lc_dispatch_recipe_solve.md) | [程序](../scripts/lc_evidence/dispatch_recipe_audit.py) · [结果](validation/lc_evidence_dispatch_recipe_solve_20261230.json) |
| 920 | [单位投入更稳定，能否改善库存和期货重估](920_lc_dispatch_recipe_joint.md) | [程序](../scripts/lc_evidence/dispatch_recipe_joint.py) · [结果](validation/lc_evidence_dispatch_recipe_joint_20261230.json) |
| 921 | [高库存开端下，七支政策响应能否修复父层条件](921_lc_dispatch_recipe_feedback.md) | [程序](../scripts/lc_evidence/dispatch_recipe_feedback.py) · [结果](validation/lc_evidence_dispatch_recipe_feedback_20261230.json) · [测试](../tests/test_lc_dispatch_recipe_feedback.py) |
| 922 | [小幅调整未来需求和原料创新，够不够放大期货的共同波动](922_lc_dispatch_recipe_amplitude.md) | [程序](../scripts/lc_evidence/dispatch_recipe_amplitude.py) · [结果](validation/lc_evidence_dispatch_recipe_amplitude_20261230.json) |
| 923 | [首月接下的合同会在后两个月挤满受托工位吗](923_lc_dispatch_recipe_routing.md) | [程序](../scripts/lc_evidence/contract_pool.py) · [结果](validation/lc_evidence_dispatch_recipe_routing_20261230.json) |
| 924 | [开仓前两张合约的共同波动能预告下月振幅吗](924_lc_dispatch_recipe_prior.md) | [程序](../scripts/lc_evidence/dispatch_recipe_prior.py) · [结果](validation/lc_evidence_dispatch_recipe_prior_20261230.json) · [测试](../tests/test_lc_dispatch_recipe_prior.py) |
| 925 | [只看实价和另刊耗用，买方能否支持两者一起变动](925_lc_dispatch_recipe_absorption.md) | [程序](../scripts/lc_evidence/dispatch_recipe_absorption.py) · [结果](validation/lc_evidence_dispatch_recipe_absorption_20261230.json) |
| 926 | [从原 D 的需求、工资与产品量复核两月恒等式](926_lc_dispatch_recipe_identity.md) | [程序](../scripts/lc_evidence/dispatch_recipe_identity.py) · [结果](validation/lc_evidence_dispatch_recipe_absorption_20261230.json) · [测试](../tests/test_lc_dispatch_recipe_identity.py) |
| 927 | [换算单位为什么可以让每一窗都有解，却不能同时解释这些月](927_lc_dispatch_recipe_numeraire.md) | [程序](../scripts/lc_evidence/dispatch_recipe_numeraire.py) · [结果](validation/lc_evidence_dispatch_recipe_numeraire_20261230.json) |
| 928 | [用较长产业序列复核原 D 的创新量级](928_lc_dispatch_recipe_scale.md) | [程序](../scripts/lc_evidence/dispatch_recipe_scale.py) · [结果](validation/lc_evidence_dispatch_recipe_scale_20261230.json) |
| 929 | [机动货到厂后等一个月再用，能否改善量、库和同码重估](929_lc_dispatch_clock_screen.md) | [程序](../scripts/lc_evidence/dispatch_clock_model.py) · [结果](validation/lc_evidence_dispatch_clock_screen_20261230.json) |
| 930 | [到厂后须等到下月领用的比例有多大](930_lc_dispatch_clock_coverage.md) | [程序](../scripts/lc_evidence/dispatch_clock_coverage.py) · [结果](validation/lc_evidence_dispatch_clock_coverage_20261230.json) |
| 931 | [铁锂成品毛值与机动采购份额的相容性](931_lc_dispatch_clock_share.md) | [程序](../scripts/lc_evidence/dispatch_clock_share.py) · [结果](validation/lc_evidence_dispatch_clock_share_20261230.json) · [测试](../tests/test_lc_dispatch_clock_share.py) |
| 932 | [同一个当期耗用弹性能否同时解释早段和后段](932_lc_dispatch_clock_elasticity.md) | [程序](../scripts/lc_evidence/dispatch_clock_elasticity.py) · [结果](validation/lc_evidence_dispatch_clock_elasticity_20261230.json) |
| 933 | [同一组买方能否把全国耗用同时当作收货和投入](933_lc_dispatch_clock_scope.md) | [程序](../scripts/lc_evidence/dispatch_clock_scope.py) · [结果](validation/lc_evidence_dispatch_clock_scope_20261230.json) · [测试](../tests/test_lc_dispatch_clock_scope.py) |
| 934 | [同一个七月报价能否解释前后两次变化](934_lc_dispatch_clock_prices.md) | [程序](../scripts/lc_evidence/dispatch_clock_prices.py) · [结果](validation/lc_evidence_dispatch_clock_prices_20261230.json) · [测试](../tests/test_lc_dispatch_clock_prices.py) |
| 935 | [动力铁锂报价中的碳酸锂价值份额](935_lc_dispatch_formula_anchor.md) | [程序](../scripts/lc_evidence/dispatch_formula_anchor.py) · [结果](validation/lc_evidence_dispatch_formula_anchor_20261230.json) · [测试](../tests/test_lc_dispatch_formula_anchor.py) |
| 936 | [固定物料配方，允许成本份额随价格变化](936_lc_dispatch_formula_screen.md) | [程序](../scripts/lc_evidence/dispatch_formula_model.py) · [结果](validation/lc_evidence_dispatch_formula_screen_20261230.json) |
| 937 | [固定配方下的两次完整联立求解](937_lc_dispatch_formula_pilot.md) | [程序](../scripts/lc_evidence/dispatch_formula_pilot.py) · [结果](validation/lc_evidence_dispatch_formula_pilot_20261230.json) · [测试](../tests/test_lc_dispatch_formula_pilot.py) |
| 938 | [方形铁锂电芯报价与原 D 的等价碳酸锂单耗](938_lc_dispatch_formula_cell.md) | [程序](../scripts/lc_evidence/dispatch_formula_cell.py) · [结果](validation/lc_evidence_dispatch_formula_cell_20261230.json) · [测试](../tests/test_lc_dispatch_formula_cell.py) |
| 939 | [失败地址均在工人末期借款约束](939_lc_dispatch_formula_gate.md) | [程序](../scripts/lc_evidence/dispatch_formula_gate.py) · [结果](validation/lc_evidence_dispatch_formula_gate_20261230.json) · [测试](../tests/test_lc_dispatch_formula_gate.py) |
| 940 | [允许工人末期借款触限，直接迭代能否接上](940_lc_dispatch_formula_boundary.md) | [程序](../scripts/lc_evidence/dispatch_formula_boundary.py) · [结果](validation/lc_evidence_dispatch_formula_boundary_20261230.json) · [测试](../tests/test_lc_dispatch_formula_boundary.py) |
| 941 | [固定配方能解释压力月的累库，不能同时解释两个月的量价](941_lc_dispatch_formula_warm.md) | [程序](../scripts/lc_evidence/dispatch_warm_start.py) · [结果](validation/lc_evidence_dispatch_formula_warm_20261230.json) · [测试](../tests/test_lc_dispatch_formula_warm.py) |
| 942 | [两个缺报价月份能否另找正极材料对价](942_lc_dispatch_formula_quotes.md) | [程序](../scripts/lc_evidence/dispatch_formula_quotes.py) · [结果](validation/lc_evidence_dispatch_formula_quotes_20261230.json) · [测试](../tests/test_lc_dispatch_formula_quotes.py) |
| 943 | [用两个试点的另一版同日报价核对材料份额](943_lc_dispatch_formula_external.md) | [程序](../scripts/lc_evidence/dispatch_formula_external.py) · [结果](validation/lc_evidence_dispatch_formula_external_20261230.json) · [测试](../tests/test_lc_dispatch_formula_external.py) |
| 944 | [固定配方试点中，重定基准和开端各能解释多少](944_lc_dispatch_formula_rebase.md) | [程序](../scripts/lc_evidence/dispatch_formula_rebase.py) · [结果](validation/lc_evidence_dispatch_formula_rebase_20261230.json) · [测试](../tests/test_lc_dispatch_formula_rebase.py) |
| 945 | [铁锂报价随锂盐价格变动，扣除锂盐后的价差又如何变化](945_lc_dispatch_nest_conversion.md) | [程序](../scripts/lc_evidence/dispatch_nest_conversion.py) · [结果](validation/lc_evidence_dispatch_nest_conversion_20261230.json) · [测试](../tests/test_lc_dispatch_nest_conversion.py) |
| 946 | [把固定投料放到中间环节，保留后续组装](946_lc_dispatch_nest_screen.md) | [程序](../scripts/lc_evidence/dispatch_nest_local.py) · [结果](validation/lc_evidence_dispatch_nest_screen_20261230.json) · [测试](../tests/test_lc_dispatch_nest_screen.py) |
| 947 | [同码两腿的更新能否改善随后两个实际现货终点的预测](947_lc_dispatch_nest_horizons.md) | [程序](../scripts/lc_evidence/dispatch_nest_horizons.py) · [结果](validation/lc_evidence_dispatch_nest_horizons_20261230.json) · [测试](../tests/test_lc_dispatch_nest_horizons.py) |
| 948 | [扣除碳酸锂和磷酸铁后，每吨铁锂的剩余对价能否固定](948_lc_dispatch_nest_phosphate.md) | [程序](../scripts/lc_evidence/dispatch_nest_phosphate.py) · [结果](validation/lc_evidence_dispatch_nest_phosphate_20261230.json) · [测试](../tests/test_lc_dispatch_nest_phosphate.py) |
| 949 | [排产与实绩披露前后，固定交割月期价和现货的变化](949_lc_dispatch_nest_release.md) | [程序](../scripts/lc_evidence/dispatch_nest_release.py) · [结果](validation/lc_evidence_dispatch_nest_release_20261230.json) · [测试](../tests/test_lc_dispatch_nest_release.py) |
| 950 | [方形铁锂电芯报价能否支持组装端的固定材料份额](950_lc_dispatch_nest_cell.md) | [程序](../scripts/lc_evidence/dispatch_nest_cell.py) · [结果](validation/lc_evidence_dispatch_nest_cell_20261230.json) · [测试](../tests/test_lc_dispatch_nest_cell.py) |
| 951 | [分开中间加工和最终组装后，两个试点能否完成清算](951_lc_dispatch_nest_pilot.md) | [程序](../scripts/lc_evidence/dispatch_nest_audit.py) · [结果](validation/lc_evidence_dispatch_nest_pilot_20261230.json) · [测试](../tests/test_lc_dispatch_nest_pilot.py) |
| 952 | [加工与组装分开后，两组期货重估和厂库仍不能同时解释](952_lc_dispatch_nest_gate.md) | [程序](../scripts/lc_evidence/dispatch_nest_gate.py) · [结果](validation/lc_evidence_dispatch_nest_gate_20261230.json) · [测试](../tests/test_lc_dispatch_nest_gate.py) |
| 953 | [从同一组旧报价出发，原 D 的更新幅度能否追上现货平移](953_lc_dispatch_nest_innovation.md) | [程序](../scripts/lc_evidence/dispatch_nest_innovation.py) · [结果](validation/lc_evidence_dispatch_nest_innovation_20261230.json) · [测试](../tests/test_lc_dispatch_nest_innovation.py) |
| 954 | [12 月 30 日上午的主模型取舍](954_lc_dispatch_model_choice.md) | [结果](validation/lc_evidence_dispatch_recipe_joint_20261230.json) |
| 955 | [高库存开端的投资条件与融资条件能否给出同一个债价](955_lc_dispatch_bridge_debt.md) | [程序](../scripts/lc_evidence/dispatch_bridge_debt.py) · [结果](validation/lc_evidence_dispatch_bridge_debt_20261230.json) · [测试](../tests/test_lc_dispatch_bridge_debt.py) |
| 956 | [沿用上月决策，能否修复下一月的市场偏差](956_lc_dispatch_bridge_paths.md) | [程序](../scripts/lc_evidence/dispatch_bridge_paths.py) · [结果](validation/lc_evidence_dispatch_bridge_paths_20261230.json) · [测试](../tests/test_lc_dispatch_bridge_paths.py) |
| 957 | [延续和重置能否在同一个报价日使用相同的资料](957_lc_dispatch_bridge_clock.md) | [程序](../scripts/lc_evidence/dispatch_bridge_clock.py) · [结果](validation/lc_evidence_dispatch_bridge_clock_20261230.json) · [测试](../tests/test_lc_dispatch_bridge_clock.py) |
| 958 | [换算成吨后，怎样避免把重置造成的库存跳跃当成累库](958_lc_dispatch_bridge_scale.md) | [程序](../scripts/lc_evidence/dispatch_bridge_scale.py) · [结果](validation/lc_evidence_dispatch_bridge_scale_20261230.json) · [测试](../tests/test_lc_dispatch_bridge_scale.py) |
| 959 | [固定进入报价，一条新消息需要同时移动哪几项价格](959_lc_dispatch_bridge_curve.md) | [程序](../scripts/lc_evidence/dispatch_bridge_curve.py) · [结果](validation/lc_evidence_dispatch_bridge_curve_20261230.json) · [测试](../tests/test_lc_dispatch_bridge_curve.py) |
| 960 | [需求消息和原料成本分别怎样改变报价与出厂量](960_lc_dispatch_bridge_signals.md) | [程序](../scripts/lc_evidence/dispatch_bridge_signals.py) · [结果](validation/lc_evidence_dispatch_bridge_signals_20261230.json) · [测试](../tests/test_lc_dispatch_bridge_signals.py) |
| 961 | [把当期一半需求消息延后一个月兑现，能否同时改善实物和重估](961_lc_dispatch_timing_signal.md) | [程序](../scripts/lc_evidence/dispatch_timing_signal.py) · [结果](validation/lc_evidence_dispatch_timing_signal_20261230.json) · [测试](../tests/test_lc_dispatch_timing_signal.py) |
| 962 | [父决策与八支继承一起调整后，哪一层仍不满足条件](962_lc_dispatch_timing_parent.md) | [程序](../scripts/lc_evidence/dispatch_timing_parent.py) · [结果](validation/lc_evidence_dispatch_timing_parent_20261230.json) · [测试](../tests/test_lc_dispatch_timing_parent.py) |
| 963 | [延后部分需求兑现，库存水平和库存环比怎样变化](963_lc_dispatch_timing_gate.md) | [程序](../scripts/lc_evidence/dispatch_timing_gate.py) · [结果](validation/lc_evidence_dispatch_timing_gate_20261230.json) · [测试](../tests/test_lc_dispatch_timing_gate.py) |
| 964 | [半数需求推迟一个月后，切线能否预告换面与定价结果](964_lc_dispatch_timing_exception.md) | [程序](../scripts/lc_evidence/dispatch_timing_exception_trial.py) · [结果](validation/lc_evidence_dispatch_timing_exception_20261230.json) · [测试](../tests/test_lc_dispatch_timing_exception.py) |
| 965 | [固定高库存父决策后，八个六期后继能否分别求解](965_lc_dispatch_timing_continuation.md) | [程序](../scripts/lc_evidence/dispatch_timing_continuation.py) · [结果](validation/lc_evidence_dispatch_timing_continuation_20261230.json) · [测试](../tests/test_lc_dispatch_timing_continuation.py) |
| 966 | [工作主模型与四十组经济关系的取舍](966_lc_dispatch_timing_decision.md) | [程序](../scripts/lc_evidence/dispatch_v2_residuals.py) |
| 967 | [原 D 已解参数邻域的多期限持仓复核](967_lc_dispatch_support_pilot.md) | [程序](../scripts/lc_evidence/dispatch_support_pilot.py) · [结果](validation/lc_evidence_dispatch_support_pilot_20261230.json) · [测试](../tests/test_lc_dispatch_support_pilot.py) |
| 968 | [原 D 的近月持仓在多大范围内有报价支持](968_lc_dispatch_support_neighborhood.md) | [程序](../scripts/lc_evidence/dispatch_support_neighborhood.py) · [结果](validation/lc_evidence_dispatch_support_neighborhood_20261230.json) · [测试](../tests/test_lc_dispatch_support_neighborhood.py) |
| 969 | [持仓优势的线性预测能否复现已解端点](969_lc_dispatch_support_alignment.md) | [程序](../scripts/lc_evidence/dispatch_support_alignment.py) · [结果](validation/lc_evidence_dispatch_support_neighborhood_20261230.json) · [测试](../tests/test_lc_dispatch_support_alignment.py) |
| 970 | [同一继承状态下，生产端和金融端能否接受同一债价](970_lc_dispatch_support_bonds.md) | [程序](../scripts/lc_evidence/dispatch_support_bonds.py) · [测试](../tests/test_lc_dispatch_support_bonds.py) |
| 971 | [看不见真实冲击分支时，期货报价能否分开三个参数](971_lc_dispatch_support_mixture.md) | [程序](../scripts/lc_evidence/dispatch_support_mixture.py) · [结果](validation/lc_evidence_dispatch_support_mixture_20261230.json) · [测试](../tests/test_lc_dispatch_support_mixture.py) |
| 972 | [同一个月末库存能否同时解释前后两个月](972_lc_dispatch_support_endpoints.md) | [程序](../scripts/lc_evidence/dispatch_support_endpoints.py) · [结果](validation/lc_evidence_dispatch_support_endpoints_20261230.json) · [测试](../tests/test_lc_dispatch_support_endpoints.py) |
| 973 | [混合弱方向在原树上的可行域复核](973_lc_dispatch_support_domain.md) | [程序](../scripts/lc_evidence/dispatch_support_domain.py) · [结果](validation/lc_evidence_dispatch_support_domain_20261230.json) · [测试](../tests/test_lc_dispatch_support_domain.py) |
| 974 | [连续量库失败，先卡在单月还是跨月](974_lc_dispatch_support_separation.md) | [程序](../scripts/lc_evidence/dispatch_support_separation.py) · [结果](validation/lc_evidence_dispatch_support_separation_20261230.json) · [测试](../tests/test_lc_dispatch_support_separation.py) |
| 975 | [生产恢复时，出厂量按同样比例变化够不够](975_lc_dispatch_support_throughput.md) | [程序](../scripts/lc_evidence/dispatch_support_throughput.py) · [结果](validation/lc_evidence_dispatch_support_throughput_20261230.json) · [测试](../tests/test_lc_dispatch_support_throughput.py) |
| 976 | [上月两份合约的报价能否解释机动出厂的调整方向](976_lc_dispatch_support_carry.md) | [程序](../scripts/lc_evidence/dispatch_support_carry.py) · [结果](validation/lc_evidence_dispatch_support_carry_20261230.json) · [测试](../tests/test_lc_dispatch_support_carry.py) |
| 977 | [高库存末支的末三层联合校正](977_lc_dispatch_support_families.md) | [程序](../scripts/lc_evidence/dispatch_support_families.py) · [结果](validation/lc_evidence_dispatch_support_families_20261230.json) · [测试](../tests/test_lc_dispatch_support_families.py) |
| 978 | [高库存第十八个方向为何未获接受](978_lc_dispatch_support_rejection.md) | [程序](../scripts/lc_evidence/live_quota.py) · [结果](validation/lc_evidence_dispatch_support_rejection_20261230.json) · [测试](../tests/test_lc_dispatch_support_rejection.py) |
| 979 | [固定控制下的精确状态前推](979_lc_dispatch_support_transport.md) | [程序](../scripts/lc_evidence/dispatch_local_audit.py) · [结果](validation/lc_evidence_dispatch_support_transport_20261230.json) · [测试](../tests/test_lc_dispatch_support_transport.py) |
| 980 | [调整合同提货日期后，还需改变多少机动出厂量](980_lc_dispatch_support_pickup.md) | [程序](../scripts/lc_evidence/dispatch_support_pickup.py) · [结果](validation/lc_evidence_dispatch_support_pickup_20261230.json) · [测试](../tests/test_lc_dispatch_support_pickup.py) |
| 981 | [把原有机动业务跨月改期，能否满足连续量库变化](981_lc_dispatch_support_routing.md) | [程序](../scripts/lc_evidence/dispatch_support_lots.py) · [结果](validation/lc_evidence_dispatch_support_routing_20261230.json) · [测试](../tests/test_lc_dispatch_support_routing.py) |
| 982 | [给定实价和厂库，下游还能保持原来的需求、工资与非锂产出吗](982_lc_dispatch_support_buyer.md) | [程序](../scripts/lc_evidence/dispatch_support_buyer.py) · [结果](validation/lc_evidence_dispatch_support_buyer_20261230.json) · [测试](../tests/test_lc_dispatch_support_buyer.py) |
| 983 | [二月是否共同调整，怎样改变三四月的物量判断](983_lc_dispatch_support_february.md) | [程序](../scripts/lc_evidence/dispatch_support_february.py) · [结果](validation/lc_evidence_dispatch_support_february_20261230.json) · [测试](../tests/test_lc_dispatch_support_february.py) |
| 984 | [二月末必须留下什么货，哪一个月的价格最先出现冲突](984_lc_dispatch_support_balance.md) | [程序](../scripts/lc_evidence/dispatch_support_balance.py) · [结果](validation/lc_evidence_dispatch_support_balance_20261230.json) · [测试](../tests/test_lc_dispatch_support_balance.py) |
| 985 | [放开需求权重，能否单独解释二月的价格和货流](985_lc_dispatch_support_weight.md) | [程序](../scripts/lc_evidence/dispatch_support_weight.py) · [结果](validation/lc_evidence_dispatch_support_weight_20261230.json) · [测试](../tests/test_lc_dispatch_support_weight.py) |
| 986 | [让工资和非锂产出一起调整，二月的最终品够分吗](986_lc_dispatch_support_activity.md) | [程序](../scripts/lc_evidence/dispatch_support_activity.py) · [结果](validation/lc_evidence_dispatch_support_activity_20261230.json) · [测试](../tests/test_lc_dispatch_support_activity.py) |
| 987 | [当期收货和领用分开以后，二月的去库能否接上三月的补库](987_lc_dispatch_support_usage.md) | [程序](../scripts/lc_evidence/dispatch_support_usage.py) · [结果](validation/lc_evidence_dispatch_support_usage_20261230.json) · [测试](../tests/test_lc_dispatch_support_usage.py) |
| 988 | [按一月实产换算后，下游库存能覆盖二月的最低领用吗](988_lc_dispatch_support_coverage.md) | [程序](../scripts/lc_evidence/dispatch_round_inputs.py) · [结果](validation/lc_evidence_dispatch_support_coverage_20261230.json) · [测试](../tests/test_lc_dispatch_support_coverage.py) |
| 989 | [把同一份实产放回生产账，二月还能剩多少最终品](989_lc_dispatch_support_expenses.md) | [程序](../scripts/lc_evidence/dispatch_support_expenses.py) · [结果](validation/lc_evidence_dispatch_support_expenses_20261230.json) · [测试](../tests/test_lc_dispatch_support_expenses.py) |
| 990 | [二月剩下的最终品，能否接上一月的消费和债价](990_lc_dispatch_support_parent.md) | [程序](../scripts/lc_evidence/dispatch_support_parent.py) · [结果](validation/lc_evidence_dispatch_support_parent_20261230.json) · [测试](../tests/test_lc_dispatch_support_parent.py) |
| 991 | [按同一交割月追踪，两笔期货允许多大的二月现货变动](991_lc_dispatch_support_repricing.md) | [程序](../scripts/lc_evidence/dispatch_support_repricing.py) · [结果](validation/lc_evidence_dispatch_support_repricing_20261230.json) · [测试](../tests/test_lc_dispatch_support_repricing.py) |
| 992 | [能对上结算价的起点，为什么无法只改交货日期](992_lc_dispatch_support_intersection.md) | [程序](../scripts/lc_evidence/dispatch_support_intersection.py) · [结果](validation/lc_evidence_dispatch_support_intersection_20261230.json) · [测试](../tests/test_lc_dispatch_support_intersection.py) |
| 993 | [把二月机动发货量完全放开，产销和价格能相容吗](993_lc_dispatch_support_release.md) | [程序](../scripts/lc_evidence/dispatch_support_release.py) · [结果](validation/lc_evidence_dispatch_support_release_20261230.json) · [测试](../tests/test_lc_dispatch_support_release.py) |
| 994 | [同一个一月起点，能否同时产生期货报价和足够低的二月需求](994_lc_dispatch_support_preferences.md) | [程序](../scripts/lc_evidence/dispatch_support_preferences.py) · [结果](validation/lc_evidence_dispatch_support_preferences_20261230.json) · [测试](../tests/test_lc_dispatch_support_preferences.py) |
| 995 | [如果新到的合同料先入库，二月的买方账会怎样](995_lc_dispatch_support_composition.md) | [程序](../scripts/lc_evidence/dispatch_support_composition.py) · [结果](validation/lc_evidence_dispatch_support_composition_20261230.json) · [测试](../tests/test_lc_dispatch_support_composition.py) |
| 996 | [两种到厂原料如果能自由调配，分账还管用吗](996_lc_dispatch_support_exchange.md) | [程序](../scripts/lc_evidence/dispatch_support_exchange.py) · [结果](validation/lc_evidence_dispatch_support_exchange_20261230.json) · [测试](../tests/test_lc_dispatch_support_exchange.py) |
| 997 | [合同原料能留到下月，能否同时解释厂库与期货重估](997_lc_dispatch_dual_model.md) | [程序](../scripts/lc_evidence/dispatch_dual_model.py) · [结果](validation/lc_evidence_dispatch_dual_model_20261230.json) |
| 998 | [下游能否通过换料获益](998_lc_dispatch_dual_rights.md) | [程序](../scripts/lc_evidence/dispatch_dual_rights.py) · [结果](validation/lc_evidence_dispatch_dual_rights_20261230.json) |
| 999 | [两份同码合约能否由一组后继价格支持](999_lc_dispatch_dual_support.md) | [程序](../scripts/lc_evidence/dispatch_dual_support.py) · [结果](validation/lc_evidence_dispatch_dual_support_20261230.json) |
| 1000 | [两类原料能调多少，替用后交给谁](1000_lc_dispatch_dual_permission.md) | [程序](../scripts/lc_evidence/dispatch_dual_permission.py) · [结果](validation/lc_evidence_dispatch_dual_permission_20261230.json) |
| 1001 | [允许跨月持料后，原混料模型的零结余是否仍成立](1001_lc_dispatch_dual_pool.md) | [程序](../scripts/lc_evidence/dispatch_dual_pool.py) · [结果](validation/lc_evidence_dispatch_dual_pool_20261230.json) |
| 1002 | [可替用的下游原料能否在跨月后改善期现联检](1002_lc_dispatch_common_trial.md) | [程序](../scripts/lc_evidence/dispatch_common_model.py) · [结果](validation/lc_evidence_dispatch_common_trial_20261230.json) |
| 1003 | [固定产量会把三月的发货调整方向判反](1003_lc_dispatch_common_gate.md) | [程序](../scripts/lc_evidence/dispatch_common_gate.py) · [结果](validation/lc_evidence_dispatch_common_gate_20261230.json) |
| 1004 | [二月少生产，三月再补回来，原有下游投料还能维持吗](1004_lc_dispatch_common_retiming.md) | [程序](../scripts/lc_evidence/dispatch_common_retiming.py) · [结果](validation/lc_evidence_dispatch_common_retiming_20261230.json) |
| 1005 | [让下游自由调整产量，二月能否同时满足实价、厂库和消费条件](1005_lc_dispatch_common_worker.md) | [程序](../scripts/lc_evidence/dispatch_common_worker.py) · [结果](validation/lc_evidence_dispatch_common_worker_20261230.json) |
| 1006 | [新增自购料能有多少直接补进合同用途](1006_lc_dispatch_marginal_rights.md) | [程序](../scripts/lc_evidence/dispatch_marginal_rights.py) · [结果](validation/lc_evidence_dispatch_marginal_rights_20261230.json) |
| 1007 | [把现货评分日和原料计价期分开，二月的判断会变吗](1007_lc_dispatch_input_quote_bridge.md) | [程序](../scripts/lc_evidence/dispatch_input_quote_bridge.py) · [结果](validation/lc_evidence_dispatch_input_quote_bridge_20261230.json) |
| 1008 | [产能有余，为什么没有按三月的幅度复产](1008_lc_dispatch_restart_supply.md) | [程序](../scripts/lc_evidence/dispatch_restart_supply.py) · [结果](validation/lc_evidence_dispatch_restart_supply_20261231.json) · [测试](../tests/test_lc_dispatch_restart_supply.py) |
| 1009 | [二月基数与三月复产怎样影响反弹幅度](1009_lc_dispatch_restart_base.md) | [程序](../scripts/lc_evidence/dispatch_restart_base.py) · [结果](validation/lc_evidence_dispatch_restart_base_20261231.json) · [测试](../tests/test_lc_dispatch_restart_base.py) |
| 1010 | [只改二月预期，能否解释四月合约的两段重估](1010_lc_dispatch_matched_revision.md) | [程序](../scripts/lc_evidence/dispatch_matched_revision.py) · [结果](validation/lc_evidence_dispatch_matched_revision_20261231.json) · [测试](../tests/test_lc_dispatch_matched_revision.py) |
| 1011 | [让二月排产、当月生产和三月复产共同调整](1011_lc_dispatch_restart_joint.md) | [程序](../scripts/lc_evidence/dispatch_restart_joint.py) · [结果](validation/lc_evidence_dispatch_restart_joint_20261231.json) · [测试](../tests/test_lc_dispatch_restart_joint.py) |
| 1012 | [共同复产时间能否同时解释总产量与工艺构成](1012_lc_dispatch_restart_hours.md) | [程序](../scripts/lc_evidence/dispatch_restart_hours.py) · [结果](validation/lc_evidence_dispatch_restart_hours_20261231.json) · [测试](../tests/test_lc_dispatch_restart_hours.py) |
| 1013 | [同一个复产安排，放到八组开端还成立吗](1013_lc_dispatch_restart_openings.md) | [程序](../scripts/lc_evidence/dispatch_restart_openings.py) · [结果](validation/lc_evidence_dispatch_restart_openings_20261231.json) · [测试](../tests/test_lc_dispatch_restart_openings.py) |
| 1014 | [固定工位时，受托批次的工艺分配能否改变增长方向](1014_lc_dispatch_restart_assignment.md) | [程序](../scripts/lc_evidence/dispatch_restart_assignment.py) · [结果](validation/lc_evidence_dispatch_restart_assignment_20261231.json) · [测试](../tests/test_lc_dispatch_restart_assignment.py) |
| 1015 | [把生产时间与受托订单的分配一起考虑，能分辨哪个在起作用吗](1015_lc_dispatch_restart_rank.md) | [程序](../scripts/lc_evidence/dispatch_restart_rank.py) · [结果](validation/lc_evidence_dispatch_restart_rank_20261231.json) · [测试](../tests/test_lc_dispatch_restart_rank.py) |
| 1016 | [2026 年末实验交接](1016_lc_year_end_handoff.md) | — |
| 1017 | [同一合约跨月重估对参数和市场路径的约束](1017_lc_term_support.md) | [程序](../scripts/lc_evidence/term_support.py) · [结果](validation/term_support_20270102.json) · [测试](../tests/test_lc_term_support.py) |
| 1018 | [持续需求、预告信息与排产成本](1018_lc_persistent_news.md) | [程序](../scripts/lc_evidence/compact_market.py) |
| 1019 | [条件树与跨期政策的区别](1019_lc_continuation_checks.md) | [程序](../scripts/lc_evidence/continuation_bridge.py) · [测试](../tests/test_lc_continuation_bridge.py) |
| 1020 | [库存触底之后，生产和期货报价怎样调整](1020_lc_inventory_boundary.md) | [程序](../scripts/lc_evidence/compact_obstacle.py) · [测试](../tests/test_lc_compact_inventory.py) |
| 1021 | [从库存与期现价格的方向分辨模型](1021_lc_storage_and_quotes.md) | [程序](../scripts/lc_evidence/compact_carry.py) · [测试](../tests/test_lc_compact_inventory.py) |
| 1022 | [高库存开端的父子联立检验](1022_lc_joint_continuation.md) | [程序](../scripts/lc_evidence/continuation_feedback.py) · [测试](../tests/test_lc_continuation_feedback.py) |
| 1023 | [近月清算后，谁还愿意跨月换仓](1023_lc_deferred_limits.md) | [程序](../scripts/lc_evidence/zero_position_bounds.py) · [测试](../tests/test_lc_zero_position_bounds.py) |
| 1024 | [两份期货合约共同交易后，原生产决策能否延续](1024_lc_one_date_market.md) | [程序](../scripts/lc_evidence/one_date_market.py) · [测试](../tests/test_lc_one_date_market.py) |
| 1025 | [现货路径不变时，两份同码合约的重估能走多远](1025_lc_pricing_and_paths.md) | [程序](../scripts/lc_evidence/paired_exit_support.py) · [测试](../tests/test_lc_joint_prices.py) |
| 1026 | [价量波动能否与正价格、正领用量共存](1026_lc_demand_calibration.md) | [程序](../scripts/lc_evidence/demand_envelope.py) · [测试](../tests/test_lc_joint_prices.py) |
| 1027 | [同一条生产和交付历史能否贯穿两个月](1027_lc_linked_history.md) | [程序](../scripts/lc_evidence/flow_bounds.py) · [测试](../tests/test_lc_linked_history.py) |
| 1028 | [提前释放爬坡能力与两期开端的融资检验](1028_lc_ramp_continuation.md) | [程序](../scripts/lc_evidence/linked_history.py) · [测试](../tests/test_lc_linked_history.py) |
| 1029 | [如何同时处理正价、零领用和零库存](1029_lc_positive_market.md) | [程序](../scripts/lc_evidence/positive_market.py) · [测试](../tests/test_lc_linked_history.py) |
| 1030 | [补回一个月后，今天的排产和报价是否仍成立](1030_lc_continuation_grid.md) | [程序](../scripts/lc_evidence/continuation_grid.py) · [测试](../tests/test_lc_linked_history.py) |
| 1031 | [后继触底造成多大误差，期限结构的改善又来自哪里](1031_lc_continuation_and_scores.md) | [程序](../scripts/lc_evidence/continuation_audit.py) · [测试](../tests/test_lc_continuation_audit.py) |
| 1032 | [延长一期后，哪一批订单和出厂量还要变](1032_lc_linked_orders.md) | [程序](../scripts/lc_evidence/dispatch_linked_orders.py) · [测试](../tests/test_lc_dispatch_linked_orders.py) |
| 1033 | [什么时候能把追加一吨的计价和第十日现货分开](1033_lc_joint_reference.md) | [程序](../scripts/lc_evidence/dispatch_joint_reference.py) · [测试](../tests/test_lc_dispatch_joint_reference.py) |
| 1034 | [少签合同能否同时解释采购和期货持仓](1034_lc_order_support.md) | [程序](../scripts/lc_evidence/dispatch_order_support.py) · [测试](../tests/test_lc_dispatch_order_support.py) |
| 1035 | [盐厂为何一边留货，一边卖出期货](1035_lc_seller_carry.md) | [程序](../scripts/lc_evidence/dispatch_seller_carry.py) · [测试](../tests/test_lc_dispatch_seller_carry.py) |
| 1036 | [少签之后，二月的实物流能否支持一月的期货和债券价格](1036_lc_worker_bound.md) | [程序](../scripts/lc_evidence/dispatch_worker_bound.py) · [测试](../tests/test_lc_dispatch_worker_bound.py) |

[返回分主题目录](#分主题目录)

<!-- research-index:end -->
