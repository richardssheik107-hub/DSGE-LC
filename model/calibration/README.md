# 基准参数与校准证据

核对日期：2026年12月1日。用于12月4日组会准备。

[parameter_ledger_20261204.json](parameter_ledger_20261204.json)逐项登记[Parameters](../dsge/parameters.py)的全部33个字段，保存当前值、单位、参数类别、证据状态、来源和后续校准目标。账本用于核对模型设定，不会自动覆盖求解器配置；本次没有修改经济核心中的默认值。

## 怎样读取

`current_value`与代码默认值完全一致。现有数值是合成选择，`fixed_factor=1`另标为固定要素单位归一化；`shock_names`属于结构标签。`source_ids`说明机制、观测口径或未来校准资料的出处，`source_role`进一步说明用途。它们不表示文献或公司报告给出了当前同一个数值。

| 字段 | 用途 |
|---|---|
| `code_name`、`symbol` | 代码字段和经济符号的对应 |
| `current_value`、`unit` | 当前设置及月度、实物、最终品或金融单位 |
| `classification`、`current_value_origin` | 区分偏好、技术、成本、时点、约束、初始条件与归一化 |
| `evidence_status` | 当前证据进度；`needs_data`表示还需数据，`project_evidence_available_mapping_pending`表示已有项目事实但尚待模型口径转换 |
| `source_ids`、`source_role` | 可核验来源及其实际支持范围；没有合适来源时保留空列表 |
| `calibration_target`、`notes` | 后续拟匹配的事实或动态特征，以及该参数的识别关系 |
| `supporting_documents` | 当前推导、产业证据和数据接口的位置 |

`derived_quantities`另列由原字段计算的爬坡长度$R$、下游劳动份额$\alpha_n$及规范状态维数。这些不是额外自由参数。`anchor_bonds`属于初始财富分布，也不是由共同折现因子的稳态Euler唯一识别出的参数。

来源分在[理论文献](../../references/library.json)、[产业项目资料](../../references/parameter_sources_20261204.json)和[数据与方法](../../references/data_sources_20261204.json)三份登记中。完整说明见[12基准与稳态](../../docs/12_baseline_and_steady_state.md)、[13产业参数依据](../../docs/13_parameter_evidence.md)和[14月度观测与识别](../../docs/14_data_and_identification_plan.md)。

## 选定参数的顺序

1. **统一时间和数量单位。** 先确定模型LC数量、最终品、劳动和月产能的尺度，以及价格平减口径。年产能、年度几何折旧、会计折旧和月度流量分别转换。
2. **用产业事实约束物理过程与投入。** 按产线登记开工、首次可用、爬坡完成及停缓建；建设和爬坡分开。工程投入与新能力匹配前，先区分固定资产、流动资金、配套项目和支出时点。
3. **构造一致的稳态目标。** 结合下游投入份额、相对价格、真实成本、实际收益和所有者收入，确定可以共同满足预算与资源清算的参考值。正投资稳态用于替换折旧能力，零库存由当前无便利收益的库存条件得到。
4. **再用动态资料区分调整成本和冲击。** 先构造非工资经营成本代理，再识别其持续性与创新幅度；随后按资料条件处理其他过程。偏好、负荷与调整成本需要各自的目标，参数之间作用接近时减少同时估计的范围。

调产成本$\kappa_Q(Q_t-Q_{t-1})^2/2$和采购调整成本$\kappa_C(C_t-C_{t-1})^2/2$在恒定稳态为0。开工成本中的$\chi_JJ_t^2/2$以及$\omega_BJ_tX_t^B$不同：正投资且有在建项目时，它们在稳态仍存在。投资额/新增能力首先约束整体平均开工成本，不能单独确定$\bar p^J$。

## 默认冲击幅度与运行设置

代码中`shock_scales`默认为四项0.01，`shock_persistence`与`shock_names`按相同次序对应。这些数值尚未由LC数据估计。

| 用途 | 实际运行载荷 | 位置 |
|---|---:|---|
| 确定性锚 | 四项0 | `steady_state.py`在求锚时覆盖，不改变已配置参数 |
| 现有局部IRF主算例 | 四项0.001 | [主结果CSV](../../results/local_stochastic/irf_sigma_0p001.csv) |
| 现有局部IRF幅度对照 | 四项0.01 | [对照CSV](../../results/local_stochastic/irf_sigma_0p01.csv) |

这三种设置在账本的`runtime_overrides`分别登记。创新载荷不是内生价格或产量的变化幅度：组合权重使用logit尺度，其他三个入口使用对数尺度；AR水平的无条件标准差还取决于持续系数。12月4日汇报采用基准设定和经营成本的方程传导，以上既有数值文件继续作为内部计算材料保留。
