# 45　谁决定生产，订单何时兑现，厂里的货归谁

2026 年 12 月 20 日 · 基线 `d5627e00a42ec950127dd10c274ef151c8ac2c48` · [上次候选机制](44_lc_operations_20261220.md) · [正式 E01 至 E40](06_equation_chain.md)

本轮新增企业合同、发运及权属核对，使用现有市场序列、公开调查月报和冻结的 R7 候选历史做条件检验。**同一家工厂的总产量增长和自产业务增长可能相差很大。客户签约、工厂开工、采购入库和实际领用也可以跨月。** 用同月行业总产量和厂内实物存量直接检验一家自主生产商的最优行为，会混入其他主体的决定。

## 一　可用于模型检验的新证据

|研究问题|可以核实的事实|对下一步实验的约束|
|---|---|---|
|谁在决策|[吉锐受托加工](45a_lc_production_owner.md)中，2022 年电池级碳酸锂增量的 94.70% 来自客户委托。受托方仍负有补料责任。|是否有订单、由谁开工、原料与成品归谁必须分别记录。加工商承担回收率风险，货主可能承担主要商品价格风险。|
|全国总量能不能代表自主生产|[产量归属检验](45e_lc_owner_mix.md)中，允许事后任选每月客户指令份额，仍至少有一个月要达到 10.99% 才能抹去同期正号。|这是待核验的必要条件。单厂增量贡献和全国月产量占比的分母不同，不能相互替代。单改数量无法同时复现 R7 的同期比值和波动。|
|长单何时影响实际投入|[裕能的六笔固定价合同](45c_lc_order_timing.md)合计 9,500 吨。两年同类入库 8,511 吨，含 2021 年的 2,040.70 吨。[入库时间区间](45g_lc_receipt_bounds.md)对价格口径敏感。|保留签约、定价、发货、收货和投料各自的月份。以月度采购执行单识别短期承诺，年度金额不能直接映射。|
|公开信息能提前说明什么|[35 份报告](45d_lc_order_language.md)中共同可比的 8 至 12 份，订单描述较强时同刊碳酸锂排产和随后初报较高。弱组都在冬季，发表后的价格差随分类变号。|同刊信息可辅助跟踪生产。尚无可靠的订单独立带动价格的证据。报告里的企业活动可能发生在公布前。|
|有货能否另售|[东拓的交付压力](45b_lc_inventory_title.md)中，按原排期优先交付、无额外替代货时，11 月末虽有 15.5 吨推算自产结余，可另售上界仍为零。|这个样本在主要市场窗口之后，用来核对合同机制。它既不能证明实际锁货，也不能估计全国可售量。|
|厂内库存能否直接代入|[库存分账](45f_lc_stock_partition.md)和[春节日期检验](45h_lc_stock_calendar_guard.md)发现，短期假设最难解释 2024 年 2 月。给备货两个月即可有不同的可行归属。|需要交期、货龄和实际发运来区分机动、已安排履约和客户货。不能用新调查口径追溯改写历史。|

## 二　对模型变量的具体处理

1. **生产和加工。** 由工厂核对实物负荷与产能，由货主核对商品销售和价格风险。买方下单与工厂自产可同时发生，客户委托与卖方委外取决于站在哪一方。委外一吨如果已经在加工厂计产，行业合计不得再加。一旦将加工费写入结构式，必须同时进入付款方和收款方预算，真实耗材才扣除总资源。
2. **承诺和用量。** 现行 $C_t$ 按下一期价格支付并在下一期投入。月度执行量、固定价格长单、锁量浮价框架应分表。未来检验至少需要“期初未执行量＋新增确认－实际履约－撤改＝期末未执行量”与实物收发存两本账。现有披露不能确定当月每笔到货投产了多少。不得用金额除以同月现货价倒推出真实订单量。
3. **库存和收益。** $I_t$ 在 E19、E24 中具有跨期收益和卖出选择。没有权利处置的客户货不能自动获得这项收益。已承诺但仍在卖方账上的实物，可能只节省履约成本。若要拆分两者，所有权转移、风险暴露、结算时点和后继状态须同步修改并重解。此次只检查观测限制，正式模型、合成参数和七阶政策保持原样。

下一步最有价值的匹配键是同一工厂、同一批号、货主、品级、下单与承诺交期、价格确定日、实际出入库、下游领用。优先核查 2024 年 1 至 3 月连续记录和正常月份的对照，尤其要有冬季以外明确的弱订单。保留全部原始样本。当前还不能把价量方向差异归因于代工，也没有据此开展真实结构参数估计。

## 三　复核和资料边界

公开复核读取已登记的来源和汇总。用原件重算时需有本机授权资料，企业原件及价格档案只留本地。所有程序使用仓库根作为当前目录。以新目录执行完整复核，输入或代码不一致先核对哈希。企业和日历的附加命令在 45a、45b、45c、45h 各页。

```powershell
python -B -X utf8 -W error -m unittest tests.test_lc_ownership tests.test_lc_inventory_title tests.test_lc_order_timing tests.test_lc_production_owner tests.test_lc_stock_calendar_guard -q
python -B -X utf8 -m scripts.lc_evidence.owner_mix
python -B -X utf8 -m scripts.lc_evidence.stock_partition
python -B -X utf8 -m scripts.lc_evidence.order_language
python -B -X utf8 -m scripts.lc_evidence.order_match
python -B -X utf8 -m scripts.lc_evidence.receipt_bounds
$base=Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$out=Join-Path $base '复核45_新目录'
python -B -X utf8 -m scripts.lc_evidence.owner_mix --base "$base" --out "$out/生产口径约束"
python -B -X utf8 -m scripts.lc_evidence.stock_partition --base "$base" --out "$out/存货流量"
python -B -X utf8 -m scripts.lc_evidence.order_language --base "$base" --out "$out/订单描述"
python -B -X utf8 -m scripts.lc_evidence.order_match --folder "$out/订单描述" --out "$out/同刊匹配"
python -B -X utf8 -m scripts.lc_evidence.receipt_bounds --base "$base" --out "$out/长单入库界限"
python -B -X utf8 -m scripts.lc_evidence.ownership_review --out "$out/复核图表"
```

[共同测试](../tests/test_lc_ownership.py)包括代工份额单月峰值的穷举小例、三时点下界、交货与仓储限制、报表日期、入库线性规划和弱订单日期重叠。初筛图册呈现 45a 至 45f 的主要信息，补充的共同样本、金额口径和调查日限制以 45d、45g、45h 的明细为准。
