# 828　同一对合约到了下个月，原持仓能否支持它们的定价

[定价与否决标准](../references/lc_evidence_dispatch_industry_third_20261229.json) · [单节点核算](../scripts/lc_evidence/dispatch_industry_third.py) · [完整重放](../scripts/lc_evidence/dispatch_industry_issue.py) · [双档结果](validation/lc_evidence_dispatch_industry_third_20261229.json)

**在原有限期树上，继续允许第三个月合约以零仓位报价，生产商、下游和金融方均没有通过换月提高当期边际价值的方向。** 这个检验保留原分配、原总仓位上限和每期末一次结算的假设。它检验了已知分配的边际条件，没有估计市场成交偏好，也没有证明长期滚动成立。

沿用 [819](819_lc_dispatch_v2_calendar_book.md) 的记号，$F,H,J$ 分别对应未来第一、第二、第三个月的合约。持有一期后先结清，再决定新仓位。当期 $J$ 的退出价是后继的 $H'$，$H$ 的退出价是 $F'$。原第 3 层只有 $F$，第 2 层有 $F,H$，故只在第 0、1 层核定第三份报价。每个后继按自己的金融方核给出 $H'$，随后才在当前节点计算

$$
J=E[M_F H']/E[M_F],\qquad H=E[M_F F']/E[M_F].
$$

逐个参与者按自己的消费变化恢复贴现核，计算三个退出价格的贴现估值减当前报价，得 $d_1,d_2,d_3$。总绝对仓位上限为 $L$。比较原仓位 $(h,0,0)$ 与三个坐标轴的正负六个顶点。最大一阶增益为 $L\max_k|d_k|-h d_1$，同时检查除以 $L$ 后的值。原报价、持仓、预算、加仓支付、抵押余量逐边核对。

|开仓层|含两根符号的节点|展开的支付边|超差节点|生产商近月相对第三月优势下界|下游下界|
|---|---:|---:|---:|---:|---:|
|0|352|5,632|0|0.00105682|0.00022612|
|1|2,816|45,056|0|0.00117096|0.00022203|

优势为 $|d_1|-|d_3|$。两层金融方都在仓位内部，最小抵押余量 0.19307。最大归一化一阶增益低于 8.0e−15，预算误差低于 2.6e−14，原容差 1e−8。双根符号只用于验算。折叠八支和展开十六支按概率对齐，复核价格和分解的代数门槛 1e−10。未对历史观测调仓、训练或重解原树。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_issue --lab $lab --edition A
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_issue --lab $lab --edition B --publish
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_issue
~~~
