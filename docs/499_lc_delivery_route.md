# 499　月前工艺成本与次月实际产量结构

**用成本比衡量时，三个月的锂辉石相对成本与相对产量变化同向。改用每吨成本差后，11 月转为反向。** 12 月 26 日补核的材料只增加了这一个可比较月份。现有资料还不足以确定生产方程中成本传递的方向与强度。

[预先登记](../references/lc_evidence_delivery_route_20261226.json) · [计算](../scripts/lc_evidence/delivery_route.py) · [核验汇总](validation/lc_evidence_delivery_route_20261226.json) · [独立复核](../tests/test_lc_delivery_route.py)

## 月初以前可放进回放的信息

固定 2026 年 7 至 11 月为目标月。对每个月，只在上一个自然月选择统计日相同、两条路线都有正文依据的成本对。两篇公告的保守披露日均须严格早于目标月 1 日。取符合条件的最后两个统计日，要求正好相隔 7 天。条件不齐时记为缺失，保留其余月份的窗口。使用两次锂辉石与锂云母即期成本之比的变化方向，利润字段不进入计算。[第 350 节](350_lc_emp_steel_cost.md)

随后按目标月与上月的海证期货印刷产量水平计算辉石与云母的产量比变化。海证 8 月有该系列的 7 月前值，9 月也有该系列的 8 月前值。7 月的海证公告环比与 6、7 月印刷水平之差不一致，保留这个疑点。7、8 月均缺合格的月前双成本窗口，因此两个月都未评分。比较没有使用通惠吨数补入海证序列。[第 326 节](326_lc_emp_late.md)

所用保守日取保存网页的可见日期、结构化发布时间与修改时间、元标签及网址日期中较晚的一项。它仍是回放用的日期代理。所有被选成本版本的首次可见时点均未证实，登录核对在事后完成。[披露时点核验](validation/lc_evidence_delivery_clock_20261226.json)

## 证据升级实际增加了什么

|资料版本|双侧有正文依据的同日成本对|有成本且有同源产量前值的目标月|反向|同向|任一持平|缺月前成本|
|---|---:|---|---:|---:|---:|---:|
|首版归档|7|9、10 月|0|2|0|3|
|12 月 26 日归档|9|9、10、11 月|0|3|0|2|

两档的成本对总数均为 19，统计日、来源和列示金额相同。归档升级增加的是既有报告的正文依据。筛选后仍有两个无成本输入的目标月。具备成本和同源工艺产量的三个月中，通惠资料中同时具备相邻两月分工艺开工率和产量的月份为零。通惠的完整工艺产量与开工率只延到 7 月，8 月有分工艺开工率但缺同口径分工艺产量。[第 326 节](326_lc_emp_late.md)

三次比较只核对月前相对成本信号对随后工艺产量结构的方向。即期成本缺少采购批次、结算价、领料日期和实际工时，也可能随共同市场变化。数据不足以区分运行强度、产线分母和原料到厂的作用，或约束第 480 节的成本传递。该节的目标样本止于 2026 年 6 月，本节评分发生在其后。[第 435 节](435_lc_live_running_lines.md) · [第 480 节设计](../references/lc_evidence_delivery_book_20261226.json)

## 499b　改用金额差是否影响方向

在完成成本比核对后，另行登记金额差检验。仍使用相同的目标月、两次月前报价及海证产量。令 $R=C_{\text{辉}}/C_{\text{云}}$，$S=C_{\text{辉}}-C_{\text{云}}$，则

$$
\Delta S=C_{\text{云},1}\Delta R+(R_0-1)\Delta C_{\text{云}}.
$$

这里的 0 与 1 表示生产月前两次合格报价。共同的成本水平变化会影响金额差的方向。改用金额差后，9、10 月仍与相对产量同向，11 月反向。分别计入四笔报价末位的半单位舍入误差，三个方向仍可判定。结果保留为事后敏感性核验。

九对双侧正文资料无法用同一固定比例解释。按两条路线各自的成本加利润反推售价，在显示精度内仅一对可能是同一售价。资料未披露完整测算方法，仍不能确认独立成交价或实际采购成本。[补充设定](../references/lc_evidence_delivery_spread_20261226.json) · [金额差复核](../scripts/lc_evidence/delivery_spread.py) · [分类计数](validation/lc_evidence_delivery_spread_20261226.json)

## 核验

A、B 分别读取归档、披露日期及第 326 节已签收的工艺月表，各自重算首版和本版，汇总一致。独立程序再以分工艺单篇资料重建同日成本对，用精确分数直接比较比值，核对两个归档的方向和月份。公开核验仅含月份、计数和指纹。便携测试覆盖严格截止日、周间隔、上月缺失及零方向。

```powershell
$routeStudy = Join-Path $env:USERPROFILE 'Desktop/组会/碳酸锂DSGE论文工作稿'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_route --study "$routeStudy"
python -B -X utf8 -W error -m tests.test_lc_delivery_route --study "$routeStudy"
python -B -X utf8 -W error -m unittest -v tests.test_lc_delivery_route tests.test_lc_delivery_spread
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_spread --study "$routeStudy" --plan "$routeStudy/交付与存量_20261226/工艺成本差稳健性_499_20261226_131906430.md"
```
