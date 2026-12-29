# 860　两条期货腿同向时，模型少了多少共同波动

**原 D 的两条期货腿在分支内几乎同幅涨跌，同期共同振幅仍明显偏小。** 在 [#829](829_lc_dispatch_industry_reprice.md) 原 22 月中，真实收盘与结算两腿均为 22/22 同向。每个月按实际自然月共享创新取一个实现，D 的共同成分方差仅为实测收盘的 6.92%、实测结算的 6.52%。同一 D 的价差变化方差分别是实测的 127.62% 和 100.10%。 [双档签收与各窗汇总](validation/lc_evidence_dispatch_industry_curve_move_20261229.json)

## 在同一父节点和后继上核对两腿

按 [#825](825_lc_dispatch_industry_futures.md) 第十个交易日原记录，前月第二、第三交割月代码分别对应当月第一、第二交割月。模型沿 [#819](819_lc_dispatch_v2_calendar_book.md) 与 [#828](828_lc_dispatch_industry_third.md) 读取开仓的 H、J 和同一个后继的 F′、H′。定义两腿重估、共同成分和曲线形状为

~~~text
r1 = log(F′/H)                 r2 = log(H′/J)
共同成分 = (r1+r2)/2            曲线形状 = r2-r1
~~~

市场的实价版在两腿各减同一个月的对数 CPI 变化，曲线形状逐月保持相同。D 原来就是实价。名义敏感性另将已实现的同一 CPI 变化加回两条模型腿，用于和名义市场数值对照。逐个实际模型地址核验，形状都等于原 [#829](829_lc_dispatch_industry_reprice.md) 的同码相对重估。2025 年 5 月仍用 4 月实际报价做前端。2026 年 3 月仍用 512 条物理地址，其余 21 月各 64 条。只有 22 个实际实现，每月在不同统计中的权重相同。

## 分开看条件均值、分支和一次实现

标准差列为对数单位乘 100。实测矩用当月实现各一次，分母为 22。D 单条日历实现的协方差以 [#684](../references/lc_evidence_dispatch_draw_20261228.json) 共享自然月字母精确积分，保留旧树各自的初值。该行相关系数由期望协方差矩阵计算。均值和两个成分的均方根在签收中另列。

|22 月口径|两腿同向|两腿相关|共同成分标准差|形状标准差|
|---|---:|---:|---:|---:|
|实价收盘，两腿各一次|22/22|0.99822|13.671|0.816|
|实价结算，两腿各一次|22/22|0.99787|14.080|0.921|
|D 各月条件均值|6/22|0.99916|0.008|0.005|
|D 同一父节点下后继，月等权|100% 分支同向|0.99915|3.680|0.943|
|D 单条自然月共享实现的期望矩|按原月度分支分布|0.99915|3.595|0.922|

父内分支给出 D 几乎所有共同方差。父间条件均值的共同成分标准差为 0.011，跨月模型条件均值为 0.008。条件均值的相关虽高，其中 16 个月的两腿均值异号。负、正两种分支在取平均时大幅抵消，条件均值的符号与振幅不能代替分支或市场实现。独立抽取各月分支与按自然月共享字母的共同标准差分别为 3.59587 和 3.59543；在本次诊断中，使用共享字母对振幅缺口影响很小。 [双档签收](validation/lc_evidence_dispatch_industry_curve_move_20261229.json)

共同方差的不足在原子窗持续，D 与实际之比为 5.37%–7.98%。形状的比较随子窗变化。到 2025 年 9 月止为实测收盘、结算的 83.60% 和 79.11%，随后九个月为 5.41 和 2.50 倍。全窗名义对照中，共同方差比为 6.96% 和 6.60%，形状比保持原值。报价的两腿高度共变，因此相同数量级的价差变化也可以和严重偏小的单腿振幅并存。 [各窗实价与名义汇总](validation/lc_evidence_dispatch_industry_curve_move_20261229.json)

在 0.01 幅度带下，形状单项在两种标记各有 21 月可找到同月分支。两条合约各自的实价变化要求同一个地址同时满足时，收盘只剩 5 个观测月、结算只剩 3 个。共享自然月字母条件下最多命中仍为 5 和 3。这个检查不附加方向，也不更改原联合评分。结合 [#859](859_lc_dispatch_industry_roll_news.md)，下一步可将共同实价成分和形状分别纳入机制检验。两腿的共同变化本身无法识别需求、矿端或交易冲击。

## 双档复核

原价、两腿配对分支和逐月核对只在授权目录。公开签收保留聚合矩及输入指纹。两档均从签过的日报价、两月合约账和第三月合约账复读，采用同一父与子，逐月结果完全相同。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_curve_move --lab "$lab" --edition A
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_curve_move --lab "$lab" --edition B --publish
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_curve_move
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_industry_curve_move
~~~

[登记与范围](../references/lc_evidence_dispatch_industry_curve_move_20261229.json) · [双档签收](validation/lc_evidence_dispatch_industry_curve_move_20261229.json)
