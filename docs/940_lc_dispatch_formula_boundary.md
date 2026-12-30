# 940　允许工人末期借款触限，直接迭代能否接上

**直接从 937 的给定目标解出发，两例都无法继续下降。** 这是有限期的另一种终端规则，沿用 [422](422_lc_live_worker.md) 和 [655](655_lc_dispatch_warm.md)。只替换末期的金融部门消费目标一行。

$$
\min\{(B'_W-\underline B_W)/Y_*,\;\log(C_F/\widetilde C_F)\}=0.
$$

工人仍可再借时，金融部门消费等于原目标。工人触及下限后，金融部门可以多吸收资源，仍须服从自身预算、抵押和正财富。工人和生产商动态债务余量依然要求严格为正。下游借款的原互补条件也保留。将此规则放回这两棵 D 树，求解残差各行与原版完全一致。

直接迭代分别在 5 步与 2 步后无法继续下降，最大误差约为 0.01055 与 0.02810。固定状态时工人达到下限所需的金融消费调整，相对于原来的小额消费目标很大，直接用对数作线性更新会严重高估水平变化。保留失败树，另按 [941](941_lc_dispatch_formula_warm.md) 的局部方案构造初值。下列前两个命令仅用于独立新输出，重放资料直接使用 941 的复核入口。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_formula_boundary --lab "$lab" --day 2026-01
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_formula_boundary --lab "$lab" --day 2025-10
~~~

[登记](../references/lc_evidence_dispatch_formula_boundary_20261230.json) · [程序](../scripts/lc_evidence/dispatch_formula_boundary.py) · [复核](validation/lc_evidence_dispatch_formula_boundary_20261230.json) · [测试](../tests/test_lc_dispatch_formula_boundary.py)
