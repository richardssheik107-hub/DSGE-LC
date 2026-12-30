# 951　分开中间加工和最终组装后，两个试点能否完成清算

**两棵有限期随机树都能在原 D 终端下清算。** 没有更改工人的借款边界，也没有采用 [941](941_lc_dispatch_formula_warm.md) 的新终端规则。市场表现单独核验。

按 [946](946_lc_dispatch_nest_screen.md) 固定每月第 0 对，以 [875 的原报价开端](875_lc_dispatch_industry_opening_clock.md) 及已存 D 控制为初值。原 D 端点逐项回退。两地直接走到完整新端点，各 5 次全步牛顿更新，不需要中间步或补样。两份政策从 A 档求出，在新进程从 B 档重建原始状态、按两种抵押符号回读政策，独立求出物料、加工与组装劳动、合同边际和收支，逐行核对原始与缩放条件。两份档案共享政策，验证次数不增加经济样本。

|月份|每对压缩末层节点|含正负抵押复核的边|整树误差峰值|求解累计秒数|
|---|---:|---:|---:|---:|
|2026 年 1 月|4,096|18,720|3.59×10⁻¹⁴|45.67|
|2025 年 10 月|4,096|18,720|3.56×10⁻¹⁴|45.65|

[独立验算](../scripts/lc_evidence/dispatch_nest_audit.py)沿用 937 的双边核算流程，按分工生产重新推导收入、工资、边际投入和固定要素租金。合同边际在原端点按用途分列，在新端点等于机动料边际价。名义账与实物账只有一笔工资支出。所有复核和保证金条件通过。这里的“通过”限于两个开端、原四次转移及原末期，未要求下一次滚动还接得上，更未完成参数识别。

## 复算

完整运行需要授权的原始口径、875 的两档政策和 946 的方向文件。已保存的端点目录保留原样。复核既有结果只执行最后一行。若要从头重建两棵树，先在独立副本保留上游档案，并给本次端点使用新目录。

~~~powershell
foreach ($d in '2026-01','2025-10') {
    foreach ($act in 'run','verify') {
        python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_nest_pilot --lab "$lab" --day $d --lane 0 --action $act
    }
}
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_nest_pilot --lab "$lab"
~~~

无参方式可验证公开签名。求解时间为单树用时，不含建档和独立复算，两树并行。

[登记](../references/lc_evidence_dispatch_nest_pilot_20261230.json) · [程序](../scripts/lc_evidence/dispatch_nest_pilot.py) · [复核](validation/lc_evidence_dispatch_nest_pilot_20261230.json) · [测试](../tests/test_lc_dispatch_nest_pilot.py)
