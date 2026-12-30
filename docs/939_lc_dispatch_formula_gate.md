# 939　失败地址均在工人末期借款约束

[937](937_lc_dispatch_formula_pilot.md) 的完整端点均有经济不可行地址。逐层检查两套存档。工人持有的次期债券面值减下限，在压力月和普通月的前四层都严格为正，其他严格余量均为正。最后一层每个抵押符号各有下列超限数。两符号核验同一批物理位置，不相加。

|试点|末层位置|超限|最小余量|
|---|---:|---:|---:|
|2026 年 1 月|4,096|48|−0.016414|
|2025 年 10 月|4,096|144|−0.042792|

两个月不作合格均衡比较。原签收保留为拒绝。[940](940_lc_dispatch_formula_boundary.md) 另按既有工人末期触限规则作闭合敏感性，不改变上述判断。评价时首先要求完整的双符号经济签收。两个月均须改善基准材料份额偏差，压力月两种报价至少有实产、厂库绝对误差或两腿共同重估均方误差之一改善，同时两个试点及两种报价的能量分与厂库误差均不得恶化。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_formula_gate --lab "$lab"
~~~

[登记](../references/lc_evidence_dispatch_formula_gate_20261230.json) · [程序](../scripts/lc_evidence/dispatch_formula_gate.py) · [复核](validation/lc_evidence_dispatch_formula_gate_20261230.json) · [测试](../tests/test_lc_dispatch_formula_gate.py)
