# 770　买方不留原料是否仍是最优选择

[检查规则](../references/lc_evidence_dispatch_buffer_branch_20261229.json) · [完整汇总](validation/lc_evidence_dispatch_buffer_branch_20261229.json) · [原有两层核对](753_lc_dispatch_buyer_carry.md) · [接货与投入](769_lc_dispatch_receiving_budget.md)

在原 D 的 176 棵树中，有 26 棵出现过下游愿意提前买一小笔原料的情况。**只查目标月会漏掉全部 366 个有严格正收益的节点。** 这些机会中有 12 个出现在目标之前，354 个在目标之后。这里保持原来所有主体的决策和价格，逐个检查增加储备选择后，原来全程不留机动原料的方案能否满足新增的一阶条件。

|相对目标月的位置|动态节点|参照费用及损耗下有利可图|
|---|---:|---:|
|目标前|240|12|
|目标月|1,856|0|
|目标后|100,864|354|
|总计|102,960|366|

每棵树四次动态决策，节点数依次为 1、8、64、512。每个父节点有 16 个等概率后继，抵押两符号共享同一组实物量，核对后可缩并为 8 个。每棵树另有 4,096 个叶端，提供最后一次决策所需的前瞻价格与消费。它们没有再被当作能往后选择一期的动态节点。节点计数没有按经济概率加权。

## 核算方法

在当期投入和实际合同提货不变时，买方多买一单位，下一期在每种情况下按存续数少买。令 $\pi=P+k_f[f-f^*]_+$ 为含边际接货费的价格。用原下游消费计算 $M_D=\beta(c_D/c'_D)^{\gamma_D}$。新增库存从零起步的边际成本净额为

$$
g=\pi+\ell-aE[M_D\pi'] .
$$

原机动接货和当期消费均为正，局部购买由当期消费让渡，不增加借款。于是 $g<0$ 表明零库存违反这条必要条件。用原厂库参数 $a=0.99$、$\ell=0.02$ 作参照，不能当作下游费率的实测值。无损且免费的对照在全部 176 棵树中都出现严格负值，共 37,568 处。两个设定均按原始值及除以现货价的相对值检查 $10^{-8}$ 阈值。累计负号、原值越过阈值和相对值越过阈值三种计数在这里相同。

原费用下，目标前的 12 处均为紧邻目标的上一层，涉及 2024 年 10 月、2025 年 1 月与 2026 年 4 月三个目标月。其余动态层的不等式满足仅表明该处没有这种一阶获利机会。它不能证明实际下游没有其他库存、零解唯一或新增选择后所有预算和资产条件都成立。

## 复核

双档逐层核对原消费、价格、机动投入与 8/16 支估值，保留全部叶端。753 的父层与目标层计算独立重现。再以 764、768 的生产及消费签收面板重算同两层，确认不能去掉机动接货的边际费用。授权资料只保留在本地。

~~~powershell
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_buffer_branch
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer_branch
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer_branch --study "$study" --lab "$lab" --edition A --pilot
foreach ($e in 'A','B') {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer_branch --study "$study" --lab "$lab" --edition $e
}
~~~
