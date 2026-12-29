# 907　能否只调中间一期融资来修复高库存开端的债券条件

**不能，前提是保留根债价、根消费和各支孙层消费。** 在 [722 的高库存第 4 对](722_lc_dispatch_rolling.md)上，即使允许各支中间消费和债价自由改变，放开继承财富、支付与预算约束，债券条件 E35 仍然冲突。固定根债价时，至少一项根或孙层消费的绝对对数改变量须超过 **0.000105865**。这个下界只适用于本例，不能排除根债价和两端消费共同调整后的均衡。

[事后登记](../references/lc_evidence_dispatch_hours_bond_bridge_20261230.json) · [聚合结果](validation/lc_evidence_dispatch_hours_bond_bridge_20261230.json) · [程序](../scripts/lc_evidence/dispatch_hours_bond_bridge.py) · [测试](../tests/test_lc_dispatch_hours_bond_bridge.py)

## 同一开端的两次转移

以[原六期树](655_lc_dispatch_warm.md)的前两次转移作阳性对照。第二组保留同一原父，读取[已验收的八支续期结果](722_lc_dispatch_rolling.md)的第一层控制及各自的下一层控制。两组都从父节点开始，只用父、子、孙三层。按原控制逐次恢复继承状态，保留原概率和抵押开端 9、8，逐层展开 16 支并和 8 个实物代表核对。A、B 两档与两种抵押符号结果一致，没有新增树或求根。

与 [782 的继承报价检验](782_lc_dispatch_inherited_price.md)相比，此处不要求中间一期维持原消费或原债价。即使后继接收的债券、持仓和报价等状态可以任意改动，只要不改变两端消费和根债价，仍须满足下文的不等式。与 [865](865_lc_dispatch_industry_parent_step.md)、[880](880_lc_dispatch_industry_parent_remainder.md)、[882](882_lc_dispatch_industry_child_transport.md) 的局部或指定方向检验相比，这里不限制中间控制沿某个方向移动。没有把未知的实际财富调整当成可行解。

## 消去中间消费

四方依次为工人 $W$、生产商 $I$、下游 $D$、金融部门 $F$。原参数 $\beta=0.99$，$\gamma=(1,2,2,2)$。记 $q$ 为根债价，$q'_j$ 为分支 $j$ 的中间债价，$p_j=1/16$。按模型债券行 6–9（从零计）定义

$$
r_{ij}=\beta (C_i/C'_{ij})^{\gamma_i},\qquad
s_{ij}=\beta E_j[(C'_{ij}/C''_i)^{\gamma_i}],\qquad
A_{ij}=r_{ij}s_{ij}=\beta^2 E_j[(C_i/C''_i)^{\gamma_i}].
$$

$A_{ij}$ 只依赖端点。原始和缩放容差均为 $10^{-8}$，取 $\epsilon=10^{-8}\min(1,\beta)$。对 $W,I,F$，两层 E35 要求

$$
\left|q-\sum_j p_jr_{ij}\right|\le\epsilon,\qquad
|q'_j-s_{ij}|\le\epsilon.
$$

下游借款可能触及下界。原缩放行是借款余量除以基准产出与债价缺口除以 $\beta$ 的较小值。较小值至少为 $-10^{-8}$，所以两层均保留**贴现质量上界**，即 $\sum p_jr_{Dj}\le q+\epsilon$ 和 $s_{Dj}\le q'_j+\epsilon$。即使原存档下游均松弛，候选也允许换面。

令 $b=q+\epsilon$。各项为正意味着 $r_{ij}\le b/p_j$，因此

$$
q'_j+\epsilon\ \ge\ s_{ij}\ \ge\ p_jA_{ij}/b,\qquad
L=\min_j\max_i(p_j A_{ij}/b)>2\epsilon .
$$

这里用原 16 支求 $L$，不将抵押双支的概率合并。令 $T_i=\sum_j p_j A_{ij}/(q'_j+\epsilon)$，所有部门都有 $T_i\le b$。对 $W,I,F$，由 $s_{ij}\ge q'_j-\epsilon$ 还得

$$
T_i\ge a=(1-2\epsilon/L)(q-\epsilon)>0 .
$$

## 为什么单看两方会漏掉矛盾

记 $R_{ij}=A_{ij}/A_{Wj}$。按 $p_jA_{Wj}/(q'_j+\epsilon)$ 归一成同一组权重，$R_{ij}$ 的加权均值就是 $T_i/T_W$。因此 $I,F$ 两列均值须同时在 $[a/b,b/a]$ 内，$D$ 只须不高于 $b/a$。这些权重用来检查存在性，不代表模型中的物理概率。

|核对项|原六期对照|接回续期控制|
|---|---:|---:|
|父、子 E35 原始峰|1.71e−14|0.01597854|
|父、子 E35 缩放峰|1.73e−14|0.01613994|
|仅子 E35 两口径峰|1.60e−14 以下|1.04e−14 以下|
|允许的比率上偏 $b/a-1$|3.36938e−7|3.36942e−7|
|单个有序比率排除数|0 / 9|0 / 9|
|共同权重必要条件|未排除|排除|

只拿一个部门与另一个无债限部门比较，没有一组能独自排除。续期组的共同权重检验却找到严格分离。将所得两项系数事后取整后，每个分支仍满足

$$
0.21(a/b-R_{Fj})+0.79(R_{Dj}-b/a)>0.000648840.
$$

左侧对任何一组共同权重取均值必须非正，矛盾。这个简式只用金融部门下界和下游上界，均以工人为分母。系数是证明不相容的一组权重，不能解释为经济份额。原对照另有可核验的共同权重，未因同一放宽条件被误排。

## 端点至少要动多少

若根和孙层各项消费的变化倍数都在 $[1/z,z]$，$z\ge1$，固定根债价，保守地用 $L/z^4$ 重算 $a$。由各方的 $\gamma$，上式中的 $R_F$ 最多升至 $z^6R_F$，$R_D$ 最多降至 $R_D/z^6$。代入最不利组合后若仍严格为正，该范围内的全部端点都被排除。程序对这个单调界在 $[1,2]$ 二分 45 次，取仍严格排除的一侧，利用 $1-1/z\le\log z$ 向下取到 $10^{-9}$。所得下界只需一项端点消费越过，不能直接当作总消费、现货或升贴水的误差。

## 计算和边界

原式双口径、两级消费消元和抵押缩并的独立核对误差均低于 $5\times10^{-16}$。分离证明以存档双精度消费和参数的精确有理数值计算。小型浮点方程只提议权重，最终逐支不等式及位移下界均用分数验证。没有对未知真实消费、参数误差或重解后的新端点给出置信区间。

私有登记在原父失败已知后、此次消元计算前完成。短证书在发现分离后另作化简，公开模块为事后整理。无参只核公开结果、上游收据与源码指纹。完整复算需要已签的原六期控制、八支续期档和本项私有回执。首次生成公开汇总可在完整复算命令后加 `--publish`，逐支数值与权重保留在本地。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_hours_bond_bridge
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_hours_bond_bridge
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_hours_bond_bridge --lab "$lab"
~~~
