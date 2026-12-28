# 627–628、634–635　六期条件均衡与高库存开端续期

[市场联合检验](625_lc_dispatch.md) · [实际物量约束](633_lc_dispatch_quantity.md) · [六期结果](validation/lc_evidence_dispatch_six_20261228.json) · [开工分解](validation/lc_evidence_dispatch_activation_20261228.json) · [共同权重](validation/lc_evidence_dispatch_row_support_20261228.json)

**六期树可以求解，但现有决策尚不具备已验证的等长滚动一致性。** 在期初库存覆盖最高的那个起点，基准和联合方案都能将 8 棵后继树逐棵求解到原容差内。把这些决策接回冻结的开端，两个方案的当期最优条件均超差。进一步将分支权重放宽到任意共同概率，三个工艺的开工条件仍无法同时满足。

## 对照范围

[第 627 项](../references/lc_evidence_dispatch_six_20261227.json)固定 i1_near、起始冲击第 0 对、与五期相同的七个目标月。先算最高与最低期初厂库覆盖，再按时间检查其余五个，分别对基准 identity 和延提加机动接收成本 both 重新求解。两臂使用各自可售库存的初始化。每棵六期树的每个抵押符号展开核验 599,184 条动态边，另查终端、状态、账户、约束和持仓。A、B 为同样本两份归档。

先将原来续期失败的五期根与八棵通过的五期后继树组合为初值，再共同修正六期树。14 对全过，求解器末次原始与缩放峰值不高于 $3.40\times10^{-13}$。相同起点下，两个方案在五、六期各有 7/7 个目标月的分支库存对数环比条件均值为负。现货、产量、库存的对数环比和当期 $\log(F/P)$ 水平四项均值都没有改变方向。这个范围限第 0 对，不能替代 22 月、全部起始冲击的市场评分。

[第 628 项](../references/lc_evidence_dispatch_roll_six_20261227.json)仅检查上述最高覆盖开端。先冻结刚解出的六期首期决策和由它产生的新状态，在八个后继各自求新的六期树。两臂 16/16 通过，最大末残差约 $2.15\times10^{-11}$。16 棵树的首期控制均发生变化。回代到原开端后，两个抵押符号各自都未通过。其他六个起点没有接受这次六期滚动检验。

## 同一高库存开端

每个深度各自固定当时的首期决定，先检查原树，再仅替换其后继决策。下表是两符号 32 行中最大的绝对残差，前后深度的首期决策允许不同。原始和缩放门槛均为 $10^{-8}$。

|方案与尺度|四期|五期|六期|
|---|---:|---:|---:|
|基准，原始|0.027573|0.020753|0.015647|
|联合，原始|0.027683|0.021056|0.016165|
|基准，缩放|0.089185|0.071747|0.053586|
|联合，缩放|0.092995|0.072262|0.053186|

[第 634 项](../references/lc_evidence_dispatch_activation_20261228.json)另对第 0 对的四、五期各 14 个对照及六期 2 个对照逐式复算。30 个对照有重叠。未缩放的峰值均来自生产者债券 Euler 条件（零基行 7），缩放后峰值均来自盐湖卤水开工边际条件（行 23）。两者同属冻结起点的跨期决策偏差。行 23 的排序本身不能识别盐湖产线是否触及上限。

令 $M$ 为生产者随机贴现因子，$G_j=\chi(a'_j-a_j)/K'$ 为下期路线 $j$ 的边际开工调整项。对锂辉石、锂云母、盐湖卤水三条路线（行 21 至 23），分别回算含当期产能租的开工条件，再取更新后减更新前的差。以两次均值的中点加横线，有

$$
\Delta r_j=-\overline{E[G_j]}\,\Delta E[M]
            -\overline{E[M]}\,\Delta E[G_j]
            -\Delta\operatorname{Cov}(M,G_j).
$$

在每一条路线、每一个已查对照中，第二项绝对值都最大。比较的对象是各自方程内的三项，不能据此比较工艺对市场波动的因果贡献。

## 为什么整体偏差下降，库存条件却可能变差

高库存联合方案的未投影库存边际条件按[第 622 项](../scripts/lc_evidence/dispatch_renewal.py)分解。起点可售库存为正，更新前后都在库存互补式的边际价值一侧。下表是同深度内换入新后继造成的变化。

|期限|贴现均值项|未来边际收益均值项|协方差项|净变化|
|---|---:|---:|---:|---:|
|五期|−0.007346|+0.006531|+0.000276|−0.000539|
|六期|−0.005577|+0.002859|+0.000146|−0.002572|

三项绝对值都下降，但未来收益项降得更快。五期的正负项接近抵消，六期抵消减弱，净偏差绝对值约为原来的 4.77 倍。基准的同一项从 +0.001845 变到 −0.001145。两组六期的报价投影误差变化中，未来现货均值移动均大于其余投影变化。仅据总峰值的下降不能判断长期政策已收敛。

## 换一组共同权重能否补救

[第 635 项](../references/lc_evidence_dispatch_row_support_20261228.json)只在固定原根及重解后继上检验必要条件。生产者债券行和三条开工行都对条件概率呈仿射关系。逐列除以 1 和相应缩放除数中较小者，再求所有非负、合计为一的共用权重下，四项最大绝对残差的下界和上界。用有理数复核提交的双精度矩阵、可行组合与分离方向。原树的等概率结果用作正对照，未将新权重放入求解器。

- 四条方程分别考察，每一条在 30 个对照上均能单独落入容差。同一个对照里，各行需要的权重可能不同。
- 三个开工条件同时要求成立，30 个对照全部排除。六期高覆盖基准和联合方案的最小最大残差分别约为 0.002726、0.003475。加入生产者债券行后分别约为 0.004009、0.004261。没有待定对照。

这排除了固定现有决策、单纯重新加权的修补办法。它没有检验改变概率并重求均衡，也没有否定长期解存在。下一步优先检查终端的产线活动、生产者财富和库存边际价值如何向前传递。暂不选定主模型或进入参数估计。

## 复验

从仓库根目录执行。公开复核检查合成例、源码指纹、计数和固定摘要，不重建私人数据。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
python -B -X utf8 -W error -m unittest discover -s tests -p 'test_lc_dispatch_*.py'
foreach ($m in 'six_release','activation','row_support') {
  python -B -X utf8 -W error -m "scripts.lc_evidence.dispatch_$m"
  if ($LASTEXITCODE) { throw $m }
}
python -B -X utf8 scripts/check_repository.py
~~~

[授权基础档](Dispatch_verification_20261227.md)须包含 #607、613、618、619、622、625、617 的签收、树和评分输入。以下第一条 Python 命令只打印 64 条命令。带 --execute 的命令在已有档案上重验，缺产物时会计算补写。需要从头重算时，在单独目录准备完整上游资料并令变量 `root` 指向它，不复制 #627–630 的产物。#629–630 的物量检查独立列在命令序列末尾。

~~~powershell
$study=Join-Path $HOME 'Desktop/组会/碳酸锂DSGE论文工作稿'
$base=Join-Path $study '交付与存量_20261226'
$root=Join-Path $study '交付与货权_20261227'
python -B -X utf8 -m scripts.lc_evidence.dispatch_six_replay --base "$base" --root "$root"
python -B -X utf8 -m scripts.lc_evidence.dispatch_six_replay --base "$base" --root "$root" --execute
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_six_release --base "$base" --private "$root"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_activation --base "$base" --root "$root" --out "$root/activation634.json"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_row_support --base "$base" --private "$root"
~~~

计算使用六个单线程数值工作进程。每棵树第一次消元在七层合计抽检 12 个块，逐位对照原始计算。14 棵起点树共接受 43 个全步，16 棵后继树共接受 98 步，其中 66 个全步、32 个缩步。最终按原始条件独立复核全树。数值进程数量与研究分工人数分开计数。
