# 636–640、645、647–649　高库存起点的借款边界与随机均衡

[六期续期检查](635_lc_dispatch_renewal.md) · [八对原始结果](validation/lc_evidence_dispatch_high_20261228.json) · [逐层重建](validation/lc_evidence_dispatch_census_20261228.json) · [预算分解](validation/lc_evidence_dispatch_worker_bridge_20261228.json)

**同一个高库存起点，原六期树的八对开端冲击中有六对通过。** 另外两对的方程残差很小，但部分末期分支要求工人借款超过模型上限。保留两对失败结果，不对六对通过项单独取平均，也不据此为这个月份重新评分。

## 失败发生在哪一层

[第 636 项](../references/lc_evidence_dispatch_high_20261228.json)固定 #627 中期初厂库覆盖最高的同一开端，只考察联合交货方案 `both`、规则 `i1_near`。沿用已经签收的第 0 对，对其余七对分别从对应五期树出发，求解六期树。用另一份同样本归档 B 和两个开端抵押符号复核。两版归档不增加样本数。六对通过项的原始与缩放残差峰值为 $4.41\times10^{-14}$，验收上限为 $10^{-8}$。

[第 637 项](../references/lc_evidence_dispatch_violation_20261228.json)从开端逐层重建完整的 16 个后继，核对八个约化后继以及被归并的抵押符号。在每个开端符号下，六层共检查 599,184 条动态转移。最后一层有 262,144 个储存位置，每个位置再核对两种后继抵押符号。表中最后一列同时计入两种开端符号和每个末期位置的两个后继符号。

|开端配对，编号从 0 起|原始与缩放残差峰值|最低工人债券余量|单个开端符号的越界位置|两开端符号合计的末期越界转移|
|---|---:|---:|---:|---:|
|4|4.19 × 10⁻¹⁴|−0.013850|254 / 262,144|1,016 / 1,048,576|
|5|3.98 × 10⁻¹⁴|−0.014855|285 / 262,144|1,140 / 1,048,576|

两对各自的两种开端符号给出相同的越界位置。唯一未通过的是第六层的工人期末债券面值下限，余量为期末面值减去下限。该计数不能用来估算现实中的违约率。

## 为什么到末期才碰到边界

[工人预算分解](../references/lc_evidence_dispatch_worker_bridge_20261228.json)只取上述 254、285 个越界位置，不重复计入抵押符号。在原六期树内，按相同其他开端冲击、相同后续历史，与负需求开端的已验收位置配对。第 6、7 对原来就通过，不纳入失败样本。工人期初债券相同。沿每条历史按债券价格和持有量的中点恒等分解，再按位置平均。

|正需求开端减负需求开端|期末债券面值差|进入末期的继承项|末期劳动收入减消费项|末期债券价格项|
|---|---:|---:|---:|---:|
|4 减 0|−0.141800|−0.137610|−0.003384|−0.000807|
|5 减 1|−0.141793|−0.137572|−0.003411|−0.000810|

继承项分别占面值差的 97.04% 和 97.02%。在这些位置，早先各期收入、支出和债券价格变化的累计差异，已经使正需求开端候选的工人更接近借款上限。这里的 0.142 是两种开端之间的差额，表一的 0.014 才是原候选越过下限的量级。两者都是模型面值。这个核算包含未通过的候选，不能解释为需求冲击的均衡因果效应。

## 统一改变末期条件会怎样

[第 638 项](../references/lc_evidence_dispatch_terminal_20261228.json)单独使用原有 #422 末期规则。在全部末期节点，将金融部门消费目标一行换成

$$
\min\left\{\frac{B'_{W}-\underline B_W}{Q_*},\;\log\frac{c_F}{c_F^*}\right\}=0.
$$

$Q_*$ 为锚点产量，$c_F^*$ 为原金融部门消费目标。工人未触及下限时仍要求金融部门达到原目标。触及时允许后者吸收更多，仍须核对预算、债券清算及其他约束。此次只改变末期封闭规则，动态层的工人借款余量仍须严格为正。没有据此加入动态期借款乘子。

[第 645 项](../references/lc_evidence_dispatch_uniform_20261228.json)对原来通过的 0、1、2、3、6、7 对按统一末期规则重新检查两种开端符号、全部转移和各项约束。[六对均通过](validation/lc_evidence_dispatch_uniform_interior_20261228.json)，末期触及下限的节点为零，原决策无需替换。

第 4 对从原候选开始整树重解。截至北京时间 07:49，第 4 对尚未完成独立双版复验。第 5 对在 07:40 新求解启动截止前仍在队列中，本批次没有开始该对的整树重解。两者均不能算作新规则下的已验收解，未形成八对合并分布。

## 局部检验揭示了什么

[第 647 项](validation/lc_evidence_dispatch_boundary_blocks_20261228.json)从两组原失败位置找回最近一期、两期的所有不同祖先，固定进入该层的状态，纳入每个祖先的全部约化后继。每组同一深度共用步长，保持原有消元、评价函数、18 次迭代、最多 10 次折半与 $10^{-10}$ 内部目标。每次均核对原始和缩放残差、状态转移和工人余量。

- 完全固定进入末期的状态时，254 和 285 个末期位置分别在 6 步后降到 $2.49\times10^{-14}$、$2.26\times10^{-14}$。
- 允许前一期同时调整，直接沿用原候选的首次整步会把最大缩放残差推到 15.85、22.15，峰值落在金融部门债券 Euler 条件。折半后两组最终都因找不到可接受的步长停止，最大残差回到末期投影行。再向前一层，两组都用满 18 次迭代。

[第 648 项](validation/lc_evidence_dispatch_boundary_seed_20261228.json)和[第 649 项](validation/lc_evidence_dispatch_boundary_depth_20261228.json)保持各组入口相同。先在原继承状态上统一求出每个末期节点的控制作为初值，包括没有越界的同胞。再把前面各期与末期控制联立重解，重新生成中间状态。没有修改原树或把局部解接回原树。

|开端配对|纳入动态期数|入口数|末期位置数|原值起算末残差|先求末期再联立的末残差|
|---|---:|---:|---:|---:|---:|
|4|1|96|768|0.008845|2.13 × 10⁻¹³|
|5|1|111|888|0.009509|1.88 × 10⁻¹³|
|4|2|33|2,112|0.008708|2.06 × 10⁻¹³|
|5|2|41|2,624|0.009358|1.36 × 10⁻¹³|

只改末期、冻结原先的动态决策，金融部门债券最优条件的缩放残差分别为 0.46788 和 0.47001。四组都需要联立重解，均用 5 个整步达到内部目标，动态期工人余量大于 0.060。两期组在**初始化完成时**，原来 254 和 285 个位置都恰好触及下限，未新增其他位置。联立解只核对了绑定数量，不能凭数量相同推断位置相同。

这些局部结果说明原候选对求解初值敏感。检验只使用每对的一个已存开端符号，只覆盖选定祖先，未核验完整六期树的所有不等式和另一开端符号。下一轮可将同样的初始化应用到整棵树所有末期节点，再核验两开端符号和完整后继。即便由此解出六期树，还要单独检查[滚动时的生产决策](635_lc_dispatch_renewal.md)。

## 如何复核

以下在仓库根目录运行。公开模式核验源码指纹、回执、计数和预算恒等式。公开回执不含商业逐期数据、树文件、触发地址或可替代私档复算的数值输入。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS="1"
python -B -X utf8 -W error -m unittest discover -s tests -p 'test_lc_dispatch_*.py'
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_terminal_release --baseline
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_uniform_release --interior-only
foreach ($name in 'worker_bridge','boundary_blocks','boundary_seed','boundary_depth') {
    python -B -X utf8 -W error -m "scripts.lc_evidence.dispatch_$name"
    if ($LASTEXITCODE) { throw $name }
}
~~~

授权复核须准备同一资料目录下的两份市场归档、[原实验目录](Dispatch_verification_20261227.md)及 #571、#607、#613、#617、#625、#627 的已签收产物，含 `depth_review.json` 和 `runs627/both/rank0`。保留原始目录与版本。双版是同样本复验。以下第一条 Python 命令预览队列，追加 `--execute` 在授权工作副本上执行原版 A 求解与 B 复核，逐一读取已完成的结果，并检查 #637、#640 和 #641。已存在回执不能充当重新计算的证明。

~~~powershell
$study=Join-Path $HOME 'Desktop/组会/碳酸锂DSGE论文工作稿'
$base=Join-Path $study '交付与存量_20261226'
$root=Join-Path $study '交付与货权_20261227'
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_high_replay --base "$base" --root "$root" --workers 6 --baseline
foreach ($pair in 0,1,2,3,6,7) {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_uniform_interior --base "$base" --root "$root" --pair $pair
    if ($LASTEXITCODE) { throw "pair $pair" }
}
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_uniform_release --private "$root" --interior-only
foreach ($name in 'boundary_blocks','boundary_seed','boundary_depth') {
    python -B -X utf8 -W error -m "scripts.lc_evidence.dispatch_$name" --base "$base" --private "$root"
    if ($LASTEXITCODE) { throw $name }
}
~~~

独立的整树封闭规则对照使用下列入口。原批次的 #645 新求解启动截止为北京时间 07:40。若今后重做，应另记时间和批次。检查完整的 A 审计、B 版核对和签章后才可归档，保留未完成与未通过两种状态。

~~~powershell
foreach ($action in 'preflight','run','verify') {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_terminal_run --base "$base" --root "$root" --workers 6 --action $action
    if ($LASTEXITCODE) { throw $action }
}
foreach ($action in 'run','verify') {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_uniform_solve --base "$base" --root "$root" --pair 5 --workers 6 --action $action
    if ($LASTEXITCODE) { throw $action }
}
~~~
