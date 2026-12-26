# 485b　限制工艺构成，还是限制调整速度

[预登记](../references/lc_evidence_delivery_refinement_20261226.json) · [计算](../scripts/lc_evidence/delivery_refinement.py) · [独立复核](../scripts/lc_evidence/delivery_refinement_check.py) · [汇总](validation/lc_evidence_delivery_refinement_20261226.json) · [测试](../tests/test_lc_delivery_refinement.py)

**在[第 485 节](485_lc_delivery_movement.md)的 54 条未决记录中，仅要求各工艺份额留在历史范围，就足以排除全部 54 条。** 单独保留相邻月份的总变差上限时，48 条重新相容，另 6 条仍被排除。后 6 条同时受到工艺份额范围和月间变化幅度两项限制，各自都足以使库存账无法闭合。

这些记录来自两种比较起点、不同库存和工艺口径、截至 9、10、11 月的嵌套窗口。原始 54 条未决状态原封保留。下文只把新判定合并到汇总中，原来已确定的结果没有重新求解。结论限定于这 54 条，不能把两项限制的相对重要性推广到上轮所有已排除方案。

## 合并后的判断

每个起点有 68 项先通过[厂库水平和批次延续](481_lc_delivery_extension.md)的检查。加入历史限制时，延至 7 月、8 月的各项仍均有证例。下表列出延至 9、10、11 月各自的数量，三次结果相同。

|起点|历史参照|上轮未决|本轮补判后可相容|本轮补判后排除|
|---|---|---:|---:|---:|
|6 月实绩|后段常规|6|50|18|
|6 月实绩|完整历史|4|52|16|
|7 月外部构成|后段常规|4|50|18|
|7 月外部构成|完整历史|4|52|16|

这里的“相容”只要求存在一组给定工艺留存比例和工艺份额，能同时满足实物账与历史限制。7 月外部构成取通惠四工艺占比，未确认与钢联厂家调查同源。没有把未公布的 8 至 11 月工艺量补进观测表。留存比例和模型库存部分仍未通过一套内生政策联合确定。

## 怎样区分历史限制和库存口径

每个未决项保留原历史、生产来源、客户货计入方式、两个月龄和同一分界。只变更两个工艺限制，分别核验同时施加、只保留份额区间和只保留变化上限。两者都取消时，原来已有确切证例。为了防止把库存定义的变化当成企业生产决策，另按相同键对照原存档。

|原未决项的库存范围|条数|改用另一库存范围，其他口径不动|改用点值，其他口径不动|
|---|---:|---|---|
|零至全库最高分支|42|改用自有库存下限，42 条在原历史阶段已失败|24 条原历史失败，18 条在延长阶段排除|
|自有最低至全库最高分支|12|允许最低降至零，12 条均可容纳|12 条原历史失败|

第一组在原来相当宽的库存条件下仍需要超出历史范围的工艺份额。第二组对模型库存下限敏感，放弃自有库存下限可恢复相容。它表明库存货权计量与工艺约束共同影响判断，不能把冲突单独归因于企业交货加快。所有 54 条都来自较宽量度口径。

## 为什么可以确定原来的未决项

沿用前段批次和后段批次的同一组实物关系。先只使用第 477 节历史库存不等式，分别限制后段四条工艺的两个年龄留存率。对这 8 个系数各求上下界，由对偶扣除系数残差后向外取界。对于工艺权重 $w$ 和条件留存率 $s$ 的乘积，原先的松弛允许在单位方框内取值。本次用带有历史依据的两组上下界，同时约束当月已转出、次月转出、次月仍留存三类份额。对每一类，联合份额必须介于该类条件比例乘以工艺份额的下界与上界之间。

放松后的集合仍包含任何满足原始条件的真实乘积。对其建立带有限列上界修正的分离证书，证书严格为正即可排除原问题。可相容判定仍要求显式构成及同批次两龄的实物重放。三组共 162 项均在第一层得到证书或证例，没有继续细分。两档逐条复核一致。可行证例的最大数量误差小于 $2.6\times10^{-6}$ 吨，保留原 $10^{-5}$ 吨门槛。对偶证书独立重算最大差小于 $3\times10^{-17}$。没有重新估计任何工艺参数。

## 授权复算

在仓库根目录执行，环境变量 STUDY 指向含第 481、485 节原档的本机工作稿目录。

~~~powershell
$study=$env:STUDY
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$root="$study/交付与存量_20261226"
$out="$root/份额细化复算_$([guid]::NewGuid())"
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_refinement --study "$study" --version A --prior "$root/批次延长A" --directory "$root/份额变动A" --dest "$out/A"
if($LASTEXITCODE){throw 'A'}
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_refinement --study "$study" --version B --prior "$root/批次延长B" --directory "$root/份额变动B" --dest "$out/B" --match "$out/A"
if($LASTEXITCODE){throw 'B'}
python -B -X utf8 -W error -m unittest -v tests.test_lc_delivery_refinement
if($LASTEXITCODE){throw 'portable'}
python -B -X utf8 -W error -m tests.test_lc_delivery_refinement --study "$study" --parent_a "$root/批次延长A" --parent_b "$root/批次延长B" --source_a "$root/份额变动A" --source_b "$root/份额变动B" --a "$out/A" --b "$out/B"
if($LASTEXITCODE){throw 'private'}
~~~
