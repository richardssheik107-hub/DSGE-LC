# 816　V2.0 的基准解如何复算

[原方程](06_equation_chain.md) · [现行对应表](V2_equation_crosswalk_20261229.md) · [D 的交付和头寸设定](625_lc_dispatch.md) · [核验方案](../references/lc_evidence_dispatch_v2_reference_20261229.json) · [分层结果](validation/lc_evidence_dispatch_v2_reference_20261229.json)

**V2.0 以冻结的 D 为计算参照。** 两个版本的 176 对起点都从磁盘上的决策重建状态。在一次运行中中断、以保存的节点继续回放，27 个状态分量与连续运行完全一致。最大经济账与状态恒等误差 $6.94\times10^{-16}$，原始和缩放方程的最大绝对残差均在 $9.34\times10^{-11}$ 内。原逐行门槛保留。没有重新估计参数或训练策略。

## 必须分别核对的对象

|对象|V2.0 回退时必须复现|
|---|---|
|开端|原 D 的 both、i1_near、调查覆盖、原公告与开端修正、抵押正负两种开端。22 个目标月从 2024 年 8 月到 2026 年 6 月，保留 2025 年 4 月缺口，2026 年 3 月目标为第二层。|
|状态|需求消息及其两级队列、成本和抵押，实产与排产、新订单与批次到期、自由货，存量资本与建设爬坡、三个工艺启用量，前三家债券、两方期货和原报价、自营两矿余额。保存的期货报价用于结算。价格环比另需上期现货。|
|不可重复的承诺|由订单和到期量重建两批订单，交叉核实实提与未提、预制及厂门账。受托量属于总实产。买方付款时点不等于出门时点。上月确认的本期排产对同一父节点各支相同。原 D 的当期矿料到货可以调整。|
|动态层|逐行保留原始、缩放两个版本的 32 个有符号求解残差。另按经济条件重算分线生产与启用、调产、排产、矿料、资本影子、债券与预算、贴现、持货和合同条件。债务下限、头寸和自由库存约束须按投影或互补形式核对。边界处未投影的梯度可以不为零。|
|终端|原工人闭合，单独保存静态方程、原终端策略约束、工位互补。不得将终端 32 列当作另一组动态最优条件。|

原论文式号 E01–E40 描述的是经济关系。计算中有关系代入、状态传递、互补与多个工艺分格。程序第 18 列（从零起）为内部计划，第 19 列为自由库存条件，第 20 列为合同队列。不能按编号逐个替换文稿公式。结果文件中 rows、leaf 两个名称表对应 maxima 的前四层和最后一层，各层先原始再缩放。

## 覆盖到哪里

一对原始起点的两种抵押符号共用已核决策。每种开端重建 $1+8+64+512=585$ 个动态父节点和 4,096 个终端节点。每个保留的动态父节点展开 16 个联合冲击，核对两个抵押符号与八支压缩的等价性。352 个有符号开端共 3,294,720 条展开边。两版逐项复算，计数不翻倍。保留的兄弟、重复符号和终端都不增加市场月数。该口径不宣称穷举每一条未压缩的四期历史。

[状态核验](../scripts/lc_evidence/dispatch_v2_state.py) 在每一期从本节点及当期决策恢复下一期，再与从根连续生成的结果比较。[逐行核验](../scripts/lc_evidence/dispatch_v2_residuals.py) 比对独立计算与原各层最大残差。[总入口](../scripts/lc_evidence/dispatch_v2_reference.py) 另外重用原 16 支的经济可行性检查，开端、控制、版本、逐行矩阵、状态误差与两档凭据绑定。两套存档的完整结果指纹一致。

这只说明同一棵四期树在原终端条件下能够复算。重新向前延一期并重解后继，是否仍满足原父节点最优条件，是[另一项未过的检验](722_lc_dispatch_rolling.md)。原起点使用过事后才可见的信息。动态回放不恢复实时预测资格。库存和价格偏差仍须[用市场数据另验](817_lc_dispatch_v2_signal.md)。

## 授权复算

两个历史输入目录和新增结果均在私有工作区。下列命令依次执行即可，也可按八个 lane 并行。每版签名已经包含上游输入与程序版本。无参入口只复核公开摘要与源文件指纹。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$lab = Read-Host '联立复核私有目录'
foreach ($k in 0..7) {
  foreach ($e in 'A','B') {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_v2_reference --lab $lab --edition $e --lane $k
    if ($LASTEXITCODE) {throw 'reference lane'}
  }
}
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_v2_reference --lab $lab --publish
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_v2_reference
python -B -X utf8 -W error -m unittest discover -s tests -p 'test_lc_dispatch_v2_*.py'
~~~
