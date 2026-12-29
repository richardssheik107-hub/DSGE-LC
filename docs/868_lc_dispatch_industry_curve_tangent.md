# 868　哪些参数能改变同一合约的重估

**原树上的局部计算可以复核。** 先用[既有非线性重解](735_lc_dispatch_local_screen.md)检验计算方法，再在 176 对开端的原约束分区上分别求方向。第二版重新读入各期开端和原控制，将第一版方向代入方程与转移。两档逐地址一致。第二版没有再次分解雅可比矩阵，局部导数也没有被当作新的政策。

## 计算对象

原 22 月 × 8 对，2026 年 3 月保留第二层，其余均在第一层，合计 1,856 个被观测地址。每个开端用同一个雅可比矩阵同时处理 9 个方向和 2 个步长。对数步长为 0.001 和 0.0005，各核正负两侧。在 [735](735_lc_dispatch_local_screen.md) 八个方向之外，只增加未来需求创新的原始和有效载荷同步变化。不改已实现消息、原 D 的生效时点、终端规则和分支。待提比例的变化从初始自由货对冲，保持总实物。开端仍是事后条件。

沿 [860](860_lc_dispatch_industry_curve_move.md) 定义，近、远两腿分别为 log(F′/H)、log(H′/J)。每一层按金融部门消费的负风险厌恶次幂计算归一权重。估值导数包含价格变化和消费权重变化，金融风险厌恶本身变动时也要微分权重。对每个地址分别记录固定状态与控制的直接变化、仅重新传递状态的变化以及包含决策反馈的隐式变化。现货、产量、厂库、次月升贴水、内部排产、出厂量、机动出厂及新承诺也在同一地址读出。

|核对|最大绝对差|
|---|---:|
|176 对开端的隐式线性系统回代|2.59 × 10⁻¹⁴|
|两腿解析方向与切线上正负差商|3.49 × 10⁻¹⁰|
|首个开端的隐式方向与存档非线性差商|2.98 × 10⁻⁶|

非线性核对限 2024 年 8 月第一对原开端。复用 32 份旧重解，覆盖原八项，对应上限 10⁻⁴。新增的需求创新强度不在这 32 份内。线性回代按 10⁻⁸ 核查。切线上有限移动会跨越约束边界，不能用线性回代精度代替有限移动后的均衡残差。见[分区切换与联合筛选](869_lc_dispatch_industry_screen_curve.md)。

## 复算

需要签过的 D、735–736、860 及两档原材料，沿用工作稿的私有实验目录。以下按顺序列出，同一阶段的八个通道可并行。汇总只需读取已有文件。无参数运行仅核公开签收。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$mod='scripts.lc_evidence.dispatch_industry_curve_tangent'
python -B -X utf8 -W error -m $mod --lab "$lab" --action pilot
if ($LASTEXITCODE) { throw 'pilot' }
foreach ($op in 'A','B') {
    foreach ($k in 0..7) {
        python -B -X utf8 -W error -m $mod --lab "$lab" --action $op --lane $k
        if ($LASTEXITCODE) { throw $k }
    }
}
python -B -X utf8 -W error -m $mod --lab "$lab" --action review
~~~

[登记](../references/lc_evidence_dispatch_industry_curve_tangent_20261229.json) · [双档签收](validation/lc_evidence_dispatch_industry_curve_tangent_20261229.json)
