# 908　把已知的下月消息与上月状态分开

**同一份需求或成本变化，何时进入决策会影响今天的期货曲线。** 在真实历史开端上计算了 704 个完整局部方向。不能用线性化来代替有限位移的新均衡。在较小步长下，1,408 次正负试探有 247 次改变了至少一处约束分区，242 次的缩放方程或转移误差超过 10⁻⁸。两组不一定重合。

## 四个问题

保留 [816](816_lc_dispatch_v2_reference.md) 的 D。在 [778](778_lc_dispatch_opening_rows.md) 原历史位移框的半径单位内，前两列分别把历史需求和共同材料成本上调一个单位。需求同时改变开端状态 0、23，不能把它当成又一次新创新。另两列不动开端，在首次转移给每个后继同时加上同量的需求或成本。新增需求进入 0、23，新增成本只进 1。消息在父节点就已知道，企业可立即作出反应。其余转移、概率、原创新和终端均保持原样。这里没有假定企业必然提前知道这两项，也没有用实绩补差。原模型如何承载这两种预告，见 [911](911_lc_dispatch_hours_queued.md)。

一对开端只分解一次矩阵，四列共用。A 档对整棵已解树隐式求导。B 档重读同一棵树的另一套存档，把保存的状态和决策方向直接代回线性化方程，不重复分解。22 个目标月、176 对开端、1,856 个目标地址全部保留。2026 年 3 月从第 2 层读，1 月的根不能用 2 月报价初始化。

对每一地址同时保存 [868](868_lc_dispatch_industry_curve_tangent.md) 的十项响应、上月三档期货相对现货的对数比，以及三工艺各自相对上月实产的对数变化。后两档报价仍为原持仓下的边际估值。价格方向包括金融部门消费权重的变化。三工艺用各自分母，不能直接相加替代钢联总量变化。

|核对范围|结果|
|---|---:|
|直接代回全部方向的最大绝对余量|2.25 × 10⁻¹⁵|
|两腿重估导数与独立价格微分的最大差|3.04 × 10⁻¹⁷|
|全部 16 列与沿切线正负差商的最大差|2.20 × 10⁻¹¹|
|步长 0.001，换面 / 方程或转移超差|431 / 631|
|步长 0.0005，换面 / 方程或转移超差|247 / 242|

各步长的分母均为 704 × 2。换面包含任一层和末端，超差按原 10⁻⁸ 检查缩放行和转移。两者记录的是沿切线外推的结果。原 176 对均衡的验收不变。市场和旧重解分别由 [914](914_lc_dispatch_hours_projection.md) 和 [910](910_lc_dispatch_hours_secant.md) 对照。

## 复算

只运行无参命令核验公开汇总。授权本地需要原 D、735、778 和 868 的签收文件。使用原始空输出目录时先做第一对，之后按通道分别运行 A、B。分配了四个并发进程，每个通道先 A 后 B。首对解算约 8.7 秒，全批启动至第二档结束约 13 分 10 秒，包含读取与回代，不作基于不同规模作业的加速声明。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$module='scripts.lc_evidence.dispatch_hours_strip'
python -B -X utf8 -W error -m $module --lab "$lab" --action pilot
if ($LASTEXITCODE) { throw 'pilot' }
foreach ($k in 0..7) {
    foreach ($op in 'A','B') {
        python -B -X utf8 -W error -m $module --lab "$lab" --action $op --lane $k
        if ($LASTEXITCODE) { throw $op }
    }
}
python -B -X utf8 -W error -m $module --lab "$lab"
python -B -X utf8 -W error -m $module
~~~

[设计](../references/lc_evidence_dispatch_hours_strip_20261230.json) · [程序](../scripts/lc_evidence/dispatch_hours_strip.py) · [验收](validation/lc_evidence_dispatch_hours_strip_20261230.json)
