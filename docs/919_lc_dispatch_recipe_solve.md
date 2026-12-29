# 919　更强的材料与用工互补能否在原树上解出

**两个案例全部达到原数值容差。** [918](918_lc_dispatch_recipe_screen.md) 只筛选了局部方向。本轮把短期替代弹性一次降到 1/2，重新联立求解全部决策。未用线性外推值替代新解。市场取舍见 [920](920_lc_dispatch_recipe_joint.md)。

## 一对一复算

先做 2026 年 1 月第 0 对，独立复核通过后再做其余 15 对。每对从 [875](875_lc_dispatch_industry_opening_clock.md) 相同开端与控制出发，先在 $r=0$ 原样复算旧方程，再解 $r=-1$。冲击、概率、合同方向、担保规则、原始精度、缩放和末端目标与 D 相同。末端技术对应的静态行和现金也随技术更新，不能把原 D 末端的静态用工直接留下。

- A 档求解，B 档从签收文件重建原开端。两档使用同一政策做复核。每月 8 对，每对两种抵押方向。用原概率展开每个节点的 16 条后继，逐支核对 32 个控制、状态转移和末端。两个抵押方向不重复计入市场样本。
- [独立程序](../scripts/lc_evidence/dispatch_recipe_audit.py)重新核算生产技术、投入边际、工资、收入、现金、资源、内点和互补。逐地址检查原式及缩放误差，保留全部失败档。两种抵押方向的实物和报价列必须相同。
- 沿原金融判据分别检查持仓限额与保证金余量、开端及退出的边际报价资格。两条期限按同合约读出。验证局限于给定的边际估值，不推及新增合约的大额仓位清算。

|核对|实算|
|---|---:|
|直接从 D 到新技术成功|16/16|
|独立数值通过及具备金融估值资格|16/16|
|展开后继总数|299,520|
|误差峰值|$7.84\times10^{-11}$ 以下|
|牛顿更新|68|
|失败的技术步长|0|

16 次求解合计耗时 584.90 秒，含残差和保存策略等单次尝试的计时，不含独立复核。首对单独执行，其余最多 4 路并发，后 15 对调度和复核共约 284 秒。没有同规模旧端到端时间，不能从并发数推断倍速。

## 复算

原存档只执行最后一行。每个地址只允许写入一次，完整重建需在另一份有输入的工作目录执行。首对通过前不得派发其他地址。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$mod='scripts.lc_evidence.dispatch_recipe_solve'
foreach ($day in '2026-01','2025-10') {
    foreach ($k in 0..7) {
        foreach ($op in 'run','verify') {
            python -B -X utf8 -W error -m $mod --lab "$lab" --day $day --lane $k --action $op
            if ($LASTEXITCODE) { throw "$day $k $op" }
        }
    }
}
python -B -X utf8 -W error -m $mod --lab "$lab"
~~~

无私有档案时，无参只核公开签收。独立重建的计算时间会变化，原签收覆盖精确的求解记录，重建应逐项比较数值，另存计时和新指纹。

[登记及停止规则](../references/lc_evidence_dispatch_recipe_solve_20261230.json) · [签收](validation/lc_evidence_dispatch_recipe_solve_20261230.json) · [程序](../scripts/lc_evidence/dispatch_recipe_solve.py)
