# 222　同一组冲击下重求三套库存政策

[局部检验](220_lc_stock_tradeoff.md) · [政策求解](../scripts/lc_evidence/stock_refit.py) · [投影](../scripts/lc_evidence/stock_project.py) · [冻结重放](../scripts/lc_evidence/stock_replay.py) · [联合比较](../scripts/lc_evidence/stock_selection.py) · [独立检查](../tests/test_lc_stock_selection.py) · [运行指纹和结果](validation/lc_evidence_stock_selection_20261224.json)

## 只改可售货的调库成本

原 G6 取 $s=4$。另取 $s=1$ 和 0，各自从锚重求局部组合、政策系数和全局投影修正。生产者改变可售货目标的当期支出是 $s\bar P(I_t-I_{t-1})^2/(2\bar Q)$。将系数降到零仍保留库存持有费、损耗、合同备货、委外货权、加急生产和原料储备。三档的实物初始值相同，起始期货头寸由本档条件决定。

本次检验从各自的确定性锚出发，第 0 月先实现当月创新，再做决策。[第 214 节](214_lc_long_rule.md)从高库存起步并使用专门的过渡与延续政策，不能沿用这里的通过率。四个基本创新依次对应偏好消息、生产成本、建设投入品价格和抵押条件，独立等概率取正负一，载荷为 .0025、.01、.01、.01。偏好消息跨三月进入。本轮未调整市场数据、创新权重或成本函数的其他部分。

- 数值对照用四阶展开，主检验用六阶展开。各自按原 G6 方案作一次投影修正，保留各阶持仓规则，不在检验点求根。训练种子 202612235171，32 条创新和它们的反向序列各 96 月，去掉前 8 月后共 5,632 个状态，442 列基函数，24 个正值控制变量。沿用的训练方案内层保留了原六阶案例名称，真实档位、阶数和政策哈希以各次记录外层为准。原设六阶直接载入已冻结的对应文件。
- 分进程重读政策，验证种子 202612241601。各档 16 条相同创新序列，每条 60 月，共 960 个当月状态，逐个求全部 16 个后继。每行留存 554 个核对项，含原方程、资源、期货、产线、后继可行性和冗余恒等式。按各项绝对值上限 $10^{-8}$、结算 $10^{-12}$、可行余量严格为正和状态衔接误差不超过 $10^{-8}$ 审核。原始列数不代表独立方程数。
- 六阶再取第 0 条路径的第 0、20、59 月，枚举每处 256 个两期后继。直接以两期边际效用权重重算采购合同及两种矿石的条件，另查 16 个子节点的原始方程和终端可行性。它是有限检查，未穷举所有未来。

|调库系数|四阶超差点 / 960|四阶完整通过|六阶完整通过|六阶最大残差|两期检查最大残差|
|---|---:|---:|---:|---:|---:|
|4|681|0/16|16/16|2.91 × 10⁻⁹|7.31 × 10⁻¹⁰|
|1|183|0/16|16/16|1.90 × 10⁻⁹|5.06 × 10⁻¹⁰|
|0|58|3/16|16/16|1.04 × 10⁻⁹|2.84 × 10⁻¹⁰|

四阶的 922 个失败点及全部后续行都留在私档。三套六阶政策的状态衔接误差为零，结算最大误差低于 $1.7\times10^{-17}$。数值比较使用六阶结果。

## 和市场放在一起看

每条路径固定用 $t=20$ 至 35 和 36 至 51 两个窗口，分别形成 15 次月度变化。每档共 32 窗。实际数据为 2024 年 6 月至 2025 年 8 月。价格按 CPI 平减，期货升贴水取同日次月合约 $\log(F/P)$。价、量和库存用对数变化。最后一列是厂库增速与升贴水在控制当月实际现货涨幅和产量增速之后的偏相关。表中两条实测为第十个交易日收盘，其余为模拟中位数。

|口径|价量相关|价库相关|价格涨幅与升贴水相关|库存与升贴水偏相关|
|---|---:|---:|---:|---:|
|上海有色网|+.203|−.499|+.654|−.026|
|钢联|+.203|−.344|+.654|−.115|
|系数 4|+.370|+.088|+.636|+.969|
|系数 1|+.268|+.254|+.721|+.831|
|系数 0|+.178|+.529|+.002|−.222|

将 48 种实测口径分别取最小值和最大值，价库相关范围为 [−.547,−.216]，库存与升贴水偏相关范围为 [−.529,+.184]。调库成本降到零时，32 窗有 20 窗在后一个范围内，前一个只有 0 窗。三档均无一窗同时满足六项两两相关和这一项偏相关。对数变化及升贴水的四项标准差也均低于实测下限。例如三档现货涨幅标准差中位数约 .0018 至 .0020，实测为 .0722 至 .0931。当前创新量级是合成设定。

## 上期存货与本期生产

将成品实物 $S=I+E$ 分为可售货 $I$ 和全部提前完工的合同货 $E$。在交货月 $t$，合同量 $L_t=.75C_{t-1}+.25C_{t-2}$，现货实际出库为 $D^s_t$。两类存货按 .99 结转。逐期还原

$$
Q_t=D^s_t+.75C_{t-1}+.25C_{t-2}+(I_t-.99I_{t-1})+(E_t-.99E_{t-1}).
$$

用全部实物守恒，调查映射另取 $I+.5E$。程序中的 delivered 计入本月提前完工，不能直接充作出厂发货量。将右侧每个流量的月差乘以 $\Delta\log Q_t/\Delta Q_t$，相等时取 $1/Q_t$。分别计算与上月调查库存增速的协方差，用库存和总产量增速的标准差乘积统一归一。每窗五项之和精确等于相关系数，故报告 32 窗的算术平均，不混用中位数。

|系数|现货出库|一月前签约到期|两月前签约到期|可售净积累|备货净积累|合计|
|---|---:|---:|---:|---:|---:|---:|
|4|+.380|+.458|+.005|−.138|−.083|+.622|
|1|+.520|+.468|−.004|−.339|−.077|+.569|
|0|+.745|+.489|−.014|−.674|−.071|+.474|

舍入后分项之和可能与合计相差 .001。可售货更容易调出时，净积累项更负，现货出库项更正，这两项有较大抵消。前月订单既影响备货又影响本月到期交付。不能从账目分摊直接推断增加一吨库存引起多少新增生产。

在相同 14 组上月库存和本月产量变化中，市场的两项相关仅为 +.073 和 +.112。后续另按[计划与实绩](224_lc_stock_schedule.md)、[月内信息](225_lc_schedule_information.md)分开检查，并用[另一组长路径](226_lc_stock_extension.md)复核短期发现。

## 复现第 222、224、225 节

在仓库根目录、同一依赖环境下运行。需第 207 节市场原表、第 48a、48b 节授权档和“夜间推进_20261223”中的原设展开系数、投影输入、冻结规则及合约记录。下列命令使用新的私有目录。原运行保留在“库存与交货核验_20261224”。下游核对引用本次生成的上游指纹，复算时不覆盖归档。只运行最后一行只能核查公开记录与小型测试。

~~~powershell
$base = "$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$run = "$base/库存与交货复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
foreach($s in @(1,0)) {
    python -B -X utf8 -W error -m scripts.lc_evidence.stock_refit --root "$run/G6A" --factor $s
    if($LASTEXITCODE){throw "series $s"}
}
foreach($d in @(4,6)) {
    foreach($s in @(4,1,0)) {
        if($d -ne 6 -or $s -ne 4) {
            python -B -X utf8 -W error -m scripts.lc_evidence.stock_project --base "$base" --root "$run/G6A" --degree $d --factor $s
            if($LASTEXITCODE){throw "projection $d $s"}
        }
        python -B -X utf8 -W error -m scripts.lc_evidence.stock_replay --base "$base" --root "$run/G6A" --degree $d --factor $s --out "$run/G6A/audit${d}A/$s"
        if($LASTEXITCODE){throw "audit $d $s"}
    }
}
foreach($s in @(4,1,0)) {
    python -B -X utf8 -W error -u -m scripts.lc_evidence.stock_schedule --base "$base" --root "$run/G6A" --work "$run/排产分支B" --factor $s
    if($LASTEXITCODE){throw "tree $s"}
}
python -B -u -X utf8 -W error -m scripts.lc_evidence.stock_selection --base "$base" --root "$run/G6A" --out "$run/三档政策A"
if($LASTEXITCODE){throw '222'}
python -B -u -X utf8 -W error -m tests.test_lc_stock_selection --local "$base" "$run/G6A" "$run/三档政策A"
if($LASTEXITCODE){throw '222 review'}
python -B -u -X utf8 -W error -m scripts.lc_evidence.stock_schedule --base "$base" --root "$run/G6A" --work "$run/排产分支B" --out "$run/排产比较A" --upstream "$run/三档政策A/audit.json"
if($LASTEXITCODE){throw '224'}
python -B -u -X utf8 -W error -m tests.test_lc_stock_schedule --local "$base" "$run/G6A" "$run/排产分支B" "$run/排产比较A"
if($LASTEXITCODE){throw '224 review'}
python -B -u -X utf8 -W error -m scripts.lc_evidence.schedule_information --base "$base" --root "$run/G6A" --work "$run/排产分支B" --out "$run/预告信息A" --upstream "$run/排产比较A/audit.json"
if($LASTEXITCODE){throw '225'}
python -B -u -X utf8 -W error -m tests.test_lc_schedule_information --local "$run/G6A" "$run/排产分支B" "$run/预告信息A"
if($LASTEXITCODE){throw '225 review'}
python -B -X utf8 -W error -m unittest tests.test_lc_stock_selection tests.test_lc_stock_schedule tests.test_lc_schedule_information -q
~~~
