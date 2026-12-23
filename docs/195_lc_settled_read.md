# 195　按最终现货价重算持仓财富

**修正改变了持仓，几乎没有改变首月价量。60 组有限树全部通过，800 个期末抽查点仍全部超差。** 在四个月的实验中，额外期初存货相当于稳态月产量的 36% 时，前三个月无需加急，第四个月所有分支恢复加急。增加到 50% 或 60% 时，四个月均无需加急。各组逐月加急的分支数与修正前一致。

[第 194 节](194_lc_high_read.md) · [修正求解](../scripts/lc_evidence/settled_tail.py) · [冻结复核](../scripts/lc_evidence/settled_read.py) · [逐案结果](validation/lc_evidence_settled_read_20261223.json) · [独立检查](../tests/test_lc_settled_read.py)

## 为什么要重算

第 194 节 A 的调价方案先计算持仓带来的财富变化，再调整现货价使 CES 价格指数成立。实际收支按最终价格结算，预测决策却仍沿用了调价前的财富。记上期持仓和期货价为 $h,F$，参考状态加横线。两份合约在同一现货价 $P$ 下的结算差为

$$
\Delta W(P)=h(P-F)-\bar h(P-\bar F).
$$

如果报价由 $P_0$ 调到 $P_1$，还应将 $(h-\bar h)(P_1-P_0)$ 反馈到原有的财富坐标。A 的[财富核对](validation/lc_evidence_high_wealth_20261223.json)显示，调价方案的这一偏差最高为 $3.15\times10^{-6}$。

B 沿用 A 的两个工艺成本设定、两个初始创新、五档期初可售存货及逐期参考状态和斜率。只处理三种调价设计，调工资方案仍见第 194 节。每次评价边界都交替更新价格和财富四次，再重新联合求解树内各期决策。各案迭代 7 至 11 次。按最终报价复核，财富映射最大误差 $1.12\times10^{-16}$ 以内，个体预算和总资源误差均小于 $1.4\times10^{-15}$，四方消费始终为正。

逐案比较 A 与 B 对应调价方案的首月决策，以下均为模型水平值的最大绝对差。各列的最大值可能来自不同案例。

|生产方持仓|下游持仓|现货价|期货价|产量|可售库存|
|---:|---:|---:|---:|---:|---:|
|4.91×10⁻⁴|4.68×10⁻⁴|2.62×10⁻¹⁰|8.22×10⁻¹⁰|1.48×10⁻¹⁰|1.59×10⁻¹⁰|

## 树内与期末分别检查

$T$ 为参考路径月数，$H$ 为联合求解月数。树内检查 $t=0,\ldots,H-1$ 的全部动态节点及后继实物和预算。原始残差上限为 $10^{-8}$，结算误差上限为 $10^{-12}$，可行余量须严格为正。到 $t=H$，另取创新编号 0、15 构成的全部 $2^H$ 条历史，各自再展开 16 个等概率后继，检查该期决策本身的动态条件。

|$T$|$H$|树内通过节点|树内最大残差|期末超差点 / 抽查点|期末最大残差|
|---:|---:|---:|---:|---:|---:|
|24|3|5,460 / 5,460|9.68×10⁻¹² 以内|160 / 160|0.003792|
|24|4|87,380 / 87,380|9.54×10⁻¹² 以内|320 / 320|0.005481|
|48|4|87,380 / 87,380|9.47×10⁻¹² 以内|320 / 320|0.005481|

独立测试把持仓财富写成最终价格的函数，从实物交付、下游生产和劳动需求重建 CES 方程，用 48 次二分求价，逐户核算消费和预算。四项债券欧拉方程中，每个期末抽查点至少一项超差，最大误差出现在生产方。库存一阶条件和期货持仓条件最大误差分别约为 0.003146 和 0.000125。延长参考路径对四个月方案的误差峰值影响很小。这些结果只支持给定终端预测下的短期对照。

## 复核命令

便携测试检查公开结果和合成例。本地测试还需第 194 节和本节的授权归档，核对两版指纹、参考路径、逐期持仓结转和期末抽查。

~~~powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$root = Join-Path $base '夜间推进_20261223'
$bench = Join-Path $base '高库存持续降载_20261223'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -X utf8 -W error -m unittest tests.test_lc_settled_read -q
python -B -X utf8 -W error -m tests.test_lc_settled_read --local "$root" "$bench/高库存求解A" "$bench/高库存求解B" "$bench/高库存复核B"
~~~

从 A 重算 B 时沿用以上路径，另建目录。新压缩包的时间戳可能改变，重新核对指纹后比较逐案数值。

~~~powershell
$work = Join-Path $bench ('结算复算_'+[guid]::NewGuid().ToString('N'))
foreach ($role in 'reference','alternative') {
    foreach ($sign in 0,14) {
        python -B -X utf8 -W error -m scripts.lc_evidence.settled_tail --root "$root" --src "$bench/高库存求解A" --out "$work/求解" --role $role --sign $sign
        python -B -X utf8 -W error -m scripts.lc_evidence.settled_read --root "$root" --src "$work/求解" --out "$work/复核" --role $role --sign $sign
    }
}
@"
import sys
from pathlib import Path
from scripts.lc_evidence import settled_read as sr
v = sr.collect(Path(sys.argv[1]))
w = sr.validate(sr.read(sr.OUT))
for key, job in v['jobs'].items():
    sr.require(job['results'] == w['jobs'][key]['results'], key)
"@ | python -B -X utf8 -W error - "$work/复核"
~~~

下一节改用二阶局部近似，检验加上状态变化的曲率后，期末动态误差能否下降。继续分开报告树内结果和边界检验。
