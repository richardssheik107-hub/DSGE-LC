# 285　库存和金融头寸同时偏离时的数值覆盖

[前一组校正](283_lc_augmented_stock.md) · [训练约定](../references/lc_evidence_wealth_stock_20261225.json) · [程序](../scripts/lc_evidence/wealth_stock.py) · [独立核验](../tests/test_lc_wealth_stock.py) · [结果](validation/lc_evidence_wealth_stock_20261225.json)

**两类训练状态一同补入后，原来 140 个超差点所在的 2,400 次共同检查全部通过。另取 960 次检查也通过。** 该结果适用于指定起点和单期条件，尚未用这一候选替换整个长期政策。

## 训练过程

第 283 节剩余的四次失败集中在 long 的同一路径和远端日期，涉及生产企业债券条件。原训练只走 96 个月。为考察金融资产偏离与库存调整的组合，从每条原训练轨迹取 t=95 的状态，对坐标 11 至 13 的期初债券头寸作以下变换，再按第 283 节的四种库存和资金处理生成训练行。

$$
b_j^{*}=\bar b_j+\sqrt{240/96}\,(b_j-\bar b_j).
$$

平方根倍数是覆盖较长路径的数值设计。没有假设这些资产真的按随机游走演化，也没有把变换当作可达性证明。保留先前 5,888 行，再增加 256 行，合计每组 6,144 行。未使用被检验状态拟合。沿用原 442 列基函数，从分式出发重新做一次整体校正，不叠加旧系数。三组训练后分别写盘，再在新进程冻结重放。

## 同一起点的判定

原 278 检查点 t=26、74、122、170、218。补查 t=97、209。这七个日期均取同一套原版 long 历史的全部 32 条路径，分别计算原状态和四个调整状态。每个状态由当前候选计算当期、转移和全部 16 个后继。表中峰值乘 $10^9$。

|s=4，ρ|原版 800 点超差|只扩库存超差|本次超差|本次峰值|另查 320 点超差|另查峰值|
|---:|---:|---:|---:|---:|---:|---:|
|0|78|2|0|4.066|0|2.816|
|+.5|53|2|0|4.580|0|3.581|
|−.5|9|0|0|3.298|0|2.612|

总计 3,360 个决策点、53,760 个后继。原始条件绝对误差小于 $4.581\times10^{-9}$，结算误差小于 $7.11\times10^{-18}$，最小经济余量大于 .001317。原门槛保持 $10^{-8}$、$10^{-12}$ 和严格正值。原 278 样本用于诊断后才提出这轮修正，补查日期也来自既有模拟。两批不视为全新多期路径。

本节没有改变原政策档案或重算其市场统计。要将新候选升级为主数值规则，仍需从起点自行走完整长路径，重算原大样本的通过点和失败点，再检验市场关系。

~~~powershell
foreach ($l in 'separate','plus','minus') {
    python -B -u -X utf8 -W error -m scripts.lc_evidence.wealth_stock --base "$base" --old "$old" --root "$night/交互A" --prior "$night/扩区拟合A" --out "$night/资产存量A" --label $l --train
    python -B -u -X utf8 -W error -m scripts.lc_evidence.wealth_stock --base "$base" --old "$old" --root "$night/交互A" --prior "$night/扩区拟合A" --out "$night/资产存量A" --label $l
}
python -B -u -X utf8 -W error -m scripts.lc_evidence.wealth_stock --base "$base" --old "$old" --root "$night/交互A" --prior "$night/扩区拟合A" --out "$night/资产存量A"
python -B -X utf8 -W error -m tests.test_lc_wealth_stock --local "$night/交互A" "$night/扩区拟合A" "$night/资产存量A"
~~~
