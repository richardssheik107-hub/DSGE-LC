# 278　移除投影能否改善另一批状态

[已知超差样本](277_lc_failure_rules.md) · [固定选点](../references/lc_evidence_stock_transfer_20261225.json) · [计算](../scripts/lc_evidence/stock_transfer.py) · [核对](../tests/test_lc_stock_transfer.py) · [结果](validation/lc_evidence_stock_transfer_20261225.json)

**直接拿掉投影会损失常规路径的精度。** 原投影使全部 480 个未改动的状态通过，无投影时其中 24 个超差。对 1,920 个调整期初货物的状态，无投影时超差总数下降，但每组都有新增超差。

三组 s=4 各取 long 的 32 条冻结历史，每条取 t=26、74、122、170、218。选点与残差无关。这些是第 256 节已经走过的路径。每个点保留原状态，另按锚点月产量的 1% 增减月初可售库存，各算调整与不调整金融头寸两种。每套规则在每个状态重算当期与全部 16 个后继。原条件、结算、经济余量沿用原门槛。

|ρ|常规点投影超差|常规点无投影超差|调整后投影超差|调整后无投影超差|调整后同时超差|
|---:|---:|---:|---:|---:|---:|
|0|0|9|78|37|12|
|+.5|0|10|53|41|10|
|−.5|0|5|9|22|1|

改变库存后，投影版有 140 个超差，无投影版有 100 个超差，只有 23 个重叠。移除投影后，117 个点恢复、77 个点新增超差。不能把两套规则各自成功的部分拼成一套通过的政策。两套共 4,800 次当期决策、76,800 个后继，经济余量均大于 .001317，结算误差小于 $7.1\times10^{-18}$。

接下来的数值问题是训练状态能否覆盖月初存量偏离。保持物理参数、经济方程和条件容差不变，将校正样本和测试状态分开，另验新训练的单一规则。

~~~powershell
foreach ($l in 'separate','plus','minus') {
    python -B -X utf8 -W error -u -m scripts.lc_evidence.stock_transfer --base "$base" --old "$old" --root "$night/交互A" --out "$night/存量迁移A" --label $l
}
python -B -X utf8 -W error -u -m scripts.lc_evidence.stock_transfer --base "$base" --old "$old" --root "$night/交互A" --out "$night/存量迁移A"
python -B -X utf8 -W error -m tests.test_lc_stock_transfer --local "$night/交互A" "$night/存量迁移A"
~~~
