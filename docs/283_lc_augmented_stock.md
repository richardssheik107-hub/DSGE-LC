# 283　把额外可售货纳入拟合能否减少误差

[原状态对照](278_lc_stock_transfer.md) · [拟合设计](../references/lc_evidence_augmented_stock_20261225.json) · [训练和重放](../scripts/lc_evidence/augmented_stock.py) · [独立复核](../tests/test_lc_augmented_stock.py) · [结果](validation/lc_evidence_augmented_stock_20261225.json)

**在同一批 1,920 个调整库存的状态上，超差从 140 次降到 4 次。** 只扩大训练的库存覆盖仍然不够。四次都涉及第 21 号路径的 t=218，且都发生在增加可售货一侧。路径与时点均从零开始计数。

## 只增加训练输入

保留第 256 节 s=4 三套分式基准。每组原训练为 32 条合成历史及配对反向创新，去预热后 5,632 行。取原训练第 51 期的 64 个状态，对每个状态施加第 269 节的四种 1% 库存及金融头寸变化。增加 256 行，合计 5,888 行。未加入第 278 节的状态或市场数据。

保持原投影方向、442 列基函数、截断准则和一次 Schur 校正，从未投影的分式重新拟合。旧校正不叠加。将三组分别保存，在新进程中用同一组冻结系数计算当期和全部 16 个后继。按每个状态的 560 列原始条件与账目、结算和经济余量判定。

|ρ|未调整超差 / 160|调整后旧规则超差 / 640|调整后新规则超差 / 640|新规则峰值 × 10⁹|
|---:|---:|---:|---:|---:|
|0|0|78|2|10.715|
|+.5|0|53|2|11.350|
|−.5|0|9|0|6.680|

四次均为生产企业的 E35 债券欧拉条件超出 $10^{-8}$。原 278 取点中经济余量均大于 .001317，结算误差低于 $7.1\times10^{-18}$。原地址保留在本机私档。复用已知测试集仅用于定位问题。

## 新种子短路径

每组另以种子 202612250283 从确定性实物锚及原风险头寸出发，16 条路径覆盖全部首期符号，随后独立抽取。使用新规则连续走 t=0 至 8，三组 432 次决策都通过。另在 t=2、8 分别从各自原状态重算常规及四种改动，480 次检查均通过，含 96 次常规重复。最高绝对残差低于 $5.59\times10^{-10}$。这个短期检查没有覆盖第 218 期附近的财富差异。[扩大金融状态范围](285_lc_wealth_stock.md)另记。

~~~powershell
foreach ($l in 'separate','plus','minus') {
    python -B -u -X utf8 -W error -m scripts.lc_evidence.augmented_stock --base "$base" --old "$old" --root "$night/交互A" --source "$night/存量迁移A" --out "$night/扩区拟合A" --label $l --train
    python -B -u -X utf8 -W error -m scripts.lc_evidence.augmented_stock --base "$base" --old "$old" --root "$night/交互A" --source "$night/存量迁移A" --out "$night/扩区拟合A" --label $l
}
python -B -u -X utf8 -W error -m scripts.lc_evidence.augmented_stock --base "$base" --old "$old" --root "$night/交互A" --source "$night/存量迁移A" --out "$night/扩区拟合A"
python -B -X utf8 -W error -m tests.test_lc_augmented_stock --local "$night/交互A" "$night/存量迁移A" "$night/扩区拟合A"
~~~
