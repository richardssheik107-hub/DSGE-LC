# 277　给定同一批超差状态，误差来自哪一步

[初始状态](269_lc_inherited_inventory.md) · [超差位置](276_lc_stock_support.md) · [设计](../references/lc_evidence_failure_rules_20261225.json) · [重放](../scripts/lc_evidence/failure_rules.py) · [核验](../tests/test_lc_failure_rules.py) · [汇总](validation/lc_evidence_failure_rules_20261225.json)

**投影在一部分库存外推点放大了误差。** 在已知超差的 1,396 点上，保留分式表达、移除投影时有 1,276 点恢复到原容差内。剩下 120 点仍未通过，其中 98 点在三套规则下都超差。单独替换一层近似无法消除全部误差。

## 同一状态，完整替换决策规则

从全部 122,880 次决策中，按原条件、经济余量与结算三项筛出全部失败地址。保存日期、试验组、路径和创新编号。重放时初始的 27 维坐标完全一致，每套规则自行生成当期决策、16 个后继状态及各自的下一期决策。独立核对 4,188 份原条件记录。没有按状态选择误差最小的一套当作解。

|s=4，ρ|投影 R6 超差|无投影分式超差|投影 G6 超差|三者均超差|无投影分式与 R6 原条件峰值之比的中位数|
|---:|---:|---:|---:|---:|---:|
|0|878|56|818|56|.336|
|+.5|476|64|392|42|.371|
|−.5|42|0|42|0|.485|

原投影分式重放全部复现。无投影分式仍然超差的 120 点都涉及生产企业债券欧拉条件，其中 6 点还涉及库存条件。投影 G6 最大绝对误差为 $2.336\times 10^{-7}$ 以下，量级更大。三个版本均有正经济余量，结算误差均小于 $1.11\times10^{-17}$。

此样本按旧版失败选取，无法判断替代规则会令多少原本合格的点新出错。[换一组未按误差选取的状态](278_lc_stock_transfer.md)检查这一点。

~~~powershell
foreach ($l in 'separate','plus','minus') {
    python -B -X utf8 -W error -u -m scripts.lc_evidence.failure_rules --base "$base" --old "$old" --root "$night/交互A" --folder "$night/期初存量A" --out "$night/超差对照A" --label $l
}
python -B -X utf8 -W error -u -m scripts.lc_evidence.failure_rules --base "$base" --old "$old" --root "$night/交互A" --folder "$night/期初存量A" --out "$night/超差对照A"
python -B -X utf8 -W error -m tests.test_lc_failure_rules --local "$night/期初存量A" "$night/超差对照A"
~~~
