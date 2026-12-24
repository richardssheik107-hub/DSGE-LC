# 286　新校正能否覆盖最初的全部超差点

[原始压力检查](269_lc_inherited_inventory.md) · [原地址](277_lc_failure_rules.md) · [扩展校正](285_lc_wealth_stock.md) · [检查约定](../references/lc_evidence_failure_return_20261225.json) · [代码](../scripts/lc_evidence/failure_return.py) · [复核](../tests/test_lc_failure_return.py) · [结果](validation/lc_evidence_failure_return_20261225.json)

完成第 285 节的训练后，逐一取回第 277 节的原始失败地址。每组先从盘上读取同一份冻结系数，核对 16 个重合控制点的全部条件，再重算失败地址的当期和后继决策。用原表核对路径、月份、创新和存量试验编号，逐行重算 560 列残差的最大绝对值。

|s=4，ρ|旧版失败点|新候选仍超差|新候选原条件峰值 × 10⁹|
|---:|---:|---:|---:|
|0|878|0|1.592|
|+.5|476|0|1.982|
|−.5|42|0|1.028|

1,396 个已知超差点、22,336 个后继均完成重放。最小经济余量大于 .001321，结算误差低于 $7.09\times10^{-18}$，所有原条件低于 $10^{-8}$。三套候选的每套只用自己的同一份规则。没有按点混合求解结果。

本次按旧版失败地址选取。原 122,880 次试验中的其他 121,484 次没有在本节重新计分。不能把旧版的通过数加到本次通过数上，更不能据此说整个近似域已经通过。

~~~powershell
foreach ($l in 'separate','plus','minus') {
    python -B -u -X utf8 -W error -m scripts.lc_evidence.failure_return --base "$base" --old "$old" --root "$night/交互A" --source "$night/超差对照A" --bank "$night/资产存量A" --out "$night/原点复核A" --label $l
}
python -B -u -X utf8 -W error -m scripts.lc_evidence.failure_return --base "$base" --old "$old" --root "$night/交互A" --source "$night/超差对照A" --bank "$night/资产存量A" --out "$night/原点复核A"
python -B -X utf8 -W error -m tests.test_lc_failure_return --local "$night/超差对照A" "$night/资产存量A" "$night/原点复核A"
~~~
