# 287　用新候选自己走完 240 个月

[旧版长路径](256_lc_ratio_joint.md) · [冻结候选](285_lc_wealth_stock.md) · [原失败地址](286_lc_failure_return.md) · [计算](../scripts/lc_evidence/candidate_paths.py) · [独立复核](../tests/test_lc_candidate_paths.py) · [九次运行](validation/lc_evidence_candidate_paths_20261225.json)

**三套候选各自完成三条 240 个月路径，九次运行均通过原数值条件。** 本次只共享创新，不从旧路径取回中途的库存、价格或金融头寸。

三组均取 s=4。每组从自己的实物锚和风险头寸出发。第一条复用第 256 节 long 的第 21 号创新序列，因第 283 节该序列的后期状态在额外增库时出现超差而专门选择。另两条从新种子 202612250287 连续抽取。各组使用相同的三条序列，跨组比较是配对的。第 218 期也按自然路径运行，未额外加货。

当期决策和全部 16 个后继使用从磁盘加载的同一候选，逐期按已抽到的创新进入下期。没有修改政策，也没有在路径中回置状态。表中为全程原条件最大绝对误差乘 $10^9$。

|ρ|原 21 号序列|新序列一|新序列二|超差决策|
|---:|---:|---:|---:|---:|
|0|7.265|.881|1.616|0|
|+.5|8.638|.753|1.869|0|
|−.5|6.563|.673|1.437|0|

共 2,160 个当期决策、34,560 个后继、1,209,600 个原始检查值。经济余量始终大于 .001328，结算误差小于 $7.11\times10^{-18}$。九次运行只有三套不同的创新序列，不能将结果等同于旧版六组政策的完整长期检查。原市场对照和高库存开局仍分别对应第 256、266 节。

~~~powershell
foreach ($l in 'separate','plus','minus') {
    python -B -u -X utf8 -W error -m scripts.lc_evidence.candidate_paths --base "$base" --old "$old" --root "$night/交互A" --bank "$night/资产存量A" --out "$night/候选长程A" --label $l
}
python -B -u -X utf8 -W error -m scripts.lc_evidence.candidate_paths --base "$base" --old "$old" --root "$night/交互A" --bank "$night/资产存量A" --out "$night/候选长程A"
python -B -X utf8 -W error -m tests.test_lc_candidate_paths --local "$night/资产存量A" "$night/候选长程A"
~~~
