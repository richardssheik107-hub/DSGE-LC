# 256　六套生产与库存决策的长期复算

[经济条件](237_lc_joint_adjust.md) · [分式近似](243_lc_rule_coverage.md) · [同组比较](../scripts/lc_evidence/ratio_joint.py) · [独立复核](../tests/test_lc_ratio_joint.py) · [全部记录](validation/lc_evidence_ratio_joint_20261225.json) · [基准逐窗配对](validation/lc_evidence_ratio_pairs_long_20261225.json)

**六套分式政策在已检查的 120 个月和 240 个月两批路径上均通过原数值标准。** 这次可以对照同一批冲击下的生产与库存关系，无须删除旧版后段超差的路径。

每套沿用第 237 节独立求出的六阶系数、经济参数和锚点风险头寸。按第 243 节构造分式与 442 列投影，训练和验证分开，两种长度的检查不触发重训。每个当期状态和全部后继使用同一套政策。先核对两批的系数、分式、投影和训练指纹相同，再逐一核对实际创新、状态承接、计划传递、库存分账和未缩放方程。生产计划与库存相互作用的符号和强度均未调节。

## 沿完全相同的冲击重新起步

每组 first 为 16 条 120 月路径，long 为另 32 条 240 月路径，种子分别为 202612250001、202612250002。每条从确定性实物锚和该政策的风险头寸开始，首期 16 种符号各用一次或两次。各组共享相同的冲击序列。状态是各政策重新走出的结果。表内旧版列为超差决策点数，新版列为最大原条件绝对误差，单位为 $10^{-9}$。

|s|ρ|旧 120 月超差|R6 120 月峰值|旧 240 月超差|R6 240 月峰值|
|---:|---:|---:|---:|---:|---:|
|4|0|18|1.635|77|6.268|
|4|+.5|15|3.132|71|7.387|
|4|−.5|8|1.378|68|5.436|
|1|0|0|1.234|29|3.200|
|1|+.5|0|1.444|23|3.956|
|1|−.5|0|.822|24|2.231|

原条件最大容差 $10^{-8}$，结算检查容差 $10^{-12}$，经济余量须严格为正。共 57,600 个当期点、921,600 个后继，最小余量 .001304，结算峰值小于 $7.11\times10^{-18}$。合计 288 次完整路径运行，独立冲击设计只有两批，同一冲击在六组间配对使用。高库存起步、月初额外获得货物和超过 240 个月均须另验。

基准 s=4、ρ=0 的 240 月历史中，原来不合格的 77 点在这些路径的相同日期全部转为合格，未新增超差。384 窗四项相关的逐窗变化最大不到 $10^{-7}$。数值精度改善并未改变市场判断。第 237 节的 15 次变化比较在 R6 下仍是 0/480 与 0/2,304。更长市场样本、不同库存口径见第 265 节。

## 复算

先完成第 237 节的 G6 对照。第 262 节已生成的 R6 投影和 first 历史直接使用，缺少时按该节命令补齐。保留原始归档，复跑使用新的输出位置。各汇总命令首次封存时另带 --publish。下列测试核查已存档的相同字节及结果。

~~~powershell
$trial = "$night/交互A"
foreach ($s in 4,1) {
    foreach ($l in 'separate','plus','minus') {
        python -B -X utf8 -W error -m scripts.lc_evidence.ratio_paths --base "$base" --old "$old" --root "$trial" --s $s --label $l --design long --resume
    }
}
python -B -X utf8 -W error -m scripts.lc_evidence.ratio_pairs --base "$base" --old "$old" --root "$trial" --out "$night/财富长窗A" --horizon long
python -B -X utf8 -W error -m tests.test_lc_ratio_pairs --local "$old" "$trial" "$night/财富长窗A" long
python -B -X utf8 -W error -m scripts.lc_evidence.ratio_joint --base "$base" --old "$old" --root "$trial" --out "$night/六组分式A"
python -B -X utf8 -W error -m tests.test_lc_ratio_joint --local "$base" "$old" "$trial" "$night/六组分式A"
~~~
