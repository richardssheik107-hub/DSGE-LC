# 306　新种子下连续运行三百六十个月

[预设窗口](../references/lc_evidence_sc_fresh_20261225.json) · [生成](../scripts/lc_evidence/sc_fresh.py) · [复查](../scripts/lc_evidence/sc_fresh_read.py) · [独立核验](../tests/test_lc_sc_fresh_read.py) · [对应指纹](validation/lc_evidence_sc_fresh_read_20261225.json)

**扩大训练范围的基准在前 240 个月保持 32 条路径全部通过，延至 360 个月时 31 条通过。三种供给成本调整均未改善全程覆盖。** 旧组别保留[第 293 节](293_lc_sc_repeat.md)和[第 294 节](294_lc_sc_solution.md)的原始结果。此处换一整批符号，不继承旧标志。

|冻结政策|前 120 个月|前 240 个月|全 360 个月|首次超差月，1 起算|超差点数|最大原始残差|
|---|---:|---:|---:|---:|---:|---:|
|扩大覆盖基准，交叉项为零|32|32|31|285|1|1.1072e−8|
|提高加工斜率|32|32|31|285|1|1.1491e−8|
|提高调货斜率|32|32|29|270|16|1.9763e−8|
|两项同时提高|32|30|28|159|30|2.1573e−8|

每组各 32 条。种子 202612250306，从各自确定性实物锚与风险头寸出发。第一期遍历全部 16 种符号各两遍，其后独立抽取，四组共用。第 121 和 241 月接着上期状态运行。每步原始条件使用同一冻结政策和全部 16 个后继。保留完整失败轨迹。数值标准为残差不超过 1e−8、结算替代误差不超过 1e−12、所有可行余量为正。

在 46,080 个当期决策中，48 个点超差。按直接方程逐列查，48 个都有 E35.bond_euler_WID[1] 超限，调货和联合两组还各有一个点的 stock_interior 超限。raw_reduced 是缩并条件最大值，与原列重合。最小可行余量超过 0.00129，最大结算误差低于 7.11e−18。不能将这一结果归因于机时或原料实物耗尽。若输出的首个超差索引是 284，对应表中第 285 月。

## 沿用实测口径

每组从前 240 个月取 8 个互不相交的 26 月窗口，从后 120 个月取 4 个。起点由方案预先给出。每窗前 22 个水平用于[市场对照](299_lc_sc_market.md)，26 个水平用于[规模比较](301_lc_sc_limits.md)。同一历史内的窗口仍相关。实测样本已被用于此前诊断，仅模拟创新是新抽取的。

- 总计 1,536 个市场窗口，12 个含超差点，仍然保留。按主库存映射，六种产量定义下均无窗口同时进入四项相关各自的范围，也无窗口同时满足四项波动幅度。
- 先将调查产能增幅给到第 301 节的宽上界，再乘以这批模型里最强的辉石负荷增幅，得到的同比增幅仍低于 49%。这只是一项会计比较。不同工艺的同向程度另见[第 309 节](309_lc_sc_mix.md)。

## 复算

沿用第 293、294、299 节路径。每个新目录只生成一次。已有档案直接运行最后两条，重新生成公开摘要时在汇总计算后加 --publish。

~~~powershell
foreach ($l in "separate","line","ore","both") {
  python -B -W error -u -X utf8 -m scripts.lc_evidence.sc_fresh --base "$base" --old "$old" --night "$night" --supply "$day/重解A" --out "$day/加长A" --case $l
}
python -B -X utf8 -W error -u -m scripts.lc_evidence.sc_fresh_read --root "$day/加长A" --market "$day/市场窗口A" --out "$day/加长复核A"
python -B -W error -X utf8 -m tests.test_lc_sc_fresh_read --local "$day/加长A" "$day/市场窗口A" "$day/加长复核A"
python -B -W error -X utf8 -m unittest tests.test_lc_sc_fresh_read
~~~
