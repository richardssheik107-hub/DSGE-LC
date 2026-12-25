# 318　加密近似在期初库存压力下是否更可靠

[既有输入](269_lc_inherited_inventory.md) · [新规则](317_lc_sc_rich_read.md) · [网格重算](../scripts/lc_evidence/sc_rich_grid.py) · [独立复查](../tests/test_lc_sc_rich_grid.py) · [结果](validation/lc_evidence_sc_rich_grid_20261225.json)

**不以加密规则替代第 293 节的扩大覆盖基准。** 在 20,480 个相同的输入上，第 269 节这一组原有 878 个超差，第 293 节全部通过。第 317 节加密规则有 14 个超差，都在最早的 878 个点中，最大原始残差 1.6217e−8。

|时点，0 起算|输入条件|第 269 节|第 293 节|第 317 节|
|---|---|---:|---:|---:|
|86|日期内共 2,048 点，加密版超差出现在期初可售货减少稳态月产量 1% 的情景|64|0|8|
|102|日期内共 2,048 点，加密版超差出现在期初可售货增加稳态月产量 1% 的情景|142|0|6|
|其余八个日期|16,384 点|672|0|0|

14 个点均有 E35.bond_euler_F 超差，缩并条件给出同一个峰值，未重复计数。原有判据和输入保持不变。三套政策的原始输入、每个分支、每列条件及现金和可行余量均保留本地。该检查和第 317 节的连续模拟各自计数。

## 输入和对照

保持[第 269 节原始库存网格](269_lc_inherited_inventory.md)的地址与取值。10 个日期，每个日期 16 条历史、16 个当前符号与 8 种期初条件。可售库存按稳态月产量的 0.5% 或 1% 增减，各带或不带资金划转。计算期初时点的原始条件时仍用同一套冻结规则给出所有后继。分成三批仅为并行计算，按原日期序列合并，不对结果排序选点。

每月表中的 before、remained、new 都相对于第 269 节原有规则。该规则在此组 20,480 个点中有 878 个超差。[第 293 节](293_lc_sc_repeat.md)同组已降到零，因此与第 293 节比较时，任何超差都算数值退步。第 317 节规则的训练没有追加这些验证点。已知压力地址只能作为回归检查，不能用来代表实际状态的出现概率。

~~~powershell
foreach ($i in 0,1,2) {
  python -B -u -W error -X utf8 -m scripts.lc_evidence.sc_rich_grid --source "$night/期初存量A" --out "$day/高阶压力A" --fit "$day/高阶投影A" --base "$base" --old "$old" --night "$night" --shard $i
}
python -B -u -W error -X utf8 -m scripts.lc_evidence.sc_rich_grid --source "$night/期初存量A" --out "$day/高阶压力A" --fit "$day/高阶投影A" --prior "$day/存量A" --dest "$day/高阶压力复核A"
python -B -X utf8 -W error -m tests.test_lc_sc_rich_grid --local "$night/期初存量A" "$day/存量A" "$day/高阶压力A" "$day/高阶投影A" "$day/高阶压力复核A"
python -B -X utf8 -W error -m tests.test_lc_sc_rich_grid
~~~

三个分片可以并行写入同一新目录的不同子目录。汇总需要全部完成。沿用第 317 节路径设置，首次公开汇总在计算命令后加 --publish。
