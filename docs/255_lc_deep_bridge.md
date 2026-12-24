# 255　把过渡期前瞻从三层加至四层

[三层版本](244_lc_ratio_bridge.md) · [政策](../scripts/lc_evidence/deep_bridge.py) · [重计](../scripts/lc_evidence/deep_bridge_read.py) · [独立计算](../tests/test_lc_deep_bridge.py) · [逐期记录](validation/lc_evidence_deep_bridge_20261225.json)

第四层解决了上一组在第 17 个月的超差。但另一组全新历史沿同一条路径出现四次超差，分别集中在投资与债券条件。**总计 95/96 条走完 120 个月且符合原标准，不能按全数通过报告。**

## 先固定验证方式

复用第 244 节同一份开局、过渡预测器与 t=20 起的投影 R6。对任意 t 与任意允许的输入状态，前瞻深度统一取 $\min(\max(0,t-4),4,20-t)$。由此 t=8 至 16 比原来多一层。t=7 的当期决策未改，检查残差时要用 t=8 新的后继，所以可能从 t=7 起变化。旧四组 t=3 至 6 的原始摘要逐日一致。开局 4,881 个历史节点逐日摘要不变，前三期的 73 个约化决策也逐项相同。

复用原四批创新，增加两批独立历史，种子分别为 202612250005 和 202612250006。每批 16 条，每条 t=3 至 119 逐期重算全部 16 个后继，共计 11,232 个当前点、179,712 个一期后继评价。按全部原条件最大绝对值不超过 10⁻⁸、最小可行余量严格为正、结算与迭代指标不超过 10⁻¹² 判定。所有超差和后续记录均保留。

|批次|通过数|最大原条件误差|
|---|---:|---:|
|paired|16|7.5831e−9|
|fresh|16|7.5296e−9|
|additional|16|5.5833e−9|
|unseen|16|9.3415e−9|
|new1|16|6.2776e−9|
|new2|15|1.4780e−8|

unseen 在 t=16 的最大误差从 1.02094e−8 降到 3.72883e−10。new2 第 10 号路径在 t=7、9、11、13 的误差分别为 1.13447、1.31982、1.47800、1.31689 乘 10⁻⁸。前两期投资最优条件超差，后两期生产方债券欧拉式超差，t=11 还伴随投资条件超差。四个点的可行余量均大于 .00199。所有 t≥20 的远期部分通过。继续加深前瞻会快速增加分支数，下一步直接检查生成过渡期决策的预测器。

## 复核

沿用第 244 节本地变量。独立复算以另一套递推计算内部预测、按实际分支核对当前和后继账本。可在 --replay 末尾加单个组名。

```powershell
$parent = "$night/高库存回传A"
$src = "$night/第四层A"
$prefix = "$night/四层路径A"
python -B -X utf8 -m scripts.lc_evidence.deep_bridge --base "$base" --root "$dir" --old "$old" --trial "$trial" --parent "$parent" --out "$src"
foreach ($k in 'paired','fresh','additional','unseen','new1','new2') {
    python -B -X utf8 -m scripts.lc_evidence.deep_bridge --base "$base" --root "$dir" --old "$old" --trial "$trial" --parent "$parent" --src "$src" --group $k --out "$prefix$k"
}
python -B -X utf8 -m scripts.lc_evidence.deep_bridge_read --parent "$parent" --src "$src" --prefix "$prefix" --out "$night/四层复核A"
python -B -X utf8 -m tests.test_lc_deep_bridge --local "$base" "$trial" "$parent" "$src" "$prefix"
python -B -X utf8 -m tests.test_lc_deep_bridge --replay "$base" "$trial" "$parent" "$src" "$prefix"
```
