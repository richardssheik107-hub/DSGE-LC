# 263　训练时的开局与冻结后重求的开局

[上轮异常](261_lc_refit_bridge.md) · [统一计算规则](../scripts/lc_evidence/opening_link.py) · [验证](../scripts/lc_evidence/opening_link_read.py) · [独立复算](../tests/test_lc_opening_link.py) · [结果](validation/lc_evidence_opening_link_20261225.json)

第 261 节 t=3 的超差与开局状态有关。以同一个近似函数在训练开局与重新求解后的开局检查，最大状态坐标差为 0.0004821，但约化方程超差从 0 个升到 379 个。对整个 t=3 采用一次条件更新后，开局树通过。沿途 t=13 仍有一次生产方债券条件超差。

## 交接检查

对每一种开局展开所有联合创新，抵押品对相同的约化决策成对处理，保留 512 个约化状态。这一步只比对 26 个未缩放的约化方程。把状态固定，在同一输入上分别计算未经更新的预测和统一的一步更新。更新使用 t=3 中心处的复步雅可比和 t=4 固定政策的条件残差，全部当期状态均执行一次，既无阈值切换也不使用未来实现值。

|产生 t=3 状态的开局|直接预测超差数|最大残差|加一步后超差数|最大残差|
|---|---:|---:|---:|---:|
|原训练开局|0|2.0211e−11|0|1.6465e−13|
|第 261 节重求的开局|379|1.8715e−8|0|2.8433e−10|
|本次联立重求开局|379|1.8717e−8|0|2.8435e−10|

然后从 t=0 开始，按这套规则重求 73 个开局决策并冻结。t=2 的后继和 t=3 的当期决策均调用同一次条件更新。t=4 起的函数保持不变。保存的完整开局树内，t=0 至 3 的 4,369 个节点及 t=4 固定抽查的 512 个节点均通过原始条件、结算与可行性检验。与上表的约化检查分开计数。

## 全程检验

- 同一批 128 条冲击历史的全程通过数由 29 条升至 127 条。原先在 t=3 超差的 99 条在该日期都恢复正常，其中一条在 t=13 仍失效。
- 另外两批各 16 条，以种子 202612250009、202612250010 生成，32 条都通过。峰值分别为 3.141e−9 和 6.996e−9。
- 共 160 条 120 月路径，沿途 t=3 至 119 的 18,720 个当前点逐一重算 16 个后继。唯一超差仍为 check2 第 2 号路径 t=13，原始条件 E35 生产方债券欧拉误差为 1.05371505e−8，可行余量 0.001996。继续保留这个反例。前两批新样本通过不足以取消先前失败。

从第 10 期起，过渡期预测使用截断的稳态六阶展开作为底座。第 261 节独立训练探测值在这里上升。进一步将这一次基底切换单独拿出来检验，仍使用同一套经济参数与价格结算规则。

## 复算

```powershell
$parent = "$night/高库存回传A"
$refit = "$night/全量回传A"
$src = "$night/首期衔接A"
$prefix = "$night/衔接路径A"
python -B -X utf8 -m scripts.lc_evidence.opening_link --base "$base" --root "$dir" --old "$old" --trial "$trial" --parent "$parent" --refitted "$refit" --out "$src"
foreach ($k in 'paired','fresh','additional','unseen','new1','new2','check1','check2','hold1','hold2') {
    python -B -X utf8 -m scripts.lc_evidence.opening_link --base "$base" --root "$dir" --old "$old" --trial "$trial" --parent "$parent" --refitted "$refit" --src "$src" --group $k --out "$prefix$k"
}
python -B -X utf8 -m scripts.lc_evidence.opening_link_read --src "$src" --prefix "$prefix" --out "$night/衔接统计A"
python -B -X utf8 -m tests.test_lc_opening_link --local "$base" "$trial" "$parent" "$refit" "$src" "$prefix"
python -B -X utf8 -m tests.test_lc_opening_link --replay "$base" "$trial" "$parent" "$refit" "$src" "$prefix"
```
