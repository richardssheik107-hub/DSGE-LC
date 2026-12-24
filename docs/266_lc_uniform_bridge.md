# 266　高库存开局的过渡期统一使用逐期二次基底

[加深前瞻](255_lc_deep_bridge.md) · [逐期拟合](261_lc_refit_bridge.md) · [开局衔接](263_lc_opening_link.md) · [生成](../scripts/lc_evidence/uniform_bridge.py) · [汇总](../scripts/lc_evidence/uniform_bridge_read.py) · [复核](../tests/test_lc_uniform_bridge.py) · [逐期结果](validation/lc_evidence_uniform_bridge_20261225.json)

**同一高库存起点的 192 条历史在 120 个月内全部通过。** 其中 160 条复用第 263 节的创新，另外 32 条在这一版单独检查。原先那一条生产企业债券条件超差的历史已恢复，旧样本未新增失败。

## 哪一项改变了

初始可售库存增加半个月锚点产量，不扣等值金融资产。共同加工成本，调库系数 4、交叉项为零，起始符号编号 0，无额外降载，月度 16 种联合创新等概率。第 20 期起调用完整投影 R6。以下 t 从 0 计。

上版在 t=10 起由逐期二次基底改用截断的稳态六阶展开，随后叠加逐期预测修正。新版在 t=3 至 19 全程使用各期的二次基底和原定的投影拟合。二次基底随时点而变。原来供各期拟合的训练状态、列数选择、终端预测器、前瞻深度、t=3 的一次统一条件更新及所有经济参数保持原样。重算整个开局，当前和下一期按各自时点使用同一套冻结规则，没有针对失败路径施加额外修补。

每期 6,144 训练点，种子 202612252610，投影 1,437 至 1,995 列。训练外的缩放探测指标最大值由 $3.3744\times10^{-7}$ 降至 $6.6948\times10^{-8}$。探测指标针对预测器。最终是否合格按下面完整决策的未缩放原条件判定。

## 逐条检查

|检查对象|完整通过|原条件绝对误差峰值|
|---|---:|---:|
|原十批同样创新|160/160|7.530 × 10⁻⁹|
|新增 hold3，种子 202612250011|16/16|4.002 × 10⁻⁹|
|新增 hold4，种子 202612250012|16/16|2.587 × 10⁻⁹|

- check2 组的 t=13，16 条路径中最大原条件误差从 $1.0537\times10^{-8}$ 降至 $2.7422\times10^{-10}$。对比的是两次从起点重新运行的结果。
- 共 192 条不同的完整冲击序列。沿途 t=3 至 119 有 22,464 个当前点，逐个计算共 359,424 个一期后继。过渡期最大误差 $3.681\times10^{-9}$，全程最高值出现在 fresh 组 t=113。沿途最小经济余量 .001977，结算检查峰值 $2.132\times10^{-17}$。
- 另从开局检查 t=0 至 3 的 4,369 个节点和 t=4 的 512 个预定节点。4,881 个节点均通过，最大误差 $2.718\times10^{-9}$。这些节点和路径可以重合。
- 原标准为最大原条件误差不超过 $10^{-8}$，结算与迭代指标不超过 $10^{-12}$，经济余量严格为正。此前各版失败依次保留。192 条中有 160 条参与过迭代比较，不能全部视为事前未见的样本。验证不覆盖其他初始库存、资金筹措、冲击强度或任意日期突然出现的额外库存。

## 复核顺序

按第 244、261 节准备私有输入。记录中的 fit 是冻结拟合索引的 SHA256，索引还核对了逐期规则、开局和末端来源。首次归档只在汇总命令加 --publish。核对已有归档可直接从最后两条开始。--local 逐条检查保存的原始记录，--replay 重新装入规则和决策并复算后继，可在末尾追加单个组名分批运行。两个过程不改读入的政策。

~~~powershell
$dir = "$base/续期联合_20261223"
$trial = "$night/交互A"
$parent = "$night/高库存回传A"
$src = "$night/同基回传A"
$prefix = "$night/同基路径A"
python -B -X utf8 -W error -m scripts.lc_evidence.uniform_bridge --base "$base" --root "$dir" --old "$old" --trial "$trial" --parent "$parent" --out "$src"
foreach ($k in 'paired','fresh','additional','unseen','new1','new2','check1','check2','hold1','hold2','hold3','hold4') {
    python -B -X utf8 -W error -m scripts.lc_evidence.uniform_bridge --base "$base" --root "$dir" --old "$old" --trial "$trial" --parent "$parent" --src "$src" --group $k --out "$prefix$k"
}
python -B -X utf8 -W error -m scripts.lc_evidence.uniform_bridge_read --src "$src" --prefix "$prefix" --out "$night/同基统计A"
python -B -X utf8 -W error -m tests.test_lc_uniform_bridge --local "$base" "$trial" "$parent" "$src" "$prefix"
python -B -X utf8 -W error -m tests.test_lc_uniform_bridge --replay "$base" "$trial" "$parent" "$src" "$prefix"
~~~
