# 53、56　开机、改排和建设安排能把价量方向纠正多少

[设计与费用](52_lc_production_20261220.md) · [独立实现](53c_lc_operating_crosscheck.md) · [何时可合并改排费用](56c_lc_revision_identity.md) · [库存反例](56d_lc_inventory_switch.md) · [合同与货权](60_lc_contracts_20261220.md)

**产量对同月价格变化的反向关系可以翻转。最大变化出现在有效产能这一项。** 不过价格变化的持续性继续偏低，月度实际产量波动也远大于模型。下表先比较完整冲击下的局部非线性政策，再与相同时间窗的统计量对照。保留 E01–E40 及其原配置，以下均为独立候选机制。

## 一　同样的 32 组创新，不同的生产决策

各政策都从自己的合成锚与配套风险头寸出发。固定当期需求、单位投入成本、建设成本和抵押四项独立等概率符号，标准化创新乘各自的 0.01 载荷。共同种子 202612205301，32 条各 69 月的路径。所有模型均有 25% 提前一个月备货、第二批交期占比 25%、受托比例 50%。[R26](46g_lc_reserved.md) 直接用有效产能决定拥挤程度。[O114](../scripts/lc_evidence/operating_jets.py) 把有效产能、开机规模与单线负荷分开，同时对改变新开工量计费，开机弹性参数 0.75、调整系数 4、新开工调整系数 1。实际生产可偏离上月拟定的计划，偏离有费用。

[R116](../scripts/lc_evidence/revision_policy.py) 在 O114 上允许本月看到需求、投入与建设消息后改排，改排和执行偏差的单位费用系数相同。在抵押约束松弛且信息足以确定产量时，最优修订量为原计划与完工量的中点，有效偏离系数由 2.54977 降为 1.27489。只看到需求时不能套用此合并公式。三套政策各自求解和冻结，未把一套政策直接应用到另一套方程。

[同路径比较](validation/lc_evidence_common_seven_20261220.json) · [双窗口汇总](validation/lc_evidence_operating_markets_20261220.json) · [三工艺取数](54e_lc_line_aligned.md) · [全国预告窗口](47e_lc_plan_clock.md)

|全国窗口，28 次变化|当期价量相关|上期价格与本期产量相关|价格与产量波动比|同期为正的路径|
|---|---:|---:|---:|---:|
|历史月均价|0.429|0.411|1.319|一条历史|
|R26|−0.334|0.013|0.582|1 / 32|
|O114|0.139|0.314|0.951|29 / 32|
|R116|0.119|0.227|0.877|29 / 32|

以 2020 年 1 月为 0，取索引 35–62 的月度对数变化。先对同一路径在窗口内去均值，跨路径合并交叉积后再算相关。最右列才是逐路径单独算相关再计数。配对看，两个新候选相对 R26 的当期相关均为 32 条全提高。R116 比 O114 当期只在 9 条上更高，上期一条也没有。月内改排的作用表现在**哪一部分生产能提前看出**。当期相关中，计划贡献从 −0.017 变为 0.061，实际偏离贡献从 0.156 变为 0.059。两项以同一价格和产量波动乘积为分母。公开月报预告与企业内部计划仍有差别。

## 二　对准生产环节

|不含回收的三工艺，27 次变化|当期|产能贡献|利用率贡献|上期|产能波动比|价格持续性指标|
|---|---:|---:|---:|---:|---:|---:|
|调查与现货|0.464|−0.059 至 −0.022|0.486 至 0.523|0.416|0.159 至 0.198|0.486 至 0.487|
|R26|−0.331|−0.767|0.436|0.006|1.610|0.058|
|O114|0.147|−0.056|0.203|0.308|0.446|0.016|
|R116|0.123|−0.053|0.176|0.220|0.419|0.016|

取索引 37–63，价格按月均和 CPI 平减。产量对数变化等于有效产能与利用率对数变化之和，两项贡献用同一分母。调查的月产能暂对应模型的有效产能，调查利用率对应总产量除以月产能，不能直接区别开机线数和单线负荷。相对波动以产量变化的标准差为分母。价格持续性指标为当期与上期价格变化的协方差除以产量变化的方差。另算通常的一阶价格变化相关，实测约 0.274，三套政策约 0.169、0.018、0.020。

1. R26 中产能贡献 −0.767，足以抵消利用率的 +0.436。O114 中产能贡献缩到 −0.056。利用率贡献也**缩小**到了 +0.203，其中开机比例和单线负荷分别贡献 0.104 和 0.099。不能把方向翻转说成利用率对价格变得更敏感。
2. 新候选的产能贡献进入调查区间，产能波动比仍是调查上限的两倍以上，利用率贡献偏低。三组的产量变化标准差为 0.00458、0.00247、0.00263，历史为 0.11927 左右。合成冲击幅度未校准。三组各 32 条均没有一条同时达到调查的当期、上期相关、价格相对波动及价格持续性四个下界。
3. 两个窗口重叠，模型使用同一批创新，且比较对象来自前期方向筛查。这里的同向计数不能当作独立历史预测成功率。R26 到 O114 同时改变多项决策。分项记账不单独识别开机成本或建设安排的因果作用。

## 三　结果来自哪套政策

[六阶同路径](validation/lc_evidence_common_operations_20261220.json) · [月内改排 T6](validation/lc_evidence_revision_paths_20261220.json) · [开机 R7](validation/lc_evidence_operating_paths_20261220.json) · [逐期存货、生产与转移复核](validation/lc_evidence_operating_balances_20261220.json)

- 六阶多项式 T6 在共同路径中，R26 仅通过 2,205 / 2,208。R116 普通路径通过，另外在压力、34 月切换、54 月切换分别有 159、12、88 条记录超差。失败结果保留。
- 七阶 R7 使用消费比例重排和固定的三次结算代入。当前和 16 个后继一致调用同一冻结政策，原条件限值 $10^{-8}$，结算限值 $10^{-12}$。七阶记录内继承自 `common_operations.PLAN` 的英文备注提到 T6，仅描述前一组对照。七阶实际按 `common_seven.load` 中的 `Frozen(m, True)` 与 `order7.npz` 运行。两套归档分列。R26 仅核查共同组 2,208 条和早前 3 个失败点，未借用其他试验的压力通过率。
- O114、R116 各 6,709 条，含锚后 16 个分支、锚与三组起始库存、17 条压力、32 条共同历史和两组转向。全部满足原容差，组内最大原式残差分别为 $3.22\times10^{-10}$ 和 $3.39\times10^{-10}$ 以内。此处计的是检查次数，场景间可能重复。在指定路径第 0、34、68 期另核对 256 个两步分支。七阶逐个回放 R26 的 3 个与 R116 的 259 个六阶失败点，均过关。逐期实物与货权恒等式误差不超过 $1.12\times10^{-16}$。有限样本通过不保证所有可达状态通过。

## 四　复算

以下从仓库根目录读取已核验的建设安排、改排材料和 R26 六七阶文件。在本地另建空目录，保留已归档输出。若重建全部结果，可在新的工作稿里按下列命令生成同名目录。先按前文准备 `建设安排`、`联合开工改排` 等输入。原始版本校验会拒绝未知权重。

```powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = Join-Path $base '排产时点_20261220'
$r = Join-Path $e ('复核_' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -X utf8 -m scripts.lc_evidence.operating_jets --out "$r/产线政策" --order 7
python -B -X utf8 -m scripts.lc_evidence.revision_policy --out "$r/改排政策" --order 6
python -B -X utf8 -m scripts.lc_evidence.revision_policy --out "$r/改排政策" --order 7 --resume
python -B -X utf8 -m scripts.lc_evidence.revision_paths --folder "$r/改排政策" --out "$r/改排冻结"
python -B -X utf8 -m scripts.lc_evidence.common_operations --base "$base" --e "$r" --out "$r/同路径"
python -B -X utf8 -m scripts.lc_evidence.operating_paths --folder "$r/产线政策" --out "$r/产线冻结"
python -B -X utf8 -m scripts.lc_evidence.common_seven --base "$base" --e "$r" --name R26 --out "$r/参照七阶同路径"
python -B -X utf8 -m scripts.lc_evidence.common_seven --base "$base" --e "$r" --name R116 --out "$r/改排七阶冻结"
python -B -X utf8 -m scripts.lc_evidence.common_seven --base "$base" --e "$r" --name merge --out "$r/共同七阶"
python -B -X utf8 -m scripts.lc_evidence.operating_balances --base "$base" --e "$r" --out "$r/七阶货权复核"
python -B -X utf8 -m scripts.lc_evidence.operating_markets --e "$r" --out "$r/双窗正式核对"
python -B -X utf8 -m unittest tests.test_lc_operating_matched tests.test_lc_operating_policy tests.test_lc_operating_markets -q
```

独立开机、改排和库存检验的命令在各自页面。`matched` 只表示共同组覆盖，`complete` 只看相应路径及直接分支，历史失败点要另读 `replay`。若复算环境的浮点实现或版本不同，先核对系数与残差，不能把不匹配的指纹写回旧归档。
