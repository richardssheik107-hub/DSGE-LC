# 126　订单逐月兑现与月内改排产能否解释四项市场关系

[同窗程序](../scripts/lc_evidence/policy_calendar.py) · [当期](validation/lc_evidence_policy_calendar_m_20261223.json) · [分线](validation/lc_evidence_policy_calendar_p_20261223.json) · [两期](validation/lc_evidence_policy_calendar_q_20261223.json) · [月内改排](validation/lc_evidence_policy_calendar_r_20261223.json) · [三期](validation/lc_evidence_policy_calendar_t_20261223.json) · [修订合同](validation/lc_evidence_structural_r_20261223.json) · [验证](../tests/test_lc_calendar_release.py)

**研究顺序可以收窄，但还不能按这批结果选参数。** 两套三期需求设计在较长窗口两批模拟里都得到价量正、价库负、升贴水与当期涨跌正相关、且该相关超过与次期涨跌的相关。换成前 11 个月，在第二批中最后一项不再成立。数值误差已小到可以把主要差距定位到机制或观测问题。

## 先固定比较对象

- 7 组共同开工的工艺设计 M，7 组分线开工 P，18 组两期需求 Q，18 组月内排产修订及尺度对照 R，16 组三期需求 T。M 中包括两个使用相同总量系数的额外工艺分配标签。共 66 个设计，对应 64 个不同系数文件。各组在合成参数、四维等概率符号上求解，均沿用已冻结的规则。
- 每组从确定性锚检查 16 个当期实现，另有主批 32 条和第二批 8 条各 69 个月。主批共同种子为 202612205301。第二批分别为 M、P 的 202612230103，Q、R 的 202612230301，T 的 202612231251。不同种子的历史不能按行配对。
- 第 53 至 63 或 67 期（均从 0 起算，含两端）分别对应 2024 年 6 月起 11 或 15 次变化。第 68 期给最后一个次期涨跌。实测价格按第十交易日、次月合约及既定实际价格口径，产量为锂辉石、云母、盐湖三工艺合计，厂库取同源月内末次调查。保留月表作为另一口径。每条模拟历史先分别去均值，合并交叉积后标准化。实测仅一条短历史。

## 订单传递与改排产是两个环节

合同签订、定价与备货交付仍按原有安排。这里改变的是最终需求新消息的兑现速度，以及企业在原定计划和当月完工之间能否另调一次产量。记新消息为 $u_t$，取正负 0.01。三期设计按

$$
z_t=0.8z_{t-1}+w_0u_t+w_1u_{t-1}+w_2u_{t-2}
$$

兑现同一条消息。比例为 1∶2∶1、1∶1∶1、3∶2∶1、1∶2∶3，按权重之和归一。1∶2∶1 的当期载荷为 0.0025，后面两期的直接载荷为 0.005、0.0025，另有状态自身的持续性。它们不是三笔独立订单，也不能把需求权重的对数几率变化当成实际订单增幅。

在 R 组的完全知情分支，原计划 $S$、中间修订量 $R$、实际产量 $Q$ 产生的调整支出为

$$
\frac{k}{2}[(R-S)^2+(Q-R)^2].
$$

若制定中间计划时已知 $Q$，则 $R=(S+Q)/2$，有效曲率减半。锁定计划的对照仍为原曲率。这项消元逐次核对当前点及后继，不能直接套给只掌握部分消息的企业。R 组两期权重有 3∶1、1∶1、1∶3。按和归一保持消息累计直接影响，按平方和开根号归一保持输入项方差。比较锁定和修订时可用相同的方差口径，按和归一的锁定对照则在 Q 组中。

## 方向和强度分别看

表内均为相关。价、量、库指对数月变化，升贴水指 $\log(F_t/P_t)$。同期与次期分别表示升贴水和当月、次月现货涨跌的关系。表内模拟用 15 次变化的主批。末列是 32 条中逐条同时满足四方向的条数。

|共同传递下的设计|价量|价库|同期|次期|量库|四方向同时满足的条数|
|---|---:|---:|---:|---:|---:|---:|
|实测|.203|−.499|.654|.068|.239|—|
|M 当期|.182|−.776|−.244|.423|−.134|0|
|Q 1∶1，库存调整 1|.094|−.026|.527|.433|.090|4|
|R 1∶1，改排，按和|.058|−.111|.448|.446|.245|1|
|R 1∶1，改排，按方差|.321|.105|.502|.463|.099|2|
|R 1∶1，锁定，按方差|.307|.177|.515|.442|−.070|2|
|T 1∶2∶1，库存调整 1|−.027|.050|.668|.477|.341|5|
|T 1∶2∶1，库存调整 4|.050|−.100|.608|.559|.416|4|
|T 3∶2∶1，库存调整 4|.019|−.107|.490|.447|.486|3|

只看同期会漏掉一个关键问题。T 的 1∶2∶1、调整系数 4，主批同期与次期仅相差 .048，实测相差 .587。第二批长窗差为 .014，短窗变成 −.030。改成差异成本传递并保留 1∶2∶1 和系数 4，长窗主批价量升至 .429，价库却变成 +.205。

|合并统计同时满足四方向|11 次变化|15 次变化|
|---|---:|---:|
|主批|2/66|5/66|
|第二批|0/66|2/66|

主批长窗的其余三组是 Q 的 1∶1、调整系数 1 与 4，以及 R 的 1∶1、按和归一并改排。全部四个比较交集为空。各设计和历史高度重复，计数只用于追踪分歧。对厂库统计、期货容量、月内报价还需分别检查。

## 数值审核与复算

共 183,216 个当前决策点，逐点检查 16 个一期后继，即 2,931,456 个分支。当前原条件峰值低于 $9.69\times10^{-10}$，结算误差低于 $1.06\times10^{-17}$，最小可行余量大于 .00128。另在指定路径第 0、34、68 期展开两期，直接条件最大误差低于 $3.64\times10^{-13}$。各设计所有批次均通过原有数值门槛。按相同冲击逐条比较一阶和六阶，四项方向及次期相关的合并系数最大差不超过 .00541。个别路径的符号仍有变化。两次独立汇总的表与摘要哈希一致。

[两期](112_lc_queued_release.md)与[分线](118_lc_independent_plants.md)保留前几组的来源和命令。以下给出新增部分。不要在已有政策目录中重跑。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = "$base/排产时点_20261220"
$d = "$base/供需与库存_20261222"
$n = "$base/夜间推进_20261223"
$run = "$n/复算_$([Guid]::NewGuid())"
foreach ($k in (python -B -c "from scripts.lc_evidence.queued_revision import CASES;print(*CASES,sep='\n')")) {
  python -B -X utf8 -W error -m scripts.lc_evidence.queued_revision --key $k --root "$run/修订政策"
  python -B -X utf8 -W error -m scripts.lc_evidence.queued_revision --key $k --root "$run/修订政策" --out "$run/修订冻结/$k"
}
foreach ($k in (python -B -c "from scripts.lc_evidence.three_month import CASES;print(*CASES,sep='\n')")) {
  python -B -X utf8 -W error -m scripts.lc_evidence.three_month --key $k --out "$run/三期政策/$k" --order 6
  python -B -X utf8 -W error -m scripts.lc_evidence.three_month_audit --key $k --root "$run/三期政策" --out "$run/三期冻结/$k"
}
python -B -X utf8 -W error -m scripts.lc_evidence.structural_check --kind r --base "$base" --e "$e" --d "$d" --root "$run" --out "$run/结构归档/r"
foreach ($k in @("r","t")) {
  python -B -X utf8 -W error -m scripts.lc_evidence.policy_calendar --group $k --root "$run" --out "$run/同窗政策/$k"
}
python -B -X utf8 -m unittest tests.test_lc_calendar_release -q
```
