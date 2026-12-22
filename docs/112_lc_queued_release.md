# 112　得知需求后分两个月兑现，能否同时解释库存和期现价格

[两期需求和决策](../scripts/lc_evidence/queued_policy.py) · [原式验证](../scripts/lc_evidence/queued_audit.py) · [合同账](validation/lc_evidence_structural_q_20261223.json) · [同窗结果](validation/lc_evidence_policy_calendar_q_20261223.json) · [当期兑现参照](validation/lc_evidence_policy_calendar_m_20261223.json)

**需求提早传到市场，能让当期涨价与期货升水同时出现，但未能稳定重现涨价时的厂库下降。** 在 15 个月、同一批 32 条历史中，两种工艺成本共同传递的设计达到四项方向。更换为 8 条独立历史或改用 11 个月，两种设计都没有保持四项方向。

## 需求到达与交货有两本日历

设 $u_t$ 是当月新到的需求消息，独立取正负 0.01，作用在最终需求权重的对数几率。记 $\rho=0.8$。需求状态满足

$$
z_t=\rho z_{t-1}+w_0 u_t+w_1u_{t-1},\qquad w_0+w_1=1 .
$$

按当月与次月的 3∶1、1∶1、1∶3 分别求解。未来兑现部分在当月已经知道；次月仍有新的独立消息。保持累计载荷，直接冲击的能量会随分配变化。不能把 0.01 理解为订单或实际用量增加 1%。另外三类创新及概率不变。

消息到来后企业决定本月产量、下月排产与新承诺。**这条需求消息的两个兑现日期与已签合同的两次交货分别建模**。合同的 75% 在下月交货，25% 在再下月交货。各批 25% 提前备货，计入保管费、存续损耗和当期加工差价，余量在交货月生产。[第 92 节的四笔付款](92_lc_dispatch_equilibrium.md)没有前移到同一时点。40 条路径每条有 67 批合同可完整对账，18 组共 48,240 批，最大付款差 $2.09\times10^{-17}$ 以内。合同结构与消息到达比例均为情景假设。

## 真实市场与六阶政策

按 [122 节](122_lc_target_precision.md)的第十交易日计算期现关系。数量统一为三工艺产量，库存取月内末次共同调查。设 $b=\log(F/P)$。以下依次为当月现货涨跌与产量变化、厂库变化、升贴水的相关，最后是当月升贴水与下月现货涨跌的相关。模拟采用同一组 32 条历史，各自在 15 次变动中去均值，再合并交叉积。其余设计均保留在汇总中。

|生产与时点|库存调整系数|价量|价库|同期与升贴水|次期与升贴水|
|---|---:|---:|---:|---:|---:|
|2024 年 6 月至 2025 年 8 月实测| |+.203|−.499|+.654|+.068|
|共同传递，当期兑现|1|+.182|−.776|−.244|+.423|
|共同传递，3∶1|1|+.115|−.382|+.148|+.414|
|共同传递，1∶1|1|+.094|−.026|+.527|+.433|
|共同传递，1∶1|4|+.156|−.056|+.518|+.481|
|共同传递，1∶3|1|+.133|+.036|+.580|+.513|
|差异传递，当期兑现|1|+.429|−.773|−.366|+.437|
|差异传递，1∶1|1|+.389|+.229|+.509|+.458|

共同传递为 `same_all`，差异传递为 `214_buffer`，后者同时改变相对加工成本曲率与矿价传递，不能归因于其中一项。库存调整系数还包括零。系数仅乘机动库存调整支出，不乘实物总库存。

### 为什么不按四项方向选一个模型

价量同向、价库反向、同期升贴水与涨跌同向且强于次期，这四个不等式在主批汇总中有两个正例。按单条历史分别看，两组各只有 4/32 与 5/32 同时满足。8 条新历史的同期减次期相关差变为 −.082、−.174。后者在理论一阶期望交叉积中的差约 −.000076，也接近零。不同路径反映的短样本波动比提高近似阶数带来的变化更大。

## 数值范围与复核

18 个独立六阶解按三种兑现比例、两种工艺设计与三档库存支出交叉构造。冻结后每套从锚检查 16 个冲击实现，并检查 32+8 条各 69 个月的路径，共 49,968 个决策点，每点显式计算全部 16 个后继。三处检查点另展开两期 256 个分支。原式最大残差 $4.081\times10^{-10}$ 以内，结算误差低于 $8.47\times10^{-18}$，最小余量 0.0013077 以上。保留原容差 $10^{-8}$ 与结算容差 $10^{-12}$。主批种子 202612205301，独立批 202612230301。

在 15 个月的主批路径上，将冻结规则与相同符号历史的一阶卷积逐条比较，18 组的价量相关变化最多 0.00027，价库相关最多 0.00069，当期减下期的相关差最多 0.00150。没有一条历史因阶数变化而改变四项同时成立与否。有限局部样本不能证明任意长历史可行。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = "$base/排产时点_20261220"
$d = "$base/供需与库存_20261222"
$n = "$base/夜间推进_20261223"
$run = "$n/复算_$([Guid]::NewGuid())"
# 使用新的空目录。完整复算需要实测资料以及第 106 节原政策和原始归档。
$keys = python -B -X utf8 -c "from scripts.lc_evidence.queued_policy import CASES; print(*CASES,sep=chr(10))"
foreach($k in $keys) {
  python -B -X utf8 -W error -m scripts.lc_evidence.queued_policy --key $k --out "$run/分期政策/$k" --order 6
  python -B -X utf8 -W error -m scripts.lc_evidence.queued_audit --key $k --root "$run/分期政策" --out "$run/分期冻结/$k"
}
python -B -X utf8 -W error -m scripts.lc_evidence.structural_check --kind q --base "$base" --e "$e" --d "$d" --root "$run" --out "$run/合同"
python -B -X utf8 -W error -m scripts.lc_evidence.policy_calendar --group q --root "$run" --out "$run/同窗"
python -B -X utf8 -W error -m scripts.lc_evidence.policy_calendar --group m --root "$n" --out "$run/原参照"
python -B -X utf8 -W error -m unittest tests.test_lc_queued_policy tests.test_lc_structural_check tests.test_lc_policy_calendar -q
```

[同窗计算](../scripts/lc_evidence/policy_calendar.py) · [归档与对账](../scripts/lc_evidence/structural_check.py)。只验证公开摘要时可执行 `python -B -m scripts.lc_evidence.policy_calendar --group q`。公开检查不重建私有政策。
