# 422　末期劳动者无法继续借款时，滚动判断能接上几组

[预设](../references/lc_evidence_live_worker_20261225.json) · [求解](../scripts/lc_evidence/live_worker.py) · [独立约束核对](../scripts/lc_evidence/live_worker_verify.py) · [结果](validation/lc_evidence_live_worker_20261225.json) · [整体验算](../tests/test_lc_live_worker.py) · [分支测试](../tests/test_lc_live_worker_verify.py)

**六组中完成全期的从三组增至四组。** 原来三组合格的预测逐项不变。修复的一组提前一个月的四项联合误差为 1.078，仍高于零基准。

## 识别末期规则引起的失败

[第 419 节](419_lc_live_filter.md)中断的三组各有一个选中前缀遭拒，两种初值下都只在最后一层出现劳动者借款超额。劳动者原先吸收其他部门照目标消费之后的全部剩余，末期消费可能超出工资、继承资产及允许借款之和。

本节保留债务下限。在最后一层将金融部门完全执行消费目标的条件替换为

$$
\min\left\{\frac{B'_{W}-\underline B_W}{Y_0},\;
             \log(C_F/\widetilde C_F)\right\}=0 .
$$

劳动者的预算有余量时，金融部门仍按原目标消费。若劳动者借款恰到下限，金融部门可以在自身预算内多吸收资源。末期劳动、商品与债券清算均须满足。劳动者和生产者的动态债券条件仍要求内点，下游保留[第 413 节](413_lc_live_credit.md)的互补条件。金融部门也必须通过抵押和财富检查。这里比较的是两种有限期末端规则，不能据此推断真实家庭或企业发生了违约。

## 原来中断的三组

每组原末层共 512 个实体状态。报告的余量为模型量纲。两种起点依次为原遭拒的迭代值和参考锚。

| 组别 | 触发月 | 原越界节点 | 原最小余量 | 采用新规则后 |
|---|---|---:|---:|---|
| 自由，16 个粒子 | 2025 年 3 月 | 178 | −0.03326 | 从锚重解的残差合格，但抵押余量和财富为负 |
| 近月，16 个粒子 | 2025 年 3 月 | 240 | −0.04408 | 两次重解最大误差分别约为 0.0292 和 0.388，均未收敛 |
| 近月，第二组 8 个粒子 | 2025 年 4 月 | 8 | −0.00317 | 从锚重解后 8 个节点恰好触限，随后完成全期 |

核对 694 个原来有效的前缀，按原方案重新加载全部继承量，重新检验修改后的末期条件。原预测共 204 个四项向量，全部复现。两种头寸合计重核 853,808 个包含抵押符号的分支。所有通过的树中，劳动者末期互补误差最大约 $1.14\times10^{-11}$。

| 全程完成组 | 提前两期联合 | 提前一期联合 | 提前一期现货方向 | 使用当月信息后方向 |
|---|---:|---:|---:|---:|
| 自由，第 1 组 | 1.043 | 1.092 | 3/14 | 9/14 |
| 自由，第 2 组 | 1.034 | 1.063 | 6/14 | 11/14 |
| 近月，第 1 组 | 1.052 | 1.105 | 3/14 | 8/14 |
| 近月，第 2 组 | 1.044 | 1.078 | 5/14 | 10/14 |

两组 16 粒子的中断不等于增加粒子会恶化解。种子也发生了变化。下一步先检验[抽样对历史信号分布的影响](423_lc_live_signal_sampling.md)。本节沿实际失败作修正，不能当作新样本验收。

## 复算

在有第 419 节见证的独立授权副本运行，`$study` 为工作稿根，`$live` 为其下 `实据校核_20261225`。若已生成全部新见证，去掉 `--solve` 仅复核。公开仓库仅对预设、程序及汇总运行便携测试。

```powershell
foreach ($i in 0,1) {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_worker --study "$study" --version A --archive "$live/劳动者末期A" --dest "$live/末期吸收A" --index $i --solve
  python -B -W error -X utf8 -m scripts.lc_evidence.live_worker --study "$study" --version B --archive "$live/劳动者末期A" --dest "$live/末期吸收B" --index $i
}
foreach ($v in 'A','B') {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_worker --study "$study" --version $v --archive "$live/劳动者末期A" --dest "$live/末期吸收$v"
}
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_worker tests.test_lc_live_worker_verify
python -B -W error -X utf8 -m tests.test_lc_live_worker_verify --local "$study"
```
