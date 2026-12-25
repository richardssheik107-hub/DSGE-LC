# 375　让零库存由持有决策产生

[方案](../references/lc_evidence_live_floor_20261225.json) · [求解](../scripts/lc_evidence/live_floor.py) · [独立验证](../scripts/lc_evidence/live_floor_verify.py) · [汇总](validation/lc_evidence_live_conditional_375_20261225.json)

**将机动库存的非负条件和原来的六项产能限制一起求解，6 号方案在两种闭合下都通过了五期检验。** 在第四期，4,096 条不同实物历史中有 32 条选择不留机动库存。所有这些节点都有受保护的实物货，不能由此推断企业仓库已经空了。

令 $I$ 表示履约及委托部分之外的机动库存，$g$ 为 E24 中当期边际成本减去按生产方消费贴现的未来边际收益。包含持有服务和调整成本两端的导数。对动态节点要求

$$
I\ge 0,\qquad g\ge 0,\qquad Ig=0.
$$

将原来的内点等式替换成零最小值条件，在同一组未知量里求解，原值和互补积分别重算。其余严格余量要求不变。对最后一层，约束的是既定终端库存规则与可行半轴之间的关系，不把终端投影当作经济上的主动去库。

|6 号方案|有未来决策的触零数|仅在叶端的触零数|结论|
|---|---:|---:|---|
|四期|0|32 / 4,096|原来的负库存被可行边界吸收|
|五期|32 / 4,096，均在第四层|1,311 / 32,768|相同时点有新的动态决策|

两种闭合的计数相同。四期叶端和五期第四层各有 32 个零，只有 16 个历史相同，见[逐节点分解](383_lc_live_zero.md)。五期末端仍依赖给定规则。

84 次求解记录包括直接法、失败和中间幅度。其中 30 棵达到完整目标并通过了 197,856 个完整一期分支的独立核算。1 号在本节复验到四期。11、16 号验证到三期，四期尝试未通过。它们沿延续路径的最后合格幅度坐标分别为 0.609375、0.515625，均不能当成目标结果。

## 本机复算

先完成[第 372 节](372_lc_live_cap.md)，两次核对的分区、线程和输出要求同该节。6 号原先算到四期再用 `--resume` 追加第五期，也可以在新目录直接运行到第五期。

~~~powershell
foreach ($who in 'worker','shared') {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_floor --run "$run" --local "$live/双标尺A" --parts 5 --base "$live/上限树A" --out "$live/库存底线A" --id 6 --closure $who --last 5
  python -B -W error -X utf8 -m scripts.lc_evidence.live_floor --run "$run" --local "$live/双标尺A" --parts 5 --base "$live/上限树A" --out "$live/库存底线A" --id 1 11 16 --closure $who --last 4 --continuation
}
python -B -W error -X utf8 -m scripts.lc_evidence.live_gates --run "$run" --local "$live/双标尺A" --parts 5 --hedges "$live/仓量A" --folder "$live/库存底线A" --dest "$live/查树375A" --part 375
~~~
