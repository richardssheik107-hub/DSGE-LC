# 373　沿需求和成本冲击幅度追踪四期均衡

[数值设计](../references/lc_evidence_live_continuation_20261225.json) · [求解](../scripts/lc_evidence/live_continuation.py) · [逐点核验](../scripts/lc_evidence/live_gates.py) · [30 次尝试](validation/lc_evidence_live_conditional_373_20261225.json)

**两个困难要分开处理。** 不带独立下游库存的 6 号在目标幅度能解出方程，但有末端负库存。带独立下游库存的 16 号沿当前路径只能走到中间幅度。两组都未通过此次完整目标检验。

以[第 370 节](370_lc_live_scale.md)的历史标尺为目标。只把需求和成本两项完整创新从 0.01 按同一个系数 $\lambda$ 向目标载荷移动，完整创新为 $0.01+\lambda(\sigma-0.01)$。需求仍分三个月兑现，成本当期进入。生产线约束、初始头寸和叶端近似按目标版本固定。各中间解仅用于提供下一次的数值初值，不能解释成重新校准的独立经济方案。

按预设从 0.125 开始，优先用最近两个数值可行解外推。遇到失败则把增量减半。步长选择中按原条件方差缩放资产定价差，最终仍按原单位和归一化的 $10^{-8}$、结算的 $10^{-12}$ 验收。每个四期档案有 585 个不同非末端状态，逐点恢复完整 16 分支并重算原始条件、6 项产能互补、收支和严格可行余量。

|方案|期末调整|尝试|数值合格|最后达到的 $\lambda$|主要障碍|
|---|---|---:|---:|---:|---|
|6|劳动者|5|5|1|首个不合格叶端机动库存约 −0.000829|
|6|共同|5|5|1|首个不合格叶端机动库存约 −0.000802|
|16|劳动者|10|4|0.515625|继续增至 0.53125 时原方程超差|
|16|共同|10|4|0.515625|相同一步再次超差|

库存以模型实物单位表示。下一步分别检验非负库存的最优条件和数值解的延伸方向。0.515625 仅为这套步长规则最后成功的点。

~~~powershell
foreach ($who in 'worker','shared') {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_continuation --run "$run" --local "$live/双标尺A" --parts 5 --id 16 6 --closure $who --last 5 --out "$live/延续树A"
}
python -B -W error -X utf8 -m scripts.lc_evidence.live_gates --run "$run" --local "$live/双标尺A" --parts 5 --hedges "$live/仓量A" --folder "$live/延续树A" --dest "$live/查树373A" --part 373
~~~

`$run`、`$live` 和单线程设置见第 370 节。程序只在四期目标通过后尝试第五期。复核再用四分区的 `双标尺B` 读取同一批原树，另存报告，比对 `audit.json` 哈希。
