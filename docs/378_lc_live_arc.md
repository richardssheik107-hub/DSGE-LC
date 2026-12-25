# 378　冲击幅度增加到一半附近，数值解向哪边延伸

[设计](../references/lc_evidence_live_arc_20261225.json) · [伪弧长延续](../scripts/lc_evidence/live_arc.py) · [核验](../scripts/lc_evidence/live_gates.py) · [14 个中间点](validation/lc_evidence_live_conditional_378_20261225.json)

[第 373 节](373_lc_live_continuation.md)在四期 16 号树上反复减小步长，仍不能按冲击幅度递增通过。为检查是否走到同一条解曲线的转向处，改用沿曲线的距离前进，允许幅度坐标回落。前两点来自同一套期末规则。每一层的控制、持仓和乘子各按该层节点数取平均平方，幅度坐标权重为 1。切向平面条件只参与数值求根，不替代经济条件。

|期末规则|第一步 $\lambda$|所查点最大 $\lambda$|下一步 $\lambda$|第七步 $\lambda$|
|---|---:|---:|---:|---:|
|劳动者调整|0.516265|0.516658|0.516449|0.513611|
|共同调整|0.516452|0.517019|0.516874|0.5140|

两套期末规则下的 14 点均满足当前幅度的条件方程、约束和账目，均未达到目标幅度 1。核验时按相应 $\lambda$ 还原所有 16 种下一期冲击，每点重查 9,360 个分支。两种终端处理都出现先增后降，说明强制以幅度为单调坐标会遗漏部分数值解。表中最大值只是在离散步上观察到的峰值。无法据此确定精确折点、排除其他路径或推出无限期无解。相同幅度下的双根检验见[第 381 节](381_lc_live_branches.md)。

~~~powershell
foreach ($who in 'worker','shared') {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_arc --run "$run" --local "$live/双标尺A" --parts 5 --folder "$live/延续树A" --out "$live/切线A" --closure $who
}
python -B -W error -X utf8 -m scripts.lc_evidence.live_gates --run "$run" --local "$live/双标尺A" --parts 5 --hedges "$live/仓量A" --folder "$live/切线A" --dest "$live/查树378A" --part 378
~~~

数据目录及复核方式同第 373 节。
