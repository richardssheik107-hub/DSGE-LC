# 815　提前确定自营辉石到货，能否改善排产、发货和厂库

[登记](../references/lc_evidence_dispatch_arrival_trial_20261229.json) · [两档验收](validation/lc_evidence_dispatch_arrival_trial_20261229.json) · [企业证据](813_lc_dispatch_arrival_evidence.md) · [原料余额](814_lc_dispatch_arrival_probe.md)

**保留原 D。** 锁定下月可领用的自营辉石数量，能降低五窗合计的价格和升贴水损失，但每一窗的两期产量损失都上升。厂库、首月产量绝对误差和四项联合损失未过预设门槛。停止把单独提前锁定到货作为整窗修复方案。

## 和 D 相差哪一个选择

原 D 保留 E01–E40、分线与受托加工、订单分批、机动发货、自由库存、证券和原终端。下文只列候选的差异。企业可能提前锁单，证据没有保证全部订单都在指定月份准时足额到厂并验收合格。这里用极端约束考察时点作用，不估计锁定比例。原模型可随当期冲击调货。[814](814_lc_dispatch_arrival_probe.md) 已显示，若保持原有领用和预先加权锁量，在 13,824 条原两月历史上也没有用尽余料。这里进一步让生产、采购及其余决策共同调整。

用 $b$ 表示稳态月自营辉石用量，$A_t,U_t$ 分别为按 $b$ 计的可用到货和自营领用，$B_t$ 为期初余料相对一个基准月的偏差，$\rho_t$ 为料的影价。实物余料为 $b(1+B_t)$。保留

$$
B_{t+1}=B_t+A_t-U_t,\qquad
\rho_t+k_B B_{t+1}=E_t[M^I_{t+1}\rho_{t+1}] .
$$

原 D 的 $k_R(A_t-1)=\rho_t$ 继续用于根节点。第 0 至 2 层各父节点选择一个下月预约量 $R_t$，第 1 至 3 层的同父后继一律继承 $A_{t+1}=R_t$，用下列条件替换这些后继逐支自由调货的边际条件。

$$
E_t\!\left[M^I_{t+1}\{k_R(R_t-1)-\rho_{t+1}\}\right]=0 .
$$

后继的影价仍随状态而变。交叉核验 $k_R(R_t-1)E_t[M^I_{t+1}]=\rho_t+k_B B_{t+1}$。锁量不在预约当期付款。材料基础成本仍按使用计，当期调货和结存费用按实际到货重计，即 $b[k_R(A_t-1)^2+k_B B_{t+1}^2]/2$。生产商预算、金融方清算、后继债券与余料随之改变。未增加矿价远期、矿合同保证金或违约风险。第 3 层不向终端增订，保留原存料条件和工人闭合。

[实现](../scripts/lc_evidence/dispatch_arrival_model.py) 保留原控制第 22 列（从零起）作为 $\rho/k_R$。每个父节点在原 32 列后添加预约，子节点在 27 个状态后附带已预约的量。求解用 $A=(1-a)(1+v_{22})+aR$，只在 $a=1$ 验收新机制。$a=0$ 时用原生产商贴现权重给辅助预约赋初值，旧状态与分配逐项回归 D，不改原代码。$\rho$ 不再用于生成已锁定的实物到货。锁定量、实际余料、领用须为正，任何一个到边界都要另查互补条件。

## 数值与市场分开验收

先在 2025 年 8 月首对检查三处选择、三处继承的导数，复步与两种中心差分的最大差为 $3.03\times10^{-11}$ 以内。首次整对通过后才开放另 39 对。40 对回退 D 的分配、状态和残差合计峰值为 $2.47\times10^{-11}$ 以内。所有起点一步进入完整约束，各步内部用牛顿迭代，未用中间比例评分。

A 从原控制重解，B 从独立开端和已保存候选重放，两次市场提取一致。40/40 对，两个根抵押符号共 80 棵树，检查 5,840 笔预订与 748,800 条展开后继边。[静态账](../scripts/lc_evidence/dispatch_arrival_accounts.py) 和 [动态核验](../scripts/lc_evidence/dispatch_arrival_audit.py) 的最大误差 $9.324\times10^{-11}$，原门槛 $10^{-8}$ 与更严分项限制保留。四期有限树通过，未延长滚动边界。

按 2025 年 2、8、12 月与 2026 年 3、4 月五个首月等权。首月 768 个保留地址，连同同一历史的后继共 6,144 条两月路径。保留 2025 年 2 月扩样和 2026 年 3 月延后一层。两期能量评分沿用 [811](811_lc_dispatch_dependence.md)，实价、实产、厂库取相对共同基期的两期累计对数变化，升贴水每期取当日对数期现比，越小越好。每个窗口的原 D 与 811 逐项核对。

|指标|D|锁量|判断|
|---|---:|---:|---|
|两期四项联合|0.364590|0.364861|未改善|
|两期现货价格|0.186837|0.186023|改善|
|两期产量|0.120831|0.122129|五窗均变差|
|两期价量联合|0.253666|0.253593|未变差|
|两期厂库|0.260143|0.260704|未改善|
|两期升贴水|0.040508|0.040073|未变差|
|首月产量条件均值绝对误差|0.082854|0.083027|变差|

两个月四项同时同向仍仅 2026 年 4 月开端出现，原 32 条全部保留，新增 24 条。四项两月都在 0.01 以内的路径仍为零。按首月条件均值，四项同时同向与贴近均为 0/5。两期四项损失在 8 月、次年 4 月下降，另三窗上升。保留原方向命中不能抵消原定其他门槛的失败。另以全有序对的距离和重算，两档分别核对 644 个浮点项，最大差在 $5.56\times10^{-17}$ 以内。

## 从矿料到发货

五窗内首月最低实际期末余料由 0.9754 变为 0.9633 个基准月，次月由 0.9785 变为 0.9638。首月自营辉石到货在配对分支上的平均绝对改变量为 0.02273 个基准月，平均有符号变化为 −0.00484，领用变化为 −0.00272。这些是原料单位。

换成模型碳酸锂水平单位，首月自营辉石产出平均少 0.000178，受托辉石少 0.000006。云母与盐湖有部分补量，总实产少 0.000103。新订单少 0.000032，合同实提少 0.000014，机动出厂少 0.000067。厂门总发货少 0.000081，降幅小于实产，库存增量反而少约 0.000022。首月累库分支等窗占比从 6.56% 降至 5.31%。这是同一均衡的联动分解，不是逐项独立效应。

2025 年 8 月沿用 [708](709_lc_dispatch_routes.md) 的逐级事件。实价涨的分支仍占 62.5%，其中同时满足日均辉石增产的分支占全部的比例由 43.75% 降至 31.25%，再要求日均云母减产则由 6.25% 降至零。原先就未同时满足日均总量增加。锁量会改变可达到的工艺组合，但仅凭这组设定解释不了当月工艺替代。

## 复算

先按 814 保留两版原始签收。下列命令在同一受权目录中顺序执行即可，也可以按八个 lane 并行，每条 lane 先 A 后 B。公开环境只能运行最后两行。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$lab = Read-Host '联立复核私有目录'
foreach ($e in 'A','B') {
  python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_arrival_preflight --lab $lab --edition $e
  if ($LASTEXITCODE) {throw 'preflight'}
}
foreach ($e in 'A','B') {
  python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_arrival_trial --pilot --lab $lab --edition $e
  if ($LASTEXITCODE) {throw 'pilot'}
}
foreach ($k in 0..7) {
  foreach ($e in 'A','B') {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_arrival_trial --lane $k --lab $lab --edition $e
    if ($LASTEXITCODE) {throw 'lane'}
  }
}
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_arrival_report --lab $lab --edition A
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_arrival_report --lab $lab --edition B --publish
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_arrival_report
python -B -X utf8 -W error -m unittest discover -s tests -p 'test_lc_dispatch_arrival*.py'
~~~
