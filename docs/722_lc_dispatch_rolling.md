# 721–722　八个高库存后继解出后能否接回原决策

[原试验](670_lc_dispatch_renew.md) · [持仓投影](719_lc_dispatch_feasible.md) · [求解登记](../references/lc_evidence_dispatch_rolling_projected_20261229.json) · [续接规则](../references/lc_evidence_dispatch_rolling_review_20261229.json) · [公开结果](validation/lc_evidence_dispatch_rolling_review_20261229.json)

**八个后继均解出。接回原父决策后，两个抵押符号均未通过。** 这把高库存续期的数值问题分成了两个部分。在这组开端上，原来失败的四棵后继树已经可以各自满足六期条件。固定开端决策在新的延续价值下仍然超差。

## 原来的失败路径全部保留

固定 [655](655_lc_dispatch_warm.md) 高库存第 4 对开端（从零编号），保留 670 的 0–3 号原解，对其余四棵分别求解。金融部门债券行只在牛顿方向上使用对数形式。每步先投影三方持仓，维持原限额和净额为零，再计算状态转移。原始和缩放方程均参加验收。没有调整限额、分布、方程、开端、末期规则和 1e−8 门槛。

|后继|初始最大残差|接受步数|末次最大残差|B 档原方程复核|
|---|---:|---:|---:|---|
|4|0.985164|12|3.128e−12|通过|
|5|0.985207|12|1.745e−12|通过|
|6|0.984869|9|5.533e−12|通过|
|7|0.985031|10|1.444e−12|通过|

第 4 号沿用 719 已复核的第一步，计入上限 18 步。所有新方向完成串行区块核对。每棵树按两个继承抵押状态核对 1,198,368 条动态边及末端，计数含抵押状态的重复实物分支。四个新解使用 A 档生成，B 档重建开端并读取冻结控制复查，不将求解器退出本身当成验收。

## 接回父节点后的错误

先复算原父节点和原后继，再仅替换八个实物后继的首层控制，重新展开每种父抵押符号的全部 16 个分支。对照组两个符号都通过。替换后两个符号都出现 21 行原始误差超过 1e−8。原始峰值为 **0.01597854**，在生产商的债券欧拉条件（从 0 编号第 7 行）。缩放峰值为 **0.03468216**，在盐湖生产线的启用条件（第 23 行）。库存及期货最优性也有超差。不能据此把父节点失效全归到原先的金融部门债券行。

沿用 [635](635_lc_dispatch_renewal.md) 的共同权重必要条件，临时允许对 16 个分支使用任意共同概率，仅用于检验误差能否相互抵消。按每行原始与缩放两个条件中较严格的尺度，三条启用方程的最小最大偏差下界为 0.00287342，加入生产商债券行后为 0.00353210。单行分别换权允许零误差，并不意味着同一组权重能同时成立。原均衡检验始终使用原概率。

结论限于该高库存开端和固定父决策。尚未取得等长滚动一致的长期政策。这次不增加树深，也不将后继解用于替代原 22 个月的市场评分。

## 复算边界

以下私有复算使用 670 与 719 的已签开端及控制。`$base`、`$dest`、`$lab` 分别指原存量档、交付档和本轮工作目录。运行时固定 OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、OMP_NUM_THREADS 和 NUMEXPR_NUM_THREADS 为 1。已有结果时只运行 verify 和最后的接回检查。公开检查不需要私有目录。

~~~powershell
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_rolling_projected
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_rolling_review
foreach ($k in 4..7) {
    foreach ($op in 'run','verify') {
        python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_rolling_projected --base "$base" --root "$dest" --out "$lab/roll721" --k $k --workers 6 --action $op
    }
}
python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_rolling_review --base "$base" --root "$dest" --out "$lab/roll721"
Get-Content -Raw -Encoding UTF8 "$lab/roll721/parent.json" | ConvertFrom-Json | Select-Object -ExpandProperty bounds
~~~

另行登记的 723 开端复核已结束，五个候选月份的局部控制均触及两项边界，未列入主样本。724 的扩窗及 729 的单向限仓试验暂停派单，已开单元自然结束，残缺组不评分。
