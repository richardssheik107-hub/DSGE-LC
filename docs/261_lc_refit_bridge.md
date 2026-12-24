# 261　过渡期改为逐期拟合全部决策

[四层前瞻](255_lc_deep_bridge.md) · [训练和冻结](../scripts/lc_evidence/refit_bridge.py) · [重计](../scripts/lc_evidence/refit_bridge_read.py) · [独立重放](../tests/test_lc_refit_bridge.py) · [结果](validation/lc_evidence_refit_bridge_20261225.json)

重新拟合后，第 255 节最难的四个决策点回到容差内。但过渡预测器第一次独立决定产量、库存与资产的时点出现大范围失效。**128 条中仅 29 条完整通过。** 这里保留全部结果，便于区分拟合误差、初始状态偏移与真正的经济约束。

## 改动范围

高库存初始条件与第 244 节完全相同。保留投影 R6 出口、同一份 t=20 末端预测器、基准曲线与第 3 至 19 期的基底。每期重新求解整组 26 维决策，直接拟合它们与基底的差。第 3 至 9 期使用逐期二次式，第 10 至 19 期使用原稳态六阶近似的 960 项稀疏表示。从第 20 期起真实决策始终调用完整投影 R6。前瞻恢复到第 244 节统一的三层上限。

- 训练状态按旧开局的三期决策和确定性曲线传播，种子 202612252610。每期 6,144 个训练点，加上两次独立排列之差的 .12 倍扩展覆盖，排列使用种子加二。另用种子加一生成 256 个未扰动探测点。没有把验证失败状态、行情或调查数据放进训练。
- 对当前状态可分辨的坐标白化，奇异值相对阈值为 10⁻⁵，按方程误差梯度旋转。一次至五次项最多使用 23、20、18、9、5 维，最小二乘截断为 10⁻⁸。每层 1,437 至 1,995 列。重新求解开局，冻结整套政策。
- 六批旧创新原样重放，另以 202612250007 和 202612250008 新增两批。每批 16 条，沿途 t=3 至 119 共 14,976 个当前点，各有 16 个后继。开局树另核 4,881 个节点。任一超差均保留标志和后续检查。

## 误差在哪里

开局 t=0、1、2 都通过。t=3 展开的 4,096 个节点中有 3,032 个超差，t=4 固定抽取的 512 个均通过。抵押品符号可在内部控制预测中成对合并，4,096 个实际历史对应 512 个约化输入，不能当成 4,096 个互相独立的经济状态。

沿途 100 个超差点中，99 个在 t=3。另一个是 check2 的 2 号路径 t=13，生产方债券欧拉误差 1.0537123×10⁻⁸。全部 t≥20 的沿途点均满足原判据。树和路径中重复出现的历史没有合并计数。

第 3 期在原训练开局的 256 个探测点上，缩放后的预测器方程误差最高只有 2.78×10⁻¹¹。但实际开局已经按新过渡政策重求，两个起点产生的状态即使很近也可能沿窄方向偏离。下一步对同一批签名下全部 512 个约化输入复核两种开局，直接检验这个解释。

## 复算

沿用第 244 节的私档变量。每次均需全新的输出目录，训练和验证分进程执行。

```powershell
$parent = "$night/高库存回传A"
$src = "$night/全量回传A"
$prefix = "$night/全量路径A"
python -B -X utf8 -m scripts.lc_evidence.refit_bridge --base "$base" --root "$dir" --old "$old" --trial "$trial" --parent "$parent" --out "$src"
foreach ($k in 'paired','fresh','additional','unseen','new1','new2','check1','check2') {
    python -B -X utf8 -m scripts.lc_evidence.refit_bridge --base "$base" --root "$dir" --old "$old" --trial "$trial" --parent "$parent" --src "$src" --group $k --out "$prefix$k"
}
python -B -X utf8 -m scripts.lc_evidence.refit_bridge_read --src "$src" --prefix "$prefix" --out "$night/全量复核A"
python -B -X utf8 -m tests.test_lc_refit_bridge --local "$base" "$trial" "$parent" "$src" "$prefix"
python -B -X utf8 -m tests.test_lc_refit_bridge --replay "$base" "$trial" "$parent" "$src" "$prefix"
```
