# 44　企业会主动留货，为什么价量仍不同向

2026 年 12 月 20 日 · 接续[排产与出货](43_lc_production_20261220.md) · [正式方程](06_equation_chain.md) · [原政策 D](42_lc_turn_20261220.md)

**先把两个问题拆开。** 原模型持有一吨库存需要承担仓储、资金和损耗成本，已有计算中预期售价收益补不上这些成本。如果今天的存货能省去明天临时赶货的费用，企业即使从空库出发也可能愿意留货。这个机制在一组单独重解的候选经济中得到数值验证。但该方案仍然预测价格和产量多半反向变化，与后段样本不符。暂不替换主模型，暂缓历史参数估计。

## 证据能支持到哪一步

|问题|观察与判断|
|---|---|
|涨价时，企业到底增产还是减产|[东拓的自产和委外](44a_lc_tolling.md)中，单位验收收入升 34.63%，自产增 67.69%，委外降 59.75%，合计降 4.33%。同一笔业务在生产场地和货主口径下可以方向相反。这是后于实测窗口的提纯案例。|
|能否用排产代表月初订单|[排产发布时间](44c_lc_schedule_clock.md)的 46 次预告里，44 次已进入目标月。它改善碳酸锂产量初报预测。控制同期磷酸铁锂预告后，它对下游产量额外改善约 0.055 个百分点，结果不稳定。|
|合同能否支持留货成本参数|[交付义务与权属](44b_lc_delivery_rights.md)中，两份合同普通迟交的 30 日费用按同价口径约 0.30%。即使各分支都能避免这笔费用，原 D 的零起点组仍至少差 4.70% 的存续货值。还缺实际替代采购和履约损失。|
|同时引入排产与提前交货会怎样|[36 组重解](44d_lc_operations_grid.md)中 20 组有库存且后段价量相关全为负。4 组价量相关转正，都依赖提前获知需求，库存全为零，价领先量仍为负。|
|正库存是否只是初始化造成|[高阶复核](44f_lc_operating_risk.md)中 10 号方案零起点首期会存下当月产量的 2.43% 至 2.91%。新抽取六条历史与五档库存配对，2,070 次逐期检查全部通过，后段合并相关约 −0.326。|
|打折计入冶炼厂库存能否解决差异|[实物库存](44e_lc_stock_shape.md)的水平和波动要求两个不相交的比例范围。调查地点不能直接决定可支配的吨数。|
|只提高冲击幅度够不够|[前后两窗的方差约束](44g_lc_variance_limits.md)表明，即使分别放大独立创新，在固定一阶响应、其余变化跨期正交的前提下，双窗平均方差占比的上界最高约 34.97%。这项约束不等于实测解释率。|

后段 2022 年 11 月至 2025 年 9 月的 34 次变化，以 CPI 平减现货与最新产量底表计，相关 +0.412。43 的 +0.482 用 29 个月、初报增速与排产预告对齐。库存复核的 +0.369 又限于 26 个月，使用简单产量增速。三者不能互换。

## 下一项需要辨别的关系

优先追踪同一家生产企业的原料货主、委外指令、实际自产、客户验收、月末成品权属和可售数量。按订单签订、加工、交付和验收的实际时间分开，检查终端订单变化能否同时解释价格先动与产量随后调整。把能在当月获得的排产预告用于观测，保留月前和月内的区别。若加入新决策机制，需先构造预算和资源平衡，再独立求解和验证。这里未调整正式方程、原始参数或历史资料。

## 复算

基线提交 `ddb346bd36e63bc3af35ecf9a2e2ceaa140a13cb`。代码与依赖的 LF 归一 SHA256 见每项验收记录。运行目录为仓库根。商业逐期值、原件、模型系数、逐状态残差、图册和表格均保留本地。公开环境可复核已登记结果及独立小例。全量实证重算需要本机已核验文件。下列命令使用新目录，遇到既有输出会停止。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -X utf8 -W error -m unittest tests.test_lc_operations tests.test_lc_stock_shape tests.test_lc_schedule_clock tests.test_lc_tolling tests.test_lc_delivery_rights -q
python -B -X utf8 -m scripts.lc_evidence.operations_share --solve
$base=Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$prior=Join-Path $base '生产决策_20261220'
$out=Join-Path $base '独立复算44'
python -B -X utf8 -m scripts.lc_evidence.operations_grid --folder "$prior/产量预期/核算" --out "$out/方案比较"
python -B -X utf8 -m scripts.lc_evidence.operations_audit --out "$out/分支复查"
python -B -X utf8 -m scripts.lc_evidence.stock_shape --operations "$out/方案比较" --dispatch "$prior/出货代理" --out "$out/库存形态"
python -B -X utf8 -m scripts.lc_evidence.operations_omit --base "$base" --folder "$out/方案比较" --out "$out/跨月约束"
python -B -X utf8 -m scripts.lc_evidence.operations_jets --out "$out/履约高阶" --order 6
python -B -X utf8 -m scripts.lc_evidence.operations_jets --out "$out/履约高阶" --order 7 --resume
python -B -X utf8 -m scripts.lc_evidence.operations_risk --folder "$out/履约高阶" --out "$out/高阶独立路径"
python -B -X utf8 -m scripts.lc_evidence.operations_start --folder "$out/履约高阶" --out "$out/异库存同冲击"
python -B -X utf8 -m scripts.lc_evidence.operations_flow --folder "$out/异库存同冲击"
python -B -X utf8 -m scripts.lc_evidence.operations_review --base "$base" --out "$out/初筛图册"
python -B -X utf8 -m scripts.lc_evidence.operations_supplement --out "$out/高阶图册"
```

44a 至 44c 的原件下载、独立复算指令分别见对应文档。初筛图册读取本地已登记的输入目录。不同数值库生成的文件若与原 SHA256 不符，先保留两个版本并对比系数和误差，不直接沿用本轮的通过结论。
