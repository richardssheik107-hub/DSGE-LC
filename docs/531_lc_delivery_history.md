# 531　把上期排产和头寸放回模型后，价量偏差缩小了吗

**产量方向有所改善，价格和库存仍然偏向同一方向。** 四组设定都能满足新增的四个先决条件。但按原有状态向前反推，上期的总资源仍不足以支付消费和生产等支出。当前结果用于判断应放开哪些初始状态。

[原起点](489_lc_delivery_arrival.md) · [原市场对照](519_lc_delivery_mechanisms.md) · [四条先决条件](../references/lc_evidence_delivery_closure_20261226.json) · [数值验收](validation/lc_evidence_delivery_closure_20261226.json) · [反推资源账](504_lc_delivery_prior_resource.md)

## 1　把先决条件与整段历史分开

第 489 节把月末厂库相对当月产量的比率乘以模型锚定产量。原有保护库存保持不变，超出锚的每一单位余额归入可售库存。初始计划、前一期期货报价和两笔独立持仓都给定。26 个不同的开盘乘四种设定，104 个情形都未满足排产条件。只查生产方与下游的持仓有 102 个未通过，计入金融交易者后为 104 个。

第 495 节保持这个厂库水平和其余继承条件，联立求解上期排产、报价、两笔持仓与四步树上的全部决策。104 个情形都满足新增条件。按全部抵押符号复核 15,575,040 个动态分支，最大原始残差约 $2.33\times10^{-11}$，最大缩放残差约 $3.15\times10^{-11}$，低于原定 $10^{-8}$ 上限。独立重读 A、B 两份资料，复核的是同一批解。

## 2　改变的是产量判断

下表按同一个 22 月窗口比较条件均值的方向。每格按第 489 节 → 第 495 节排列。产量按主口径和钢联分别计数。一次兑现与两月对半兑现使用各自的消息尺度。

|需求兑现、持仓|价涨量减月数|价格命中|主口径产量命中|钢联产量命中|主口径价量同时命中|钢联价量同时命中|
|---|---:|---:|---:|---:|---:|---:|
|当月，自由|22 → 6|11 → 11|6 → 14|8 → 12|2 → 7|4 → 5|
|当月，近月限量|22 → 9|11 → 11|6 → 11|8 → 13|2 → 5|4 → 7|
|对半，自由|22 → 9|11 → 11|6 → 11|8 → 13|2 → 5|4 → 7|
|对半，近月限量|22 → 12|11 → 11|6 → 12|8 → 12|2 → 4|4 → 6|

两组在这 22 个月都给出现价上涨。实际上涨只有 11 个月。每月允许任意共同权重也只能覆盖钢联 5 个月的价量联合幅度。在原概率下，主窗各组的联合误差仍大于使用同一时点排产等信息的直接基准。连续三个月沿同一条路径同时匹配现价、产量、厂库变化和期货升贴水方向，两种产量口径均最多 1/17 个窗口。部分方向命中增加尚不足以选定主模型。

[原条件的整窗计数](validation/lc_evidence_delivery_history_baselines_489_20261226.json) · [联合求解的整窗计数](validation/lc_evidence_delivery_history_baselines_495_20261226.json) · [方向与连续路径](validation/lc_evidence_delivery_signs_495_20261226.json) · [幅度与工艺](validation/lc_evidence_delivery_mechanisms_495_20261226.json) · [直接比较口径](../references/lc_evidence_delivery_news_score_20261226.json)

## 3　去库发生在内点

- **库存起点。** 22 个目标月、每组 7,424 个压缩的当期决策节点，两个版本都没有可售库存角点。四种设定的厂库均值都在 22 个月里指向下降。沿前一个目标月的解多走一步，18 对常规相邻月仍然全指向下降。同源的延迟月份和随后跨层的月份另列。
- **锚定对照。** 以第 489 节为准，保留全部首期创新和原持仓，只把开盘可售库存调回模型锚，分别求解四步和五步。每一深度的 32 对根均通过原式验算。初次决策到下一期的平均实物库存仍下降。四步树中，把观测余额换回锚后，四种设定的平均去库幅度都缩小。每种规则各有一个锚，重复对齐真实日期没有增加独立观测。此处改变了余额，不能据此推断客户货占比。
- **调节成本。** 对第 489 节的库存最优条件做恒等分解，将同一个当期库存变化项移到等式另一侧，库存相关项的相对份额由约 90% 变为约 79%。不能把其中一个数字当作调整成本的因果贡献。在价格、贴现权重和其余交易量固定的局部检验中，将本期和下期可售库存都设为期初量并重算紧急交付成本，88 个规则与月份组合的平均边际持有成本都为正。这项局部检查没有重新清算市场。
- **期限。** 另在原第 489 节最小、第 13 和最大覆盖率的开盘上延长一层。96 对四步和五步根全部复核。共 768 个压缩分支比较，现价、厂库和升贴水符号没有翻转，产量有 2 个分支翻转。开盘均值中有 1 个升贴水方向变化。范围只限三个预定开盘，尚未验证无限期延续。

[继承比较](../references/lc_evidence_delivery_inherited_month_20261226.json) · [库存分项](../references/lc_evidence_delivery_storage_terms_20261226.json) · [局部压力](../references/lc_evidence_delivery_storage_pressure_20261226.json) · [锚定方案](../references/lc_evidence_delivery_anchor_signs_20261226.json) · [余额与创新交叉](../references/lc_evidence_delivery_center_contrast_20261226.json) · [深度配对](../references/lc_evidence_delivery_horizon_audit_20261226.json)

## 4　成本与工艺分配

先加总各工艺产量再求工艺比，允许各月在同一组分支上任选共同权重，辉石相对云母的产量比变化仍有 10/10 个月在外界之外。第 518 节表明仅从自营调配的实物界限看，逐月都存在允许目标产量比的分支。

按第 409 节的两条外购成本代理，在原分支固定共同原料成本。当月与滞后一期分列，同月信息仅作事后比较。在两组开盘及每套规则内，跨月使用同一个 0 至 1 的传导比例，至多覆盖 2/10 个月。没有据此校准采购合同或改变冲击载荷。矿价、外购成本代理和实际领用成本是不同的对象。

[聚合界](../references/lc_evidence_delivery_route_aggregation_20261226.json) · [矿价时点](../references/lc_evidence_delivery_ore_sign_20261226.json) · [成本幅度](../references/lc_evidence_delivery_cost_pass_20261226.json)

## 5　前一期还差什么

在前置计划和头寸满足条件的 104 个情形中，工人预算单项没有排除任何一项。再要求**同一候选上的全体消费、生产和其他支出**同时可负担，104 项都被资源约束排除。这只适用于登记的候选和固定状态。

把这些候选全部保留作宽松的实物检查。对 26 个开盘允许逐月换分支、任意删去上期部分或全部预留货，再放宽为各月的整个区间。即使这样，两组仍分别有 9 对和 10 对月份的先后高低次序与调查相反。统一换算系数甚至统一单调映射都无法消除矛盾。此处只变动前一期统计口径，未改当期锚，也没有把已被资源约束排除的候选重复计数。

下一步把测量月份的生产、预算、履约和库存选择放回同一棵树中，区分固定存产比与固定模型库存水平，再用更早月份的观测独立验证。保留真实数据检验，暂缓正式估计。

[相邻月实物检验](../references/lc_evidence_delivery_prior_quantity_20261226.json) · [单调变换检验](../references/lc_evidence_delivery_prior_monotone_20261226.json)

## 复算

公开源码可运行 `python -B -X utf8 -W error -m scripts.lc_evidence.delivery_signed_release --family 495 --check`。授权环境以第 489、519 节已经复验的私有资料为输入。以下阶段仅适用于尚未生成对应结果的新目录。`$base` 是 `$study` 下保留第 489、519 节私档的子目录。加 `--preview` 可先打印所有实际子命令。使用已签收档案时跳过求解阶段，直接核对回执。

~~~powershell
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
foreach($s in 'closure','panels','previous','measurements','leaves','anchors','depth') {
  python -B -X utf8 -W error -m scripts.lc_evidence.delivery_replicate --study $study --base $base --stage $s
}
foreach($f in 489,495) {
  python -B -X utf8 -W error -m scripts.lc_evidence.delivery_signed_release --family $f --base $base --check
  python -B -X utf8 -W error -m scripts.lc_evidence.delivery_history_baselines --study $study --base $base --family $f --cost-signed-off
}
~~~

原始调查、成本、树、逐月账和完整误差表只在授权目录保留。重算若产生不同的数组或版本指纹，应独立存放并重新验收。旧回执不能自动转给新的解。
