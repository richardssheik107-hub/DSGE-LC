# 46　订单怎样变成产量，什么货可以卖

2026 年 12 月 20 日 · 起始提交 `d6123cfb6619edefc4ca1288eb01f9099e616a17` · [上一轮企业数据](45_lc_ownership_20261220.md) · [正式 E01 至 E40](06_equation_chain.md)

同样一次涨价，需求走强时工厂可以增产，成本上升时工厂反而减产。模型要解释真实市场，需要同时解释企业何时决定产量，合同货和客户货占用了多少产量，以及价格相对产量为何波动更大。本轮独立求解分批交货、受托加工和提前备货三个环节，保留正式模型、合成参数及原冻结结果。

## 一　三个问题推进到哪里

|问题|这轮能分清的内容|尚未解决的部分|
|---|---|---|
|谁决定产量|[分批交付](46a_lc_batch.md)区分本月接单、到期量和加工量。[合同资料](46m_lc_title_filing.md)说明企业产销统计可能含或不含加工。[加工识别](46f_lc_toll_identification.md)中 42 组局部解只对应 24 种总量设置。|是否按订单安排、谁拥有原料、谁操作产线是不同问题。自产也可能已经接单。还缺同一厂区交付量、受托和自产的月度拆分。|
|订单怎样传导|[高阶政策](46b_lc_batch_risk.md)中需求与成本创新都提高现货价，对接单、排产和产量的方向相反。[真实发布回放](46c_lc_forward_orders.md)中，上月磷酸铁锂实绩初报对下一业务月锂盐增速有少量信息，18 次平均绝对误差降低 0.270 个百分点。|[分期消息](46l_lc_batch_news.md)未能同时匹配先后次序。排产公告不能替代真实签单时间。[合同定价](46e_lc_lock_equivalence.md)还需区分锁价和套保。|
|零库存的经济含义|[实物分账](46g_lc_reserved.md)让机动货、已预付履约货和受托成品分别入账。90 个稳态中 36 个机动量为零。[货龄](46d_lc_stock_turnover.md)显示，即使总量可以配平，货权也可能有多种解释。|[27 个月调查核对](46h_lc_reserved_matching.md)中，44 号只放开订单量上限，仍有至少一个月无法覆盖调查库存的 57.11%。该差额取决于模型的交期、物量和统计假设，不能直接归为某一类库存。|

## 二　哪些结果通过了核验

- 9 号分批方案的七阶政策完成 2,976 个时点评价，包括普通路径和配对响应，原始条件峰值约 $1.07\times10^{-9}$。后段锚组价量相关为 −0.436，市场为 +0.412。数值精度达标与经济解释力分开判断。
- [同一批创新下的对照](46j_lc_frozen_stock.md)显示，44 号从正常路径就能遇到后继机动库存为负的状态。26 号常规 2,208 个时点全部通过，压力组仍有 59 个时点超差。[库存切换](46k_lc_switch.md)中即使把树加深到六期，更新后仍有 30/93 个点超过一阶门槛。均保留为实验方案。
- [实际波动与局部响应](46i_lc_dispatch_bounds.md)显示，在指定的后段窗口和固定载荷下，即使独立冲击的相对方差任意调整，42 个分批和 36 个物量下界为正的备货方案，其价格与产量波动比的期望矩上界仅 0.809，实测 1.373。只追求价量正号会遗漏这项数量级差距。

因此保留订单执行和货权分账逻辑，暂不把某一比例写进正式参数。下一步要用实际的可预告部分和产量意外核验价格路径，并分开处理财富远离锚时的金融残差和库存触底的互补条件。

## 三　复算

在仓库根目录运行，Python 3.11，单线程线性代数。每次另取新目录。代码旁的范围文件登记网络之外的计算设定、随机数、样本及分支规则。公开汇总保留输入与结果摘要指纹，私有政策、商业明细、图册及逐时点记录保留在本机。跨平台文件字节可能有别，需同时比较数值和指纹。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -X utf8 -W error -m unittest tests.test_lc_batch tests.test_lc_reserved_policy tests.test_lc_reserved_audit tests.test_lc_forward_orders tests.test_lc_stock_turnover tests.test_lc_dispatch_bounds tests.test_lc_lock_equivalence tests.test_lc_reserved_matching tests.test_lc_title_filing tests.test_lc_toll_identification -q
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_risk
```

上一命令依次打印两项联合检查结论，均为 `False`。以下是新目录完整重算政策、预期和压力路径的命令。复算不覆盖公开摘要。库存匹配、价格、发布时点、企业资料和其他专门检验的原件要求及重算命令见各分节。

```powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$d = Join-Path $base ('复算46_'+[guid]::NewGuid().ToString('N'))
python -B -X utf8 -W error -m scripts.lc_evidence.batch_grid --out "$d/分批线性"
python -B -X utf8 -W error -m scripts.lc_evidence.batch_jets --out "$d/分批七阶" --order 7
python -B -X utf8 -W error -m scripts.lc_evidence.batch_risk --folder "$d/分批七阶" --out "$d/分批冻结验证"
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_grid --out "$d/备货线性"
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_jets --out "$d/备货七阶" --order 7
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_risk --kind original --folder "$d/备货七阶" --out "$d/备货冻结验证"
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_guard --out "$d/备货敏感性七阶"
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_risk --kind support --folder "$d/备货敏感性七阶" --out "$d/备货敏感性验证"
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_risk --original "$d/备货冻结验证" --support "$d/备货敏感性验证"
python -B -X utf8 -W error -m scripts.lc_evidence.batch_news --out "$d/分期消息"
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_switch --out "$d/库存切换复核"
python -B -X utf8 -W error -m scripts.lc_evidence.reserved_lookahead --folder "$d/库存切换复核" --out "$d/切换树加深复核"
python -B -X utf8 -W error -m scripts.lc_evidence.batch_review --out "$d/研究图册"
```

图册依据公开汇总生成，集中展示分批响应和备货的稳态比较。完整压力边界以 46j 和 46k 为准。在本机以独立进程重读同一套系数，分批与备货两组线性表、三组冻结验证和分期消息共六个目录的 16 个文件逐字节一致，含失败状态。
