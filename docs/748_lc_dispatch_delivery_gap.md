# 748　冻结现货预测，换成交割终值会怎样

[登记](../references/lc_evidence_dispatch_delivery_gap_20261229.json) · [公开汇总](validation/lc_evidence_dispatch_delivery_gap_20261229.json) · [#739 同约映射](739_lc_dispatch_delivery_terminal.md) · [#710 算术均值定价](710_lc_dispatch_pricing.md)

## 期望对数与均值的对数

从 #656 已签 D 档案读出每个地址的当期对数现货、当期对数基差及后继对数现货的条件平均。先对地址等权，再对月份等权。现有档案的后继栏只有平均对数，11 个重叠窗口不能据此恢复逐地址的算术期望。#710 的全 22 个月按相同基差、月份及 1,856 个地址核对，但使用算术期望，单列如下。

|全 22 月，基点|现货变化项|模型对数基差|两项之差|
|---|---:|---:|---:|
|条件期望对数现货减当期对数现货|39.790|45.339|−5.548|
|条件算术期望取对数后减当期对数现货|54.817|45.339|+9.479|

这两种计算相差 15.027 个基点，减去同一基差后的符号也不同。第一行的差为条件期望对数现货减对数期货报价。E17 的水平溢价使用算术价格期望。原 #710 的水平溢价除以现货为 +9.532 个基点。

## 同一个预测对两个终点

锁定 #739 的 11 个自然相邻、前后都在原评分样本且有同约重构基准的窗口。用当月第十个交易日的次月合约为原报价，期初日期、同约映射和 D 的预测均保持固定。真实现货终点使用已签实价对数涨跌；交割代理终点在同一实际涨跌上加 log(D₁₁₆/P_E)。两端使用同一个前月价格和事后 CPI 变化。误差按实现值减预测计算。

|终点|平均误差|平均绝对误差|均方根误差|方向正确|
|---|---:|---:|---:|---:|
|第十日实价|+0.159|6.295|8.893|4/11|
|同约重构交割均价|−1.398|4.968|6.000|4/11|

前三列单位为对数百分点。换终点后逐月绝对误差 5 胜、6 负，两个月的实际终点涨跌方向改变。逐一删去一对，平均绝对误差差值仍为 −1.828 至 −0.364、均方根误差差值为 −3.289 至 −0.777 个对数百分点。令 b=log(D₁₁₆/P_E)、e 为原终点误差，则均方误差变化为平均 b² 加两倍平均 eb。乘一万后由 +15.831 与 −58.916 合成 −43.085。下降来自实际终点偏移在这组历史上与原误差相抵。均值偏误和逐月方向并未同步改善。

这 11 个起点的模型与市场平均对数基差分别为 +79.484、−63.700 个基点。它们只属于报价日。随后名义 log(P_E/F) 平均 +149.669 个基点，log(D₁₁₆/F) 平均 −6.072 个基点，两者的差 −155.741 个基点为已实现的代理终点偏差。原评分的厂库、实产和基差考核保持原时点。

现有资料能检验同一预测对终点定义的敏感性。官方实际交割结算、交割偏差的事前期望及其与贴现因子的协方差仍未观测。样本已用于前序诊断，没有用更换终点后的误差重估、挑选或重解模型。

## 核验

向 `$lab/delivery748` 的新运行目录写 A、B 两档。两档分别读 #739 签名桥表，共用已签 #656 模型档和 #710 汇总。只提取不到 8 MiB 的压缩档中的 D 地址。A/B 私有审计和逐期表逐字节一致。公共核验不读取逐期表。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$dst = Join-Path $lab ('delivery748/recheck_' + [guid]::NewGuid().ToString('N'))
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_delivery_gap --bridge "$lab/delivery739/repository_recheck" --model "$study/交付与货权_20261227/joint656" --out $dst --edition A
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_delivery_gap --bridge "$lab/delivery739/repository_recheck" --model "$study/交付与货权_20261227/joint656" --out $dst --edition B
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_delivery_gap
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_delivery_gap
```
