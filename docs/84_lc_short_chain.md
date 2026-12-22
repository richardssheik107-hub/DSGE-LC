# 84　二十期能否区分当期共动与下一期预测

[合约日期](79_lc_expiry_clock.md) · [21 组响应](83_lc_lag_invoice.md) · [模拟](../scripts/lc_evidence/short_chain.py) · [另法核对](../scripts/lc_evidence/short_chain_check.py) · [结果](validation/lc_evidence_short_chain_20261222.json) · [敏感性](validation/lc_evidence_short_chain_check_20261222.json)

第十个交易日对齐时，真实对数现货涨跌与当日次月升贴水的相关是 +0.504，升贴水与下期对数涨跌的相关只有 +0.023。**在本轮试过的局部政策里，两项同时达到前者这么高、后者这么低的样本很少。** 改换月均目标，难度明显降低。

## 样本怎样构造

每组从锚开始，四个独立等概率符号，69 个月。取第 48 至 67 月为中间日期，形成 20 组三联记录。每条路径内单独去均值。21 组共用同一批历史，第二批换种子。先按第 82 节的加载矩阵直接形成观测，再逐项卷积重建现货并从下一期现货中扣除当期未知的新息，独立复算前一批。两批分别使用 202612228401、202612228402，每批 16,384 条历史。

## 两项同时越过实测点值的次数

|历史参照|第一批有命中的设定数|第一批单组最多次数|第二批有命中的设定数|第二批单组最多次数|
|---|---:|---:|---:|---:|
|第十日收盘|1|3|1|3|
|第十日结算|1|1|1|1|
|提前一日收盘|0|0|1|1|
|推后一日收盘|0|0|0|0|
|月均收盘配月均现货|8|518|10|515|

第十日收盘参照中，两批命中都在上月现货计价、无额外库存调整的方案中。首批该方案单独看同期相关，有 1,065 条达到实测点值，单独看下期相关，有 379 条，交集只有 3 条。第一批 21 组中，没有路径的升贴水或实现报价偏差标准差达到历史值。

这些次数以固定方向、已知的历史点值和探索过的模型为条件。不能将候选数乘进独立样本量，也不能把它们当成正式拒绝概率。换日期的检查只换历史比较门槛，模型本身没有日内报价过程。单独的下期相关较低并不足以否定某种价格机制，需和同期关系及振幅一起判断。

## 复算

```powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = Join-Path $base '排产时点_20261220'
$r = Join-Path $base ('供需与库存_20261222/独立复核_' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$d = "$base/供需与库存_20261222"
foreach ($key in 'short_chain','short_chain_check') {
    python -B -X utf8 -W error -m "scripts.lc_evidence.$key" --source "$d/滞后计价" --out "$r/$key"
    if ($LASTEXITCODE) { throw $key }
}
```
