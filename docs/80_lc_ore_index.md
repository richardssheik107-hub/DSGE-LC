# 80　原料结算价跟随锂盐报价，企业还会在涨价时增产吗

[合同和时点证据](81_lc_ore_terms.md) · [经济规则与政策](../scripts/lc_evidence/ore_index.py) · [独立方程](../scripts/lc_evidence/ore_index_paths.py) · [收支复核](../scripts/lc_evidence/ore_index_check.py) · [六阶结果](validation/lc_evidence_ore_index_paths_20261222.json) · [复核记录](validation/lc_evidence_ore_index_check_20261222.json)

**成品涨价时，如果原料账单也跟着涨，企业增产的动力就会减弱。** 在这组对照里，价格波动略有扩大，产量却没有同步扩大。把矿料和成品的同步涨价全算成外生成本冲击，可能误判生产者收到的信息。

## 单列随行就市的结算差额

企业按当期完工量 $Q_t$ 支付指数差额。以 $R_t=P_t$ 和 $R_t=F_t$ 分别重求均衡。后者取今天对下一月的报价，今天结算，无须知道下月价格。设 $P_*$ 是基准现货，$\bar m$ 是原合成原料成本。

$$
L_t=\lambda\bar m(R_t/P_*-1),\qquad
\mathrm{payment}_t=L_t Q_t .
$$

两种规则的六阶对照取 $\lambda=1$，表示指数每升高基准价格的 1%，每吨增加基准材料费的 1%。没有从企业账单识别该系数。企业为价格接受者，生产边际收益减去 $L_t$。假设国内供料方的净收入归 W 所有，产业方 I 与 W 一减一增。实际执行的结算差额按全部完工吨数计算，含受托加工。原来的材料分摊和加工费不动。记 $T_t$ 为受托量，产业方净材料账为 $m_tQ_t-0.5m_tT_t+L_tQ_t$，客户另付 $0.5m_tT_t$，扣除供料方收到的差额后仍消耗 $m_tQ_t$ 的最终品。`paid` 记录分摊前毛单位额。

这一小型情景没有区分进口矿、长期包销和自供矿。公开合同可以支持采用报价公式，不能确定所有产线均按同一种报价、同一天和同一单耗付款。尤其期货点价试点与实际执行起点有差别。

## 同一批冲击下的对照

每种政策从确定性锚开始，先查 16 种当期创新，配对 32 条 69 月路径，另查独立 8 条。每次从同一个磁盘政策生成当期和 16 个未来决策。第 0、34、68 期对首条配对路径再展开 256 分支核对双期订单。

|配对 32 条|三工艺同期价量|上月价与本月量|价格变化标准差|产量变化标准差|价库相关|涨跌与升贴水|
|---|---:|---:|---:|---:|---:|---:|
|O114|0.147|0.308|0.234|0.247|−0.885|0.183|
|以现货计价|0.012|0.183|0.273|0.237|−0.856|0.248|
|以期货计价|0.008|0.211|0.267|0.243|−0.865|0.232|
|历史对照|0.464|0.417|15.887|11.929|−0.442 至 −0.353|0.504|

前四项取 27 次月变化，标准差用 100 倍对数变化。价库对应共同 16 次变化。最后一项用[相邻合约日](79_lc_expiry_clock.md)的 20 组实价对数变化和对数升贴水。路径内分别去均值，方差除以各自自由度再平均。第 76 节部分六阶表用变化数作分母，标准差要统一自由度后再比较。额外 8 条同期价量相关分别为 0.192、0.063、0.057，排序相同。

3 组各 2,776 次决策全部通过，原式最大绝对残差 2.34×10⁻¹⁰ 以内，双期订单直接代入不超过 4.36×10⁻¹³。逐行重算收支、材料分摊和预制量最大差 2.78×10⁻¹⁷。O114 与第 76 节共用基准及配对路径，合并工作量时不能重复计为独立证据。数值结果只覆盖已查状态。

## 复算

```powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = Join-Path $base '排产时点_20261220'
$r = Join-Path $base ('供需与库存_20261222/独立复核_' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($n in 'baseline','spot','forward') {
    $f = "$e/产线政策"
    if ($n -ne 'baseline') {
        $f = "$r/矿价A/$n"
        python -B -X utf8 -W error -m scripts.lc_evidence.ore_index --reference $n --rate 1 --order 6 --out "$f"
        if ($LASTEXITCODE) { throw 'policy' }
    }
    python -B -X utf8 -W error -m scripts.lc_evidence.ore_index_paths --name $n --folder "$f" --out "$r/验证A/$n"
    if ($LASTEXITCODE) { throw 'paths' }
}
python -B -X utf8 -W error -m scripts.lc_evidence.ore_index_paths --name merge --folder "$r/验证A" --out "$r/指数汇总"
```

独立校验还需要第 76 节的私有三组历史和本次已登记的六阶政策字节。原始归档复核使用以下命令。全新求解若更换平台或压缩库，需另存并比较数值与原归档，不能将新文件当作原指纹。

```powershell
$d = "$base/供需与库存_20261222"
python -B -X utf8 -W error -m scripts.lc_evidence.ore_index_check --root "$d" --e "$e" --out "$r/逐行复核"
python -B -X utf8 -m unittest tests.test_lc_ore_index
```
