# 65f　永兴披露的库存能否直接放进月度库存方程

[企业排产与交付](65e_lc_mica_events.md) · [新增原件索引](../references/lc_evidence_yx_stock_20261220.json) · [分批备货关系](46g_lc_reserved.md) · [代码](../scripts/lc_evidence/yx_stock.py) · [复核与数量界](validation/lc_evidence_yx_stock_20261220.json)

**若企业产量已经是扣除损耗的合格品，不能再对同一批货扣一次损耗。** 永兴五期年报的数量可以直接配平。如果强行将披露数全按模型的单一总库存、损耗前产量和同口径交货量处理，即使完全不要求提前备货，按合成参数每月损失 1%，五年也至少还有约 7.52 吨净流入需要解释。先核对口径，再决定哪部分可以进入月度方程。

## 一　把产销存连起来

逐份读取巨潮原件。2021、2022 年表列锂盐制造业，2023 年为锂矿采选及锂盐制造业，2024、2025 年为锂电新能源业务。最新期报告特别说明碳酸锂库存基数小。前期比较栏和吨数相接，仍可能存在产品或合并范围差别。以下是企业披露的年度业务量，不将分部全部收入当成碳酸锂销售收入。

|年度与原件|上年末，吨|生产，吨|销售，吨|当年末，吨|年末库存 / 年产量的十二分之一|
|---|---:|---:|---:|---:|---:|
|[2021 第 19 页](https://static.cninfo.com.cn/finalpage/2022-04-26/1213099899.PDF#page=19)|46|11,386.8|11,235.2|197.6|20.82%|
|[2022 第 20 页](https://static.cninfo.com.cn/finalpage/2023-03-21/1216166951.PDF#page=20)|197.6|19,742.23|19,714.83|225|13.68%|
|[2023 第 22 页](https://static.cninfo.com.cn/finalpage/2024-04-30/1219908490.PDF#page=22)|225|27,106|26,898|433|19.17%|
|[2024 第 20–21 页](https://static.cninfo.com.cn/finalpage/2025-03-25/1222881556.PDF#page=21)|433|26,048|26,028|453|20.87%|
|[2025 第 21 页](https://static.cninfo.com.cn/finalpage/2026-04-28/1225207010.PDF#page=21)|453|24,823|25,051|225|10.88%|

每年上年末加生产减销售均等于当年末。最后一列仅为量级比较，不等于 12 月产量口径的库存比例。2025 年销量超过产量 228 吨，与年末库存下降数相同。不能以此断言售出了哪些客户或哪些月份的货。

## 二　约了交货量，不一定已有成品

[2021 年报第 16 页](https://static.cninfo.com.cn/finalpage/2022-04-26/1213099899.PDF#page=16)记载长期客户可预定数量、售价逐月调整。[2024 年 4 月交流](https://static.cninfo.com.cn/finalpage/2024-05-04/1219973131.PDF#page=4)说明年初协议中已有逐月交付数量。[2025 年报第 12 页](https://static.cninfo.com.cn/finalpage/2026-04-28/1225207010.PDF#page=12)将原料、产能与订单放在一起说明生产安排。框架合同的年度签订、一个月前锁定实物和开工时间是三件事。

以 26 号情形的提前比例 $e=0.25$、月存续率 $a=0.99$ 为条件。若 1 月到期量 $L$ 的所有提前备货都包含在上年末披露数 $S$ 内，必须有 $eL/a\le S$。2023 年末 433 吨，即使全部供次月履约，也只能支持 1 月到期量至多 1,714.68 吨。相当于 2024 年一季度披露销量 0.69 万吨的月均值约 74.55%。两边都放宽半个末位后上限约 75.19%。这不是 1 月实际履约率。若客户拥有的受托存货未计入企业库存，必须先将所含提前比例改成同货权数量，不能继续使用上述上限。

## 三　对五年数量账做必要条件检验

临时假设每年有至少 $\alpha$ 的销量属于需按上述比例预先备货的交付。对年度 $y$，十二个月初库存之和至少为

$$
 \sum_{m=1}^{12}S_{y,m-1} \ \ge\
 \max\left(S_{y,0},\,\frac{e\alpha Y_y}{a}\right).
$$

左侧以吨月计，$Y_y$ 为年销量。1 月备货可能与年初库存是同一批，故取最大值。先按年求界，再相加乘以 $1-a$。年末与次年初为同一时点，五年累积的取整余量只计首次、末次库存和各年产销，未将中间库存重复计算。

|假定至少需按此规则交货的销量份额|各表显示精度下的净差下界，吨|每个数都放宽半吨后的净差下界，吨|
|---|---:|---:|
|0|9.42|7.52|
|25%|64.65|62.76|
|50%|133.42|131.53|
|100%|270.95|269.06|

数值向下保留两位。显示精度下首末库存均宽放半吨，各年产销半宽依次为 0.05、0.005、0.5、0.5、0.5 吨。最宽口径下，哪怕 $\alpha=0$，仅已知的五个年初库存就至少带来 13.521 吨模型损耗，累计取整最多吸收 6 吨。若库存存续率为 1，披露点值也可以直接配平。**这些计算排除了整套直接对应假设，不能单独认定损耗率错误，也没有发现企业少报。** 生产是否已扣损耗、外购品和委托加工品进出、跨期确认及货权均需核对。

## 四　复核

从新增索引取得 2021 和 2025 年报，另两份业务说明和中间三期表格沿用 65e 的资料。使用已有本机目录时无需重复下载。

```powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = Join-Path $base '排产时点_20261220'
$r = Join-Path $e ('复核_' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$raw = "$e/永兴年末核查/原件"
[IO.Directory]::CreateDirectory($raw) | Out-Null
$items = Get-Content -LiteralPath references/lc_evidence_yx_stock_20261220.json -Encoding UTF8 -Raw | ConvertFrom-Json
foreach ($item in $items.PSObject.Properties) {
    $dest = Join-Path $raw $item.Name
    if (!(Test-Path -LiteralPath $dest)) { Invoke-WebRequest -Uri $item.Value.source -OutFile $dest }
    if ((Get-FileHash -LiteralPath $dest).Hash -ne $item.Value.sha256) { throw "文件不一致" }
}
python -B -X utf8 -m scripts.lc_evidence.yx_stock --e "$e" --out "$r/实账"
python -B -X utf8 -m unittest tests.test_lc_mica_events tests.test_lc_yx_stock -q
```
