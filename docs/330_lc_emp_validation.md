# 330　2026 年 7 至 11 月能增加几次联合检验

**原口径增加零次。** [第 321 节](321_lc_emp_market.md)仍为 2024 年 5 月至 2026 年 6 月共 26 个水平、25 次变化，其中后 4 次已看过。本次检查的 5 个月均缺能与原簿衔接的现货。即便期货日线可以延至 11 月，仍然无法检验同一套实际现货、原生产量、厂库和期货升贴水的联合变化。

[原口径与登记时点](../references/lc_evidence_emp_validation_plan_20261225.json) · [增加日线合约](../references/lc_evidence_emp_validation_more_20261225.json) · [早评副表规则](../references/lc_evidence_emp_validation_spot_20261225.json) · [51 件归档的地址与哈希](../references/lc_evidence_emp_validation_20261225.json) · [代码](../scripts/lc_evidence/emp_validation.py) · [汇总证书](validation/lc_evidence_emp_validation_20261225.json) · [复核](../tests/test_lc_emp_validation.py)

## 能核到哪一月

|字段|原档与增补范围|保留的差异|
|---|---|---|
|期货 F|原档有次月合约至 8 月，同一新浪日线接口补至 11 月|次月合约收盘为主，结算另列，均为元/吨。新浪为二手来源|
|现货 P|[东吴原簿](../references/lc_evidence_late_overlap_20261225.json)锂表 F 列的 SMM 电池级碳酸锂至 6 月 12 日|未取得覆盖新月且可核对历史版本的同一原簿。海证只作副表|
|原生产量 Q|[通惠同口径](326_lc_emp_late.md)延至 7 月，取辉石、云母与盐湖之和，实物吨|7 月版 8 月 28 日列报。8 月数据所在报告署 9 月 11 日，目录列 9 月 14 日，仅有品级总量及工艺开工率，不能代替三工艺产量|
|钢联厂库 I|[6 月](https://xny.mysteel.com/a/26070617/8D5B09E6C2143189.html)与原表的日期、来源和吨数相符，7、8 月可读到中国冶炼厂家碳酸锂月度库存原句|9 至 11 月当前归档中无正文直接段落。保留页面时间，舍弃生成摘要，不用周度社库、仓单或图形填补|

研究顺序为先确定原档口径，再登记新增合约，再单列早评。此前已经检查过[第 326 节](326_lc_emp_late.md)的 7 月及部分 8 月产量资料和其他机构的后期产量，旧日线也含后续记录。早评的前六个月回查规则是在见到后五个月早评和 6 月缺报后登记的。以下均为事后核查，未调模型参数、权重或样本起点。

## 报价日当天能看见什么

所有日期均为 2026 年。按 33 个合约既有逐日记录的并集排第十个交易日。取回 LC2607 至 LC2609，共 724 根日线全部字段与存档吻合。增补 [LC2610](https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_lc2610=/InnerFuturesNewService.getDailyKLine?symbol=LC2610)、[LC2611](https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_lc2611=/InnerFuturesNewService.getDailyKLine?symbol=LC2611)、[LC2612](https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_lc2612=/InnerFuturesNewService.getDailyKLine?symbol=LC2612) 后，原并集至 9 月 14 日所有日期不变。LC2701 仅用于复核早评所列主力收盘。

|报价日|次月合约|同月厂库页标示时间|报价前可见的最新页面所属月|可核实的最近连续两期增速截至|海证早评日期、页码|
|---|---|---|---|---|---|
|7 月 14 日|LC2608|[8 月 7 日 18:40](https://xny.mysteel.com/a/26080718/A7F504036BC6E0FA.html)|6 月|6 月|[7 月 15 日第 4 页](https://www.hicend.com/ftpfile/static/file/upload/file/202607/15/lElpGDnkP9RjgTAA.pdf#page=4)|
|8 月 14 日|LC2609|[9 月 7 日 17:24](https://xny.mysteel.com/a/26090717/C7CA9CEB0E4CE2BE.html)|7 月|7 月|[8 月 17 日第 5 页](https://www.hicend.com/ftpfile/static/file/upload/file/202608/17/jp54MYlkHP00knRy.pdf#page=5)|
|9 月 14 日|LC2610|[10 月 10 日 16:55](https://xny.mysteel.com/a/26101016/4487DF20F4C67ECA.html)|8 月|8 月|[9 月 15 日第 4 页](https://www.hicend.com/ftpfile/static/file/upload/file/202609/15/ONixlmOHgiPss7Hf.pdf#page=4)|
|10 月 21 日|LC2611|[11 月 6 日 11:33](https://xny.mysteel.com/a/26110611/8E686128C86A39A2.html)|9 月|8 月|[10 月 22 日第 4 页](https://www.hicend.com/ftpfile/static/file/upload/file/202610/22/66JnFR9dOtPq6Vr7.pdf#page=4)|
|11 月 13 日|LC2612|[12 月 2 日 10:00](https://xny.mysteel.com/a/26120210/8002EC7C6B93A0E1.html)|10 月|8 月|[11 月 16 日第 4 页](https://www.hicend.com/ftpfile/static/file/upload/file/202611/16/hXm34VXLup7buqYj.pdf#page=4)|

报价日严格晚于两张相邻库存页的标示日期，才允许对应增速进入已公布信息。10 月和 11 月归档所能复核的最新增速停在 8 月，这反映可读取资料的边界，不能据此推断行业参与者没有更新消息，也不能把 8 月重复当作三次新数据。当月 CPI 也都在报价日以后公布，实际价格变化仅供事后描述。

当月交割合约 7 月 7 日、8 月 11 日各缺一根日线。五次报价对应的次月合约均有完整前十个交易日，另外核实了其余合约，全档合计分别有 5、4、4、3、2 个合约完整覆盖各月前十个日期。五个次月结算价都在当日高低范围内。未改用交割合约自身的第十条记录。

## 为什么早评单列

从[海证早评目录](https://www.hicend.com/Pc/Research/Researchreport/Hedgearbitrage?topic=Hedgearbitrage)取下一交易日署期的报告，核对目录标示日、封面、国产电池级碳酸锂明列价格和主力收盘。要求主力收盘与上个交易日新浪同一合约报价相符，且明列现货减该收盘等于文中同一合约的 SMM 基差。不从价差反推现货。早评署期晚于报价日，目录日期也不能证明历史首次上传时间。

- 回查原簿时，[1 月](https://www.hicend.com/ftpfile/static/file/upload/file/202601/30/gzPx6gbgxeimbDTm.pdf#page=4)、[2 月](https://www.hicend.com/ftpfile/static/file/upload/file/202603/01/IvN7isMOq7xgn2l4.pdf#page=4)、[5 月](https://www.hicend.com/ftpfile/static/file/upload/file/202605/23/GYgoeqkvFF9dLy8g.pdf#page=4)明列水平一致。[3 月](https://www.hicend.com/ftpfile/static/file/upload/file/202603/23/XC7mcASPIJgzHP5F.pdf#page=4)与原簿不一致。[4 月](https://www.hicend.com/ftpfile/static/file/upload/file/202604/24/Z803pzNqZgnmDCRf.pdf#page=4)与原簿不一致且印刷基差不满足上述恒等式。[6 月](https://www.hicend.com/ftpfile/static/file/upload/file/202606/15/7X0PHYyf8FAWcnzF.pdf)缺该条。没有用原簿 6 月接海证 7 月。
- 后五次均通过早评内部恒等式与收盘复核。7 月 14 日的价格水平还与[永安次晨所列报价](https://finance.sina.com.cn/wm/2026-07-15/doc-inihvytk4807717.shtml)一致，但永安与 [SMM 当日日评](https://news.smm.cn/news/VQ4K6R3BED2U3NLVS3SEOOY6CALA4H2G6FAVJWY)均写持平，海证写下跌。保留冲突，不使用所列日涨跌。

## 可以另外检查的两组方向

同一合约收益使用当月所选次月合约，取它在本月和上月报价日的收盘对数差，排除换月价差。厂库取连续月度吨数的对数差。**6 月至 8 月两次变化中，同一合约收益与当月厂库变化均反向。** 两个库存数都是事后才公布，无法据此判断交易者如何响应库存信息。

海证副表取实际现货变化为明列现货对数差减当月 CPI 对数差，升贴水为同日次月收盘除以该现货的对数，符号与早评所列主力基差不同。**7 至 11 月四次连续变化中，实际现货与同一合约名义收益同向三次，与升贴水变动同向两次。** 这四次只涉及价格侧，无法归因于生产、库存或风险承担。仍须取得 7 至 11 月同版可衔接现货，8 月起三工艺实物量和 9 月起厂库原文，才能按原来四项复核全段。

## 复算

保留本地原件与逐条获取记录，公开文件只含来源清单、日期、汇总与哈希。两个新目录的五张表及证书逐字节一致。公开测试覆盖版本、错误基差、缺失水平、同时发布和中间断月。本地独立复核用 pdfplumber 和 lxml 重读 PDF 与网页，单独按次月合约排序，核 11 个报价日、11 份早评、6 页厂库和 5 条诊断。另需 pdftotext、Beautiful Soup 和 openpyxl。

~~~powershell
$base = "$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$run = "$base/真实校准_20261225"
$book = "$HOME/Desktop/IC-DSGE/data/【东吴电新数据库】锂电池材料价格周报-20260612.xlsx"
$out = "$run/后段核对复算_$([guid]::NewGuid())"
python -B -X utf8 -W error -m scripts.lc_evidence.emp_validation --base "$base" --book "$book" --run "$run" --out "$out"
python -B -X utf8 -W error -m unittest tests.test_lc_emp_validation
python -B -X utf8 -W error -m tests.test_lc_emp_validation --local "$base" "$run" "$out"
~~~
