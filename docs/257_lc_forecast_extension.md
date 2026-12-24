# 257　钢联国内碳酸锂排产与实绩延至 2026 年 6 月

[第 48a 节的版本规则](48a_lc_plan_vintages.md) · [第 224 节](224_lc_stock_schedule.md) · [第 229 节](229_lc_plan_error.md) · [来源与原件指纹](../references/lc_evidence_forecast_extension_20261225.json) · [提取](../scripts/lc_evidence/forecast_extension.py) · [复核](../tests/test_lc_forecast_extension.py) · [日期及校验记录](validation/lc_evidence_forecast_extension_20261225.json)

**相对第 224、229 节的钢联窗口，2025 年 9 月至 2026 年 6 月新增 10 个连续的排产与实绩配对，另保留 2025 年 8 月用于衔接。** 其中 9 月配对已在较早的[跨机构原件库](../references/lc_evidence_cross_outlook_20261220.json)中出现。相对该库真正新增 9 个月。本节只核对钢联调查数据，不做市场检验。

## 取数与时点

钢联同一篇国内碳酸锂月度产量调查同时刊载一个月的调研产量与下月排产。按正文里的生产月份归属。用前一篇给出的排产和同期基数，配下一篇的当月调研产量。只取国内合计，不接入[第 252 节](252_lc_production_followup.md)按原料划分的原生量。这里的调研产量可能随统计截止日或样本调整而变，未取得逐厂名单，也不能确认已审定终值。

从[钢联 2025 年 9 月调查页](https://xny.m.mysteel.com/a/25100111/59D6663672A5CF92_abc.html)所列相邻文章补回前后两月。另从钢联供应目录的[第 6 页](https://xny.mysteel.com/article/pa6973aaaaaa6.html?keyWord=)、[第 5 页](https://xny.mysteel.com/article/pa6973aaaaaa5.html?keyWord=)、[第 4 页](https://xny.mysteel.com/article/pa6973aaaaaa4.html?keyWord=)和[第 3 页](https://xny.mysteel.com/article/pa6973aaaaaa3.html?keyWord=)定位后八份月报。只取公开正文段落，排除网页自动摘要、氢氧化锂、进口量和下游排产。日期为文章标示的中国当地时间，未核实客户终端首次可见时间或具体调查截止日。

|生产月|当月排产发布|当月调研实绩发布|
|---|---|---|
|2025-08（衔接）|[08-08 17:24](https://xny.mysteel.com/a/25080817/936C058E3A742DA4.html)|[09-04 17:04](https://xny.m.mysteel.com/a/25090417/2A40AD286157B0AE_abc.html)|
|2025-09|09-04 17:04|[10-01 11:35](https://xny.m.mysteel.com/a/25100111/59D6663672A5CF92_abc.html)|
|2025-10|10-01 11:35|[11-04 16:51](https://xny.m.mysteel.com/a/25110416/68F629B0518CFA37_abc.html)|
|2025-11|11-04 16:51|[12-01 15:37](https://xny.mysteel.com/a/25120115/62B92C7133507FCB.html)|
|2025-12|12-01 15:37|[12-31 17:25](https://xny.mysteel.com/a/25123117/C585992D702CF20C.html)|
|2026-01|2025-12-31 17:25|[01-31 21:47](https://xny.mysteel.com/a/26013121/E18B972949833DDE.html)|
|2026-02|01-31 21:47|[03-01 21:58](https://xny.mysteel.com/a/26030121/048A73E40B052BE1.html)|
|2026-03|03-01 21:58|[03-31 20:13](https://xny.mysteel.com/a/26033120/65FBBDE3D433ADD7.html)|
|2026-04|03-31 20:13|[05-04 23:31](https://xny.mysteel.com/a/26050423/642341B77EC709FA.html)|
|2026-05|05-04 23:31|[06-05 14:32](https://xny.mysteel.com/a/26060514/F66CC36516BDC55D.html)|
|2026-06|06-05 14:32|[07-05 00:11](https://xny.mysteel.com/a/26070500/6BA314D29A8928C3.html)|

新增 10 个月中，只有 2026 年 1、2、4 月的排产在上月末晚间已经见报。其余 7 份发布时间落在生产月内。2025 年 12 月、2026 年 1 月和 3 月的实绩均于当月最后一天晚间刊出，需保留该时点。按交易日对照时，收盘后发布的内容不能当作当日收盘前已知的信息。

## 版本与精度

共保留 26 篇文章，7 篇来自旧库，19 篇此次补取。按显示时间选出 12 份最早可核的完整调查，另有同机构后续稿 14 篇。能复核的同月各稿中，排产、实绩、所刊环比和显示精度均相同。2025 年 12 月实绩及 2026 年 1 月排产只有一份完整原文。无法排除其他版本、网页原址编辑或未披露的样本变化。后续文章解释排产与实绩有出入时，不回填早先的排产。

旧库 8 月和 9 月两行的基数、排产、实绩、所刊环比与显示精度均能对上。本次找到[9 月 4 日调查](https://xny.m.mysteel.com/a/25090417/2A40AD286157B0AE_abc.html)，比原来取用的[9 月 9 日回顾](https://m.mysteel.com/a/25090916/9A6C647054B6094B_abc.html)早。新表同时调整 8 月实绩与 9 月排产的发布时间，旧表保留。连接早期序列时，8 月只计一次。

沿用[第 43h 节](43h_lc_survey_rounding.md)的显示精度核对。原刊万吨换算成实物吨，数量和环比各自按最末显示位的一半形成闭区间。由相邻数量得到可能的普通环比范围，再与刊载的环比范围求交。**2025 年 8 月及 2026 年 4 月的排产、2026 年 2 月的实绩不相交。** 仅按末位取整不足以解释，尚未确认是否另有基数或口径调整。保留原刊值及标志，不改数、不删月。按第 229 节定义重算时，排产和实际量都以上一篇所列实绩为分母，不能把两条刊载环比直接拼接成同基期数据。

## 复核

本地 monthly.csv 含上月实绩、排产、当月实绩、显示半单位、两次发布时间、链接与 SHA256。vintages.csv 保留各版本和选取标志，overlap.csv 对照原有两月。原件、数值与访问回执仅在本地保存。独立测试以 lxml 另读全部 HTML，并用有理数重算范围。离线复核需要旧库、此次原件、Beautiful Soup 和 lxml。缺任一原件时，便携测试无法替代本地校验。

~~~powershell
$base="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$src="$base/改期与市场_20261225/排产延续A"
$out="$src/复核_$([guid]::NewGuid())"
python -B -X utf8 -W error -m unittest tests.test_lc_forecast_extension -v
python -B -X utf8 -W error -m scripts.lc_evidence.forecast_extension --base "$base" --src "$src" --out "$out"
python -B -X utf8 -W error -m tests.test_lc_forecast_extension --local "$base" "$src" "$out"
~~~
