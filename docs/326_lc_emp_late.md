# 326　2026 年下半年工艺构成与原有固定权重的距离

**保留第 320 节的 42 个月历史。通惠的工艺产量和开工率配对可延长至 7 月，8 月只能另查分工艺开工率。** 海证另有 7–11 月四类产量表，但在交接处发现口径差异。东亚图表也只作区间复核。分开看这两套补充资料，前 16 个月的固定生产份额都偏离较大。应辨别生产结构的变化，尚不能据此选定长期产能参数。

[原样本](320_lc_emp_routes.md) · [延后观察规则](../references/lc_evidence_emp_late_plan_20261225.json) · [补充来源与口径](../references/lc_evidence_emp_late_20261225.json) · [程序](../scripts/lc_evidence/emp_late.py) · [图形误差界](../scripts/lc_evidence/emp_late_chart.py) · [复核](../tests/test_lc_emp_late.py) · [汇总](validation/lc_evidence_emp_late_20261225.json)

## 哪些是同口径新增观察

检查 2026 年 7–11 月。按已存的[通惠周报目录](https://www.thqh.com.cn/research.aspx?cid=419&zcid=424)，每月只采用月末之后、同一报告同时列出分工艺产量和开工率的最早可核版本，再看其后的修订。旧目录和本次新取 PDF 都有指纹。本次重访目录返回验证跳转页，未执行该跳转，无法保证目录覆盖所有出刊。报告日期、目录日期和实绩所属月分别保存。

|报告落款|目录日期|PDF 页|最后实绩月|可用内容|
|---|---|---|---|---|
|[2026-08-28](https://www.thqh.com.cn/A_UpLoad/upload_file/20260828171716_7499.pdf#page=13)|08-28|13–14|7 月|四类产量及三项原生工艺开工率|
|[2026-09-11](https://www.thqh.com.cn/A_UpLoad/upload_file/20260914111020_2915.pdf#page=13)|09-14|13–14|8 月|产量改按电池级、工业级列示，三项工艺开工率仍有|
|[2026-11-09](https://www.thqh.com.cn/A_UpLoad/upload_file/20261109173825_2072.pdf#page=10)|11-09|10–11|8 月|所列 29 月的总量与分工艺开工率同 9 月版|

报告标题仍有“分级别与原料”。程序按印刷表头和每行列数判断，排除左图的工艺图例。前述三版与第 320 节重合的 224、108、108 个可比字段全部一致。7 月之后的两版均未印刷分工艺吨数，7 月的完整配对只有一个版本。该月辉石产量和云母、盐湖合计产量一减一增。仅凭一个月无法判断异向频率是否变化。7 月曾在旧版资料中被程序读取，后续检验全部属于事后核对。

## 为什么不直接接上海证

从海证期货官网[有色金属研究目录](https://www.hicend.com/Pc/Research/Researchreport/NonferrousMetal?topic=NonferrousMetal)另取六份报告。每张表均读取上月碳酸锂实物吨、环比增量和同一列的工艺名称。前五份为月报，最后一份为当时目录中最新一期碳酸锂周报。表页同时列 SMM 与 Mysteel，不能假定单个字段来自某一家。

|统计月|发布与页码|统计月|发布与页码|
|---|---|---|---|
|6 月|[7 月 31 日，第 10 页](https://www.hicend.com/ftpfile/static/file/upload/file/202607/31/r6k9QLsmOps2ig5w.pdf#page=10)|9 月|[10 月 30 日，第 9 页](https://www.hicend.com/ftpfile/static/file/upload/file/202610/30/B3CZUPey19N37RUQ.pdf#page=9)|
|7 月|[8 月 28 日，第 10 页](https://www.hicend.com/ftpfile/static/file/upload/file/202608/28/9LxnzAObASDQsY4g.pdf#page=10)|10 月|[11 月 27 日，第 9 页](https://www.hicend.com/ftpfile/static/file/upload/file/202611/27/0KKYsF7UowgJksfF.pdf#page=9)|
|8 月|[9 月 24 日，第 9 页](https://www.hicend.com/ftpfile/static/file/upload/file/202609/24/3tkpXVP3xOWwElNL.pdf#page=9)|11 月|[12 月 18 日，第 8 页](https://www.hicend.com/ftpfile/static/file/upload/file/202612/18/DIvcnVyErmrbIg5W.pdf#page=8)|

6 月海证与通惠四列完全一致。7 月四列均不一致，且海证 7 月实绩减其所列环比增量后，四项均不能回到此前海证 6 月表。8–11 月每月四项均可回到前一期海证表。海证四项和与通惠总量在 7、8 月也有差异。可能涉及样本、版本或分类变动，暂时无法归因。保留全部字段和差异，不把两机构拼作 47 个月同源实绩。

## 三套事先固定的参照

令各月三项原生产量份额为 $s_t$，参照期累计吨数份额为 $w$，月度距离取 $\tfrac12\sum_i |s_{it}-w_i|$，再跨月等权平均。表中结果乘 100 以百分点表示。它衡量需要重新分配多少份额才能使工艺构成相同。新月实绩不参与权重选择。

|参照范围|海证 7–11 月|海证 8–11 月|东亚 7–11 月，主界|东亚 7–11 月，宽界|
|---|---:|---:|---:|---:|
|前 16 月，2023-01 至 2024-04|22.88|22.38|19.71–20.96|17.82–23.12|
|历史 42 月，2023-01 至 2026-06|9.45|9.44|7.81–8.78|6.22–10.27|
|最近 12 月，2025-07 至 2026-06|4.08|4.49|4.88–5.98|3.20–7.82|

前 16 月权重在两套补充资料上的距离均大，完全排除跨版可疑的 7 月水平后，海证结论仍在。东亚宽界下，后两组距离范围有重叠。不能把三个窗口中距离最小的权重直接设为结构参数。不同机构可能共享来源，这里也没有估计预测误差分布或开展显著性检验。

## 东亚图只作区间核验

主图采用[东亚期货 12 月 18 日版，第 10 页](https://www.eafutures.com/storage/file/20261221/ee442592d37f68877fc6736231621397.pdf#page=10)右下 SMM 分来源堆积柱。同期另核[12 月 4 日版](https://www.eafutures.com/storage/file/20261205/4e8c32b67077a16d6dbac2b44d10c186.pdf#page=10)、[12 月 11 日版](https://www.eafutures.com/storage/file/20261212/38906f24e631c05f790cf833b423c47d.pdf#page=10)。[11 月 6 日版](https://www.eafutures.com/storage/file/20261107/6ab65e4cc7586c065572f1ac1ddbe514.pdf#page=10)和[11 月 27 日版](https://www.eafutures.com/storage/file/20261128/2ffd12ae9f679ea78e74c16db66d440a.pdf#page=10)只到 10 月。按横轴可见标签定位 2024 年 1 月起各月，排除框外裁切内容。校验颜色、刻度等距、柱中心与各层衔接。

沿用[第 292 节](292_lc_sc_denominator.md)的坐标误差 $e=0.12$ 或 $0.50$ 磅。若单层高度为 $h$，纵轴跨度为 $H$，吨数外界为 $150000(h-2e)/(H+2e)$ 至 $150000(h+2e)/(H-2e)$。另核总量时用整根柱的两端。印刷值按每项半吨处理。图形仅保存上下界，不填充主表。

同一版东亚图与通惠 2024 年 1 月至 2026 年 7 月的四项和总量、另加 8 月总量共核对 156 项。主界下有 2 项不相交，均在 2024 年 4 月，分别是云母和盐湖。宽界下全部相交。与海证 7–11 月相比，12 月 18 日版即便在宽界下仍有 11 个分项不相交，集中在 7–10 月。

各工艺份额区间通过本项下界配其余项上界及相反组合得到。三项份额和为一时，半个绝对偏差和等于最大单项绝对偏差。逐项取到固定权重的最短、最远距离，再各取最大，得到保守外界。未将区间端点视为三项同时可实现的精确值。

## 复算

原始 PDF、目录归档、获取记录和逐月核对留在本机。公开测试只核对汇总、方案与人工算例。独立本地复核按文字坐标提取 87 组通惠版本月份和海证六张表，并从 PDF 绘图指令重算两档界限下 346 个版次月份组合，再枚举端点和检查 30 个距离。两个独立目录的五张表与证书均逐字节一致。

~~~powershell
$base = "$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$day = "$base/真实校准_20261225"
$out = "$day/工艺延后复核_$([guid]::NewGuid())"
python -B -X utf8 -W error -m scripts.lc_evidence.emp_late --base "$base" --cut "$day/工艺A" --src "$day/工艺延后来源A" --out "$out"
python -B -X utf8 -W error -m unittest tests.test_lc_emp_late
python -B -X utf8 -W error -m tests.test_lc_emp_late --local "$base" "$day/工艺A" "$day/工艺延后来源A" "$out"
~~~

本地重建依赖原始报告和旧目录、pdftotext、Beautiful Soup 与 pdfplumber，独立图形核验另需 pypdf。
