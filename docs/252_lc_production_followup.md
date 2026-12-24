# 252　从同一份通惠周报补齐 2026 年 3 至 6 月的分工艺产量

[事先固定的取数规则](../references/lc_evidence_extension_plan_20261225.json) · [第 192 节](192_lc_supply_frontier.md) · [第 236 节](236_lc_late_overlap.md) · [原件清单](../references/lc_evidence_production_followup_20261225.json) · [提取程序](../scripts/lc_evidence/production_followup.py) · [独立核验](../tests/test_lc_production_followup.py) · [结果与指纹](validation/lc_evidence_production_followup_20261225.json)

**2 月衔接，3 至 6 月新增，五个水平取自同一张表。** [通惠期货 7 月 23 日周报第 13 页](https://www.thqh.com.cn/A_UpLoad/upload_file/20260724204351_8422.pdf#page=13)列出截至 6 月 30 日的月产量。表中按原料分为锂辉石、锂云母、盐湖和回收，单位为实物吨。每月前三项相加得到国内原生碳酸锂产量 $Q$，逐月等于总产量扣除回收。五个水平、四个相邻变化均无缺项。原表按工艺划分，仍需另查具体企业、产线和货权。

## 版本选择

[官网周报目录第一页](https://www.thqh.com.cn/research.aspx?cid=419&zcid=424)及[第二页](https://www.thqh.com.cn/research.aspx?cid=419&zcid=424&page=2)共列八份碳酸锂周报。6 月 11 日版之后的下一份落款 7 月 23 日，目录日期为 7 月 24 日。这是本次能从该公开目录取得的首份覆盖全部目标月份的 6 月后周报。各月首次调查值及最早发布时点仍未确认。目录请求各遇到一次超时，延长等待后取得两个页面和直链原件。未使用账户或付费入口。

取数限定于第 4.3 节右侧有年月日和吨数的历史表。每行须在报告月份之前、日期为自然月末、四项合计与总产量相符。左侧曲线、排产和预测均未用于补数。第 4.4 节三条工艺的开工率按原表百分数单列，未据此倒推产量或实际可用产能。

|与 7 月版交叉核对的资料|共同月份|月数|核对结果|
|---|---|---:|---|
|[通惠 3 月 12 日版，第 14–15 页](https://www.thqh.com.cn/A_UpLoad/upload_file/20260313084030_8507.pdf#page=14)|2024-02 至 2026-02|25|同表各项一致|
|[通惠 4 月 17 日版，第 14–15 页](https://www.thqh.com.cn/A_UpLoad/upload_file/20260420085439_4586.pdf#page=14)|2024-02 至 2026-03|26|同表各项一致|
|[通惠 6 月 11 日版，第 13–14 页](https://www.thqh.com.cn/A_UpLoad/upload_file/20260612132452_0267.pdf#page=13)|2024-02 至 2026-05|28|同表各项一致|
|[通惠 8 月 28 日版，第 13–14 页](https://www.thqh.com.cn/A_UpLoad/upload_file/20260828171716_7499.pdf#page=13)|2024-03 至 2026-06|28|含 6 月，各项一致|
|[海证期货 6 月 5 日版，第 11 页](https://www.hicend.com/ftpfile/static/file/upload/file/202606/05/XbCFV21sMoWFQLnB.pdf#page=11)|2026-05|1|右下表四项产量一致|
|第 192 节本地原表|2025-06 至 2026-02|9|分项、原生量、总量和三项开工率一致|
|第 236 节本地水平表|2025-09 至 2026-02|6|分项、原生量和总量一致|

7 月版页脚合列百川资讯、SMM、iFinD 与通惠期货研发部。8 月版页脚未列百川资讯，海证另标 SMM 与海证期货研究所。跨报告逐项相同可以核实转录和版本衔接，无法据此确定每格的原始调查商或排除共同来源。第 192、236 节均来自 3 月版，本次只核对旧表的处理和衔接。

## 复核与保留范围

按表头及列序提取后，另用 PDF 字词的横纵坐标重建五份通惠报告各 29 行。共 1,084 个同字段对照无差异，包含派生合计和重复月份，不能当作 1,084 个独立观测。第 252 节只处理数据，未计算市场关系，未拟合模型。

主报告 SHA256 为 70fc23a2810ea3ef34293bab8152c0b3d2d474d2563eeb2d8612d155f2002ffc。计划原件 SHA256 为 e7c64cc7096499856d8b58cff43bfe27eeda245cf1ef1da3e6eaa03fefb63f02，末行使用 CRLF，其余为 LF。程序从 Git 规范化文本复原该末行后核对原件，同时记录 LF 指纹。

公开仓库保留 URL、访问记录指纹、核验代码和汇总。原 PDF、目录、回执、逐项核对表与吨数仅留本地。levels.csv 为五个月的主产量表，rates.csv 为单列开工率，vintages.csv 保留五份通惠报告全部月份，checks.csv 保存对照。下列命令复用已归档原件，本机需有 pdftotext、pdfplumber 和第 192、236 节私表。

~~~powershell
$base="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$src="$base/改期与市场_20261225/产量延续A"
$out="$src/复核_$([guid]::NewGuid())"
python -B -X utf8 -W error -m unittest tests.test_lc_production_followup -v
python -B -X utf8 -W error -m scripts.lc_evidence.production_followup --base "$base" --src "$src" --out "$out"
python -B -X utf8 -W error -m tests.test_lc_production_followup --local "$base" "$src" "$out"
~~~
