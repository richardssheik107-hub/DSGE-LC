# 碳酸锂研究数据归档 · 2026-12-25

先选用途。**查一列数据从哪里来**，用下方的研究目录。**查看哪些月份能做对照**，打开[逐月覆盖](month_coverage.csv)。**核对文件版本**，查看[现行仓库 CSV](listed_files.csv)、[授权工作表清单](private_tables.csv)和[校验记录](receipts.json)。各版原件和既有脚本路径均保留。

## 当前研究使用哪些资料

|研究用途|建议入口|起止和使用范围|
|---|---|---|
|核心价格、产量和电池装车|[原 69 月表](../recovered/core_monthly_panel_2020-01_2025-09.csv) · [复原核验](../../docs/17_core_data_recovery_20261210.md)|2020-01 至 2025-09。保留原列、原频率和缺失标记|
|产业投入与成本|[投入说明](../../docs/322_lc_emp_inputs.md) · [前期校准](../../docs/323_lc_emp_split.md)|69 个月投入，含 2022-11 至 2025-09 的 35 个月两路线成本代理。不能当作单厂经营成本|
|辉石、云母、盐湖、回收|[工艺与产量](../../docs/320_lc_emp_routes.md) · [延长核查](../../docs/326_lc_emp_late.md)|原三工艺合计 2023-01 至 2026-06，另有 7 月延长。8 月品级合计不能代替三工艺合计|
|现货、期货、原生产量和厂库|[主月表](../../docs/321_lc_emp_market.md) · [后段缺口](../../docs/330_lc_emp_validation.md)|2024-05 至 2026-02 共 22 个水平，另列至 6 月的 4 次历史变化。第十交易日次月收盘和结算分列|
|旧版与新增钢联调查|[原排产](../../docs/257_lc_forecast_extension.md) · [本次去重](../../docs/348_lc_emp_steel.md) · [原料端](../../docs/349_lc_emp_steel_feed.md)|2025-08 至 2026-11 共 16 组同源计划与实产。12 月仅计划。9 至 11 月厂库为后出旁证|
|216 商品价格|[原始列](../../docs/339_lc_emp216.md) · [同日](../../docs/340_lc_emp216_clock.md) · [月度](../../docs/341_lc_emp216_monthly.md) · [相对报价与产量](../../docs/343_lc_emp216_grade.md)|20 个商品指标和 1 列股价分开。电池级 Wind 列从 2017-04 起，2026-07 只有 4 个报价日。不同价格源保留并列|
|在厂、在途、货权与到货|[工艺样本](../../docs/297_lc_sc_rawstock.md) · [矿源对照](../../docs/328_lc_emp_ore.md) · [企业原件](../../docs/334_lc_emp_rawstock.md)|分清企业报告期、月度调查和周度发运。实物矿吨、折合碳酸锂吨和成品吨各自保留|
|宏观与贸易|[统计局原表](../public_downloads/nbs_monthly_price_indices.csv) · [链式指数](../derived/nbs_monthly_chain_2020-01_2026-11.csv) · [汇率](../recovered/usd_cny_fred_exchus_2020-01_2025-09.csv) · [下载字典](../public_downloads/data_dictionary.md)|月度指数至 2026-11。中债和中间价 12 月只含月内已有记录。HS283691 进出口各 60 个月至 2024-12，后 46 个方向月请求为空，不补零|
|企业和行业披露|[企业](../public/company_observations_2025_2026H1.csv) · [工信部](../public/miit_industry_2026H1.csv)|22 条企业记录、8 条行业记录。表中“超过”等边界条件见备注，不把半年数复制成每月值|

## 版本顺序

|版本|本机授权表在清单中的名称|新增内容|
|---|---|---|
|[01 原研究月历](../../docs/319_lc_emp_calendar.md)|`07_calendars/emp_calendar_calendar.csv`|78 行、97 列。统一月份键，区别调查期与公布日|
|[02 并列价格源](../../docs/339_lc_emp216.md)|`07_calendars/emp216_join_calendar.csv`|259 行、235 列。2005 年起的早期覆盖仅涉及少数指标|
|[03 钢联交叉核对](../../docs/348_lc_emp_steel.md)|`07_calendars/emp_steel_calendar.csv`|264 行、266 列。原 60,865 个单元格不变，新增列带 `supp_`，附 17 行调查表|

逐月文件仅记录覆盖，不含逐期数值。空白表示该层没有观测，不表示零。`present` 和 `observed` 只标记有记录，`early` 与 `extension` 区分原窗口和延长记录，`partial` 是截断月。钢联 `previous` 指第 257 节原有配对，`body` 为正文，`manual` 依赖登录核对，`later_check` 仅供事后核查。计划按生产月排放。做信息集检验须使用带日期的原表。`stock` 从本次市场比较起月开始，未收录项目内每项更早的调查。

## 归档范围和复核

- 仓库清单列出 44 份现行 CSV。6 份数据或派生表，6 份模板，3 份来源登记，26 份核验或诊断表，3 份模型模拟。模板内的示例行不计为市场样本。本索引、[以前的研究归档](../../archive/2026-11-26_pre_dsge/)和非 CSV 文件单独管理。[原始请求清单](../public_downloads/raw_manifest.json)及[质量报告](../public_downloads/quality.json)保留原路径。
- 本机快照按投入、供给、市场、预告、企业、价格、联合月历、调查和官方表分 9 组，共 51 份表。这里登记的是选定工作表，未把每个计算中间件作为独立数据。`first` 和 `last` 为相应日期列的端点，包括留空待核行。授权原件、商业序列、逐月实际值和路径文件不随本次更新上传。`sha256` 校验原始字节，`sha256_lf` 将 CRLF 转为 LF 后再校验。
- 公开复核用 `python -B scripts/archive_lc_data.py` 和 `python -B -m unittest tests.test_lc_archive_data`。本机另用下方命令检查 341 个官方原始响应、钢联首轮清单、联合月历及各版来源指纹，复制到一个全新目录。缺件时立即停止。本机快照不修改原件。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$dest="$study/数据归档_20261225/复核_$([guid]::NewGuid())"
python -B -X utf8 -W error scripts/archive_lc_data.py --study "$study" --destination "$dest"
~~~

新批次先核对单位、统计范围、时间戳和已有日期。补录、修订和不同来源单列。更新清单时保留旧版提交标识与私有原件，不从当前工作目录自动发布新抓取文件。
