# 公开历史数据下载审计 2026-12-10

本次使用本地网络下载数据。原件和规范表位于 [data/public_downloads](../data/public_downloads/data_dictionary.md)，含逐请求日志、原文件 SHA256、质量验收和缺口。所有时间范围为源报告时点。

| 来源 | 状态 | 覆盖与样本量 | 缺口和再分发 |
|---|---|---|---|
| 国家统计局 | DOWNLOADED | 2020-01—2026-11，83 个月、12 项指标的环比与同比，共 1992 行。60 份原件本轮实下，106 份使用本机此前保留的官方发布表 | 目标缺失 0 个指标/口径/月，重复键 0，绝对涨跌幅超过 50% 0 个。发布日不可核实留空 0 行。引用数据 CSV 已纳入 Git，完整网页原件留本地 |
| 中国海关 | BLOCKED | 无有效贸易 CSV/Excel | HTTPS 证书校验失败，浏览器报 ERR_CERT_AUTHORITY_INVALID。HTTP 返回 403 CloudWAF（80001）。政务服务与统计服务说明可访问；未证明官方查询需要验证码，未跳过证书。缺碳酸锂进出口总量/额及分伙伴、锂矿进口量/额及分伙伴 |
| UN Comtrade | PARTIAL | 2020-01—2024-12，世界伙伴合计，进口 60 条，出口 60 条。105 条本轮重新实下，15 条来自此前留存的 API 原件 | 缺 46 个流向/月，其中 HTTP 200 空结果 46 个。全部缺口可见 JSON。净重缺失 0、金额缺失 0、净重为估算 68 条。依据使用协议，实值和响应保留在本地 |
| 中债财政部国债曲线 | DOWNLOADED | 2020-01-02—2026-12-09，7 份按年 JSON，1730 个曲线日。3M/6M/1Y 共 5190 条日度数据 | 月均和末次公布值并列，252 个期限/月。期限缺值 0、重复 0、筛查区间外 0。2026-12 为部分月。48 个有值周末日期按官方原样保留。缺明确再分发许可，实值和 JSON 留本地 |
| SAFE / CFETS 人民币对美元中间价 | DOWNLOADED | 2020-01-02—2026-12-10，历史 XLSX 加当年查询，1683 个日度观测、84 个月度汇总 | 无重复或汇率空值，2026-12 为部分月。和原 FRED EXCHUS 重叠 69 个月，CFETS−FRED 平均 -0.02832 元/美元、最大绝对差 0.13851。依法按外汇局网站转载条件保留本地 |

## 来源和观测口径

- 国家数据旧接口返回 403。国家统计局部分发布链接返回 HTTP 200 的 JavaScript 提示页，未从该响应提取数值。有效原件来自官网发布表，包括同一发布内容的官网发布栏目，以及保留原件。完整的总 CPI、总 PPI、购进总指数和九个购进分项覆盖 83 个月。环比与同比分别保留，从发布表中读取。2026 年 1 月 CPI、PPI 均轮换至 2025 基期，带版本列，未拼接水平指数。来源：[官方发布入口](https://www.stats.gov.cn/sj/zxfb/)、[基期说明](https://www.stats.gov.cn/sj/sjjd/202602/t20260211_1962589.html)、[转载条件](https://www.stats.gov.cn/wzgl/202302/t20230217_1912857.html)。
- 中国海关的 2026 税则列 28369100 为锂的碳酸盐。UN 的 HS6 283691 保留返回的 H5, H6，可交叉核验总体，不能替代海关分伙伴明细。宽泛的「其他矿产品」未冒用为锂矿专有编码。来源：[财政部税则文件](https://gss.mof.gov.cn/gzdt/zhengcefabu/202604/P020260428407579725260.pdf#page=31)、[海关服务](https://online.customs.gov.cn/)、[UN 预览 API](https://comtrade.un.org/en/api-docs)、[UN 使用协议](https://comtrade.un.org/en/license-agreement)。
- UN 逐流向、逐月官方预览最多 500 行。本轮日志 HTTP 计数 200: 157, 403: 1, 429: 44。对 429 按 Retry-After 或退避重试；历史重取遇到 2024-05 出口请求 HTTP 403 后停止，该月出口至 2024-12 的缺口由此前留存的官方 API 原件覆盖。空响应或错误从未写为零贸易。只有完整口径键匹配、记录与数字有效的原始响应才被转换为实值。
- 财政部页面的历史查询按年、最长一年。页面公开请求 `historyQuery`，期限 0.25、0.5、1 年，`qxmc=1`。当前用历史模块的年化百分数和返回日期。来源：[官方历史页](https://yield.chinabond.com.cn/cbweb-czb-web/czb/showHistory?locale=en_US)、[官方查询说明](https://yield.chinabond.com.cn/cbweb-czb-web/czb/bzcxsmDown?locale=cn_ZH)。
- 汇率用外汇局历史 XLSX 和 2026 年公开查询。保留每百美元的原单位，再换算人民币元/美元。原有 69 个月 EXCHUS 保持原文件。来源：[历史工作簿页面](https://www.safe.gov.cn/safe/2020/1218/17833.html)、[中间价查询](https://www.safe.gov.cn/safe/rmbhlzjj/index.html)、[转载条件](https://www.safe.gov.cn/safe/flsm/index.html)。

## 文件与复现

[字段字典和本地文件说明](../data/public_downloads/data_dictionary.md) · [质量检查](../data/public_downloads/quality.json) · [原件与转换复核](../data/public_downloads/filing_validation.json) · [原件清单](../data/public_downloads/raw_manifest.json) · [请求日志](../data/public_downloads/download_log.json) · [入口探测](../data/public_downloads/connectivity_probes.json) · [海关手动导出](../data/public_downloads/manual_export.md)。

复现依赖 requests、beautifulsoup4、openpyxl。下例的 STAGE 是独立暂存目录，OLD_PUBLIC 为本机旧仓库 `data/raw/public`（没有旧留存时指定空目录）。本次另在暂存目录保留了首次入口探测、官方发布栏目补查和 API 尾期对照。下载的当前值可随源修订变化，复算本轮数据应保留本轮原件及请求记录。

```powershell
python scripts/download_official_history_20261210.py probe --out STAGE
python scripts/download_official_history_20261210.py nbs --out STAGE
python scripts/download_official_history_20261210.py bond --out STAGE/mof_run
python scripts/download_official_history_20261210.py un --end-month 2024-12 --out STAGE/un_full_run
python scripts/download_official_history_20261210.py un --start-month 2025-01 --end-month 2026-05 --out STAGE/un_2025_run
python scripts/download_official_history_20261210.py un --start-month 2026-06 --out STAGE/un_run
python scripts/download_official_history_20261210.py safe --out STAGE/safe_run
python scripts/audit_official_history_20261210.py --stage STAGE --legacy OLD_PUBLIC --out VERIFIED --fred data/recovered/usd_cny_fred_exchus_2020-01_2025-09.csv
```

## 项目检查

- 现行 unittest 38/38 通过，其中数据入库 3 项独立运行也通过。方程链、冲击、稳态、局部随机解四条只读检查均返回 0，三份数据脚本编译检查通过。未运行归档实验。
- 基线 `check_repository.py` 有 5 项问题：项目阶段/默认检查的两项登记不一致，两个旧汇报 SVG 因 Windows CRLF 检出导致哈希不一致（转回 LF 后与远端 Git blob 相同），`docs/15_data_acquisition_and_calibration_20261210.md` 有控制字符。均在本轮开始时已存在。具体以最新验收记录为准。
- 新数据仅供后续观测口径分析。DSGE 方程、参数、现行模型输入和恢复月度样本未改。
