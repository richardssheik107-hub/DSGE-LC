# Codex 本地公开数据下载任务：NBS、UN Comtrade、ChinaBond（2026-12-10）

## 目标

在用户本地联网环境中，尽可能下载以下免费官方公开数据，并将通过校验的数据放入本仓库 `data/public_downloads/`。不要覆盖 `data/recovered/core_monthly_panel_2020-01_2025-09.csv`，不要改动DSGE方程或模型参数。

本任务仅处理公开数据。用户本地已有碳酸锂期货/期权日度与Tick数据，不要重复下载或上传原始Tick文件。

## 必须遵守的规则

1. 先检查网络、来源可访问性和API限制；每个下载保存原始响应、请求URL/参数、下载时间、HTTP状态和SHA256。
2. 不要从图表、新闻摘要或搜索片段抄录成月度数据。
3. 不要插值、前向填充、后向填充或把同比率当环比。
4. 保留原频率、单位、季节调整状态、统计口径、修订/初值标记和来源。
5. 官方来源优先。UN Comtrade仅作贸易交叉核验；中国海关官方查询结果优先。
6. 如需登录、验证码、API key、商业授权或付费，停止自动绕过，记录阻塞原因并请用户授权/提供导出文件。
7. 所有下载文件先进入临时目录；校验通过后才移动到 `data/public_downloads/`。
8. 不要提交用户本地期货Tick/Level-2/期权原始数据，亦不要提交任何许可不允许再分发的商业SMM/Mysteel/Wind数据。
9. 不要将半年度/季度数据复制成月度序列。
10. 先阅读 `docs/19_free_public_data_acquisition_guide_20261210.md` 和 `docs/18_authoritative_data_sources_20261210.md`。

## A. 国家统计局月度价格指数

来源：
- https://data.stats.gov.cn/
- https://www.stats.gov.cn/sj/
- 国家统计局月度价格指数发布表。

目标变量：
- CPI总指数（优先月环比；同时保留同比）；
- PPI总指数（优先月环比；同时保留同比）；
- 工业生产者购进价格指数；
- 购进价格分项：燃料动力、化工原料、有色金属材料等可得分类。

目标期间：2020-01至最新已正式发布的完整月份。

步骤：
1. 先使用国家数据网站公开页面的下载/查询功能，定位精确指标名称、指标代码、单位、频率、基期和季调属性。
2. 如果公开接口可直接调用，写可复现下载脚本；保存原始JSON/CSV/XLSX及查询参数。
3. 如果网站要求验证码或交互式登录，停止自动化尝试，生成清晰的手动导出步骤和空模板。
4. 对2026年PPI基期轮换前后进行版本标记；仅在官方提供链接或可复核的重定基方法时构造可比序列。不能直接拼接不同基期指数。
5. 输出 `nbs_monthly_price_indices_raw.*` 和规范长表 `nbs_monthly_price_indices.csv`。

## B. 中国海关与UN Comtrade贸易

### 中国海关官方数据（优先）
来源：https://stats.customs.gov.cn/ 和 https://online.customs.gov.cn/

目标：
- 碳酸锂进口/出口月度数量、金额、贸易伙伴；
- 锂矿/锂精矿进口月度数量、金额、贸易伙伴；
- 记录商品编码版本、计量单位、贸易方式、原产国/目的国。

碳酸锂HS 28369100可作为查询起点，但必须核对中国海关当期税则编码及描述。锂矿不能假定所有矿石/精矿统计编码都等于纯锂辉石。

优先通过官方查询页面下载CSV/Excel；保存查询条件、日期、编码版本和原始文件。遇到验证码时由用户手动完成，不绕过验证。

### UN Comtrade免费公开API（交叉核验）
官方API文档：https://comtrade.un.org/en/api-docs
公共预览API：`https://comtradeapi.un.org/public/v1/preview/C/M/HS`
参数：
- reporterCode=156（China）
- partnerCode=0（World）
- cmdCode=283691（按API可用HS版本核验）
- period=YYYYMM（一次预览请求只允许一个月份）
- flowCode=M 或 X
- motCode=0（如采用总贸易口径需核对）

目标期间：2020-01至最新可用月份。逐月、逐进口/出口请求，控制请求频率，处理HTTP 429/5xx并重试；不要把错误响应写成零贸易。
保留 `netWgt`、`primaryValue`、`qty`、单位代码及 `isNetWgtEstimated`、`isQtyEstimated` 标志。净重kg转换吨时除以1000。
免费Preview每次最多500行且可能有频率限制；如果数据超过限制，使用官方海关数据或用户免费API账号授权，不要假称全量。
输出：
- `un_comtrade_hs283691_monthly_raw/`逐月原始JSON；
- `un_comtrade_china_hs283691_monthly.csv`；
- `un_comtrade_errors.json`；
- `china_customs_lithium_trade.csv`（仅在官方文件实际下载后生成）。

## C. 中债国债收益率

来源：
https://yield.chinabond.com.cn/cbweb-czb-web/czb/showHistory?locale=zh_CN

目标：3M、6M、1Y国债收益率，2020-01至最新可用日期。
优先采用财政部国债收益率曲线，若页面可选择曲线类型，保存所选曲线类型和期限定义。每日数据下载后构造月末值与月均值两种序列，均保留，不预先选择模型最终口径。
如果页面使用动态请求：
1. 使用浏览器开发者工具或页面公开网络请求定位其真实数据接口；
2. 只调用网站公开提供的接口，不绕过登录/验证码；
3. 保存原始响应和请求参数。
若无法批量导出，按年份分段通过官方页面手动导出，记录哪些年份成功、哪些未取得。不得用其他商业平台数字冒充中债官方曲线。
输出 `chinabond_mof_govt_yield_daily.csv`、`chinabond_govt_yield_monthly.csv` 和来源清单。

## D. 汇率补充核对

现有69个月汇率为FRED EXCHUS（美国联储G.5纽约中午买入汇率日均），不是CFETS/PBOC中间价。不要覆盖现有序列。
如国家外汇管理局/中国外汇交易中心公开中间价历史可批量取得，另存 `usd_cny_cfets_pbc_daily.csv`，按月形成中间价月均，并与EXCHUS比较。

## E. 数据验收

每个数据集生成：
- 数据字典（变量名、中文含义、单位、频率、季调、基期/口径、来源、发布日期）；
- 覆盖期、行数、缺失率、重复行、异常值检查；
- 原始文件SHA256；
- 下载日志和请求参数；
- 可复现转换脚本。

特别检查：
- 贸易数量是否为净重、是否估算；
- 进口与出口是否分开；
- CPI/PPI同比和环比是否混淆；
- 2026基期轮换；
- 国债收益率曲线类型、期限、年化单位；
- 月度聚合时流量求和、存量取期末、价格按均值/期末分别保存。

## F. GitHub交付

完成后：
1. 在 `data/public_downloads/` 放入可公开再分发的官方CSV/JSON；原始数据不允许再分发时仅提交脚本、来源URL、元数据和哈希，不上传受限文件。
2. 在 `scripts/` 放入可重复下载脚本。
3. 新建 `docs/20_public_data_download_audit_YYYYMMDD.md`，逐项标记DOWNLOADED / PARTIAL / BLOCKED，不将来源已定位写成已下载。
4. 更新 `data/README.md`、根README和project.json。
5. 运行数据校验测试及现有项目测试；记录确切通过数量和未运行项目。
6. 提交到GitHub main，提交信息说明实际下载范围。
7. 最后给用户简报：哪些数据实际下载、覆盖期和样本量；哪些因验证码/权限/接口限制未取得；需要用户本地手动导出的清单。

## 验收目标

至少尝试取得：
- NBS CPI/PPI/购进价格指数；
- China Customs / UN Comtrade碳酸锂及锂矿月度进出口；
- ChinaBond 3M/6M/1Y历史收益率；
- 可选CFETS/PBOC汇率历史作为EXCHUS对照。

不要改动当前DSGE结构和参数，不做真实估计，直到观测口径经过审核。
