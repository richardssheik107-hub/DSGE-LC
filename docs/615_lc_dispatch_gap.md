# 615　把报告耗用、净进口和厂库放回同一张物量账

[补采目录](../data/catalog/20261227_supplement/README.md) · [对照规则](../references/lc_evidence_dispatch_gap_20261227.json) · [计数回执](validation/lc_evidence_dispatch_gap_20261227.json) · [原六个月](503_lc_delivery_trade.md)

## 新资料改变了哪项判断

原六个月计入净进口后，报告耗用仍大于厂库净退出与净进口之和。按新资料的刊期筛查扩大至 14 个月，剩余差额有 **6 个月为正，6 个月为负，2 个月不能判向**。原来的六个月可以复算，但单向缺口不能外推。这个结果决定模型外部核对的口径。厂库净退出、实际销售和全国耗用需要分别保留。

取钢联月度调研实产 $Q$、冶炼厂月末成品库存 $I$、报告耗用 $U$、进口 $M$ 与出口 $X$，都按碳酸锂实物吨计。沿用[第 498 节](498_lc_delivery_use.md)的定义。

$$
Y_t=Q_t+I_{t-1}-I_t,\qquad B_t=U_t-Y_t,\qquad N_t=M_t-X_t,\qquad R_t=B_t-N_t .
$$

$Y$ 包含损耗，不能把损耗扣两次。在全国实物边界一致的条件下，$R=-\Delta J-L+\varepsilon$，其中 $J$ 是厂外存量，$L$ 是另计的厂外损耗，$\varepsilon$ 汇集调查差异和时间错配。正值与厂外去库、未计供给等相容。负值可来自厂外积库或损耗。工业级进口经提纯后可能再次进入产量，调查企业和统计时点也可能不一致。该余差不能直接分给机动发货、合同交货或某类货权。

### 三个分母

* 进出口有 23 个月，两来源按各自刊载精度核对。22 个月进出口两项均相容，1 个月进口冲突。年表能与月度加总对上，月度冲突仍保留。行业报道转引海关，两套报道可能源于同一张底表。
* 与耗用、实产、相邻厂库配齐 21 个月。其中 14 个月有可核耗用且刊期在月末后、与网址日期相符，另 7 个月刊期冲突或在月内发布。后 7 个月余差均为正，提示样本选择风险。严格口径也不保证当时已经可见。
* 原 22 个月联合市场试验中，14 个月有严格耗用，17 个月有贸易，三者相交只有 **12 个月**。这 12 个月余差为正、负各 5 个月，2 个月不能判向。全国物量账包含联合试验以外的月份，不能把新增资料记为新求解月份。

### 贸易量的时点有没有独立信息

主对照取两来源净进口区间的外包。实产采用逐月刊载半步长，库存采用半吨，耗用采用可核对的显示半步，包括两个月的存档正文数量与公开摘要显示交叉对照。价量估计没有使用这些事后数字。

|严格组，14 个月|缩小绝对缺口|扩大|未定|
|---|---:|---:|---:|
|本月净进口|14|0|0|
|上月净进口|14|0|0|
|下月净进口，仅作错位检验|13|1|0|

无舍入时，若 $N>0$，则 $|B-N|<|B|$ 等价于 $2B>N$。多种时点都可能满足。逐月比较 $|B_t-N_{t-1}|-|B_t-N_t|$ 时两项共用同一个 $B_t$。本月更接近 8 次，上月更接近 5 次，1 次未定。和下月比为 8 次对 6 次。12 个相邻严格变化中，$B$ 与 $N$ 同向 6 次、反向 4 次、未定 2 次。没有跨缺月或首尾回卷。

在原始显示精度内，本月相对上月的合计绝对差更小。逐删单月时 12 组能维持，2 组不确定。各项半步长放至四倍，同期和上月的合计优势无法判定。只剔除冲突月后，13 个严格月同月贸易均缩小绝对缺口。结果支持保留贸易的数量级，尚不能从这些比较反推到货日或合同执行日。错位检验在初步查看符号后开展，属于探索性核查。

## 货权和报价的边界

* SMM 的 18 个周四标签均能由四类货权分项加总，85 条刊载变动与相邻快照相符。总量连续下降的 17 次变化中，15 次至少有一类上升。算术扣除贸易商后，4 次剩余合计转为上升。剔除首期回溯和涉及节假日标签的变化，仍分别有 12/14、3/14。分组描述持货主体，无法据此知道某一厂区内有多少委托料或已付款待提货。
* 剔除回溯后，钢联周三与 SMM 周四有 14 个连续同周变化，总量 14 次同向，上游 10 次同向，贸易 9 次同向。只取两家有四个连续标签的中间 10 次变化，用前周、同周、后周的 SMM 总量比均为 10 次同向。两家总量都在下降，不能由此确认时点相同。钢联贸易商包含代持，不跨调查做吨数差。
* 7—11 月的第十个交易日有 5 个海证代理价，能构成 4 个同报道方月际变化。原东吴表同源新增 0 个月。两套日价 25 个重叠日仍有 1 日不同。分工艺产量 34 个同月同标签配对中 26 个超出显示舍入。排除原刊环比断点影响后，11 个跨来源月变动中 7 个同向、4 个反向。实产不能直接替换有效产能。保留原联合检验期间。

## 复核

公开检查核对代码指纹、计数和合成边界。签收文件中各三元组顺序为正、负、无法判定，相邻变动另按同向、反向、未定排列。原始档案、逐月标签和正文均留在本机。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_gap_release
python -B -X utf8 -W error -m unittest discover -s tests -p "test_lc_dispatch_gap*.py"
~~~

授权复算使用 Python 3.11、NumPy、SciPy、openpyxl 和 Poppler 的 pdftotext。先指定研究根目录 `$study`、原东吴报价簿 `$book` 和仓库外新回执路径 `$receipt`。工艺对照需要原 PDF，月耗用还需要正文核验表。周度脚本默认输出在忽略目录，重跑周配对需指定空目录。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$archive=Join-Path $study 'Agent/公开数据补采_20261227'
python -B -X utf8 -m scripts.lc_evidence.supplement_20261227 --archive $archive
python -B -X utf8 -m scripts.lc_evidence.dispatch_use_bridge --archive $archive
python -B -X utf8 -m scripts.lc_evidence.dispatch_trade_bridge --archive $archive
python -B -X utf8 -m scripts.lc_evidence.dispatch_gap --archive $archive --study $study --out $receipt
python -B -X utf8 -m scripts.lc_evidence.dispatch_gap_release --private $receipt
python -B -X utf8 -m scripts.lc_evidence.dispatch_smm_title --archive $archive
python -B -X utf8 -m scripts.lc_evidence.dispatch_week_pair --archive $archive --dest "local/dispatch_20261227/pair_$([guid]::NewGuid().ToString('N'))"
python -B -X utf8 -m scripts.lc_evidence.dispatch_route_bridge --archive $archive --hicend "$study/真实校准_20261225/工艺延后来源A" --tonghui "$study/改期与市场_20261225/产量延续A"
python -B -X utf8 -m scripts.lc_evidence.dispatch_spot_bridge --archive $archive --monthly "$study/数据归档_20261225/归档A/03_market/emp_market_monthly.csv" --book $book
~~~
