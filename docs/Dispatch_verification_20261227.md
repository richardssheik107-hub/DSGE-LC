# 交货实验复算与结果边界

[结论与定义](625_lc_dispatch.md) · [前置树复算](Delivery_verification_20261227.md) · [聚合 JSON](validation/lc_evidence_dispatch_review_20261227.json)

## 仅用 Git 可执行

在仓库顶层、Python 3.11、已装项目依赖的环境中执行。保留单线程数值库设置，多进程由运行器调度。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
python -B -X utf8 -W error -m unittest discover -s tests -p 'test_lc_dispatch_*.py'
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_release
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_gap_release
python -B -X utf8 scripts/check_repository.py
~~~

公开复核检查代码与登记文件的 LF 哈希、结果摘要的固定指纹、计数、符号、边界和合成用例。不会下载或重建商业数据，不能代替以下本地实算。注册时父版本为 b157a8674d106edb306e64bb02845b54bf717f38，另合入数据和研报登记，发布时以回执所列文件集为准。源文件校验绑定实际内容，不依赖生成回执后才产生的 Git 提交号。

## 授权本地复算

以下为 PowerShell。研究目录、提取版本与命令中的角色须一一对应。原始输入放在仓库外。不要把旧输入、旧输出或符号链接作为新输出。已有产物优先只读回验。

~~~powershell
$study=Join-Path $HOME 'Desktop/组会/碳酸锂DSGE论文工作稿'
$base=Join-Path $study '交付与存量_20261226'
$root=Join-Path $study '交付与货权_20261227'
$archive=Join-Path $study 'Agent/公开数据补采_20261227'
~~~

需有签收的双版归档、前期载荷 571、载荷核查 572、市场 321、排产 359、钢联需求 351、时点与补采页、日行情和授权原始研报转录。#626 使用 D45–53 同一份九行提取表和 33 个新浪合约文件。若缺转录或商业值，公开凭证不提供还原这些输入的办法。授权核查先确认各源归档哈希。回执以及树内数组只在本地读取。

### 独立资料核对

在没有历史输出的干净工作树按以下顺序执行。已有登记时不要重复初始化。#624 既有输出只使用带 --verify 的命令。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_month_smm --register
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_month_smm --archive "$archive"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_month_steel --archive "$archive"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_buffer --study "$study" --archive "$archive"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_spring_calendar --study "$study"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_spring_calendar --study "$study" --verify
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_quote_clock --study "$study"
~~~

前期库存分解、既有开端能容纳的履约量与信息时点为旁证。主体披露另见[信息时钟](Dispatch_source_clock_20261227.md)。单次登记后的 shipping 核验不重复执行 --register。

~~~powershell
foreach ($ix in 1,3) {
  foreach ($mode in 'near','free') {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_ledger --base "$base" --ix $ix --mode $mode
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_floor_bound --base "$base" --ix $ix --mode $mode
  }
}
foreach ($test in 'naive','custody','preopen','cost_clock','ore_clock') {
  python -B -X utf8 -W error -m "scripts.lc_evidence.dispatch_$test" --study "$study"
}
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_shipping --register
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_shipping --study "$study"
~~~

### 从 #571 重解

[逐进程运行器](../scripts/lc_evidence/dispatch_replay.py)默认只打印命令。第二行才启动计算。命令只读前期归档，另建一个与 $base 同级且尚不存在的目录。运行器按依赖顺序串行列出每条命令，原实算在互不重叠的规则、日期与符号组并行。每个 run 都由新进程 verify 在 B 版重新加载并核对，两个版本没有增加样本量。

~~~powershell
$fresh=Join-Path $study '交付与货权_独立复算'
python -B -X utf8 -m scripts.lc_evidence.dispatch_replay --base "$base" --out "$fresh"
python -B -X utf8 -m scripts.lc_evidence.dispatch_replay --base "$base" --out "$fresh" --execute
~~~

1. #607 每臂每规则 4 个分组，每组 44 对，完整后才计算 #608。80 个分组全部通过 A/B 验证。#611 两个纯备货情景接同一父代，复用仍满足要求的原解时也复核新约束。
2. both_half 初次运行的 5 个分组停在期初不相容，曾完成的 150 个算例在 #620 重新绑定签收。冷启动直接由 #620 全量执行，复用计数自然为零，避免刻意制造同一中断。此项是运行历史差异。全新归档的执行秒数、文件签名和浮点尾数不保证逐字相同。
3. #617 对每条规则双版计算，#625 将全部签收与 #620 正式逐对检查、市场输入、分支来源交叉绑定，再取各月支持集合的并。未满窗的 both_half 只出现在尝试台账。#614、616 只用全窗输入。
4. #613、618、619、622、623 使用预先限定的日期与符号。#618、619 重新解后继，固定原开端并重算原始及缩放残差。#623 重新初始化，仍使用同一套约束。对可读的现有结果，调用下列命令只重算核验与汇总，不重新优化。完整源签收检查以新目录的 --execute 为准。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_depth_review --base "$base" --root "$root" --out "$root/depth_review.json"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_opening_review --base "$base" --root "$root" --out "$root/census620.json"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_pool --root "$root" --out "$root/pool625.json"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_roll_review --root "$root" --out "$root/roll_review.json"
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_renewal --base "$base" --root "$root" --out "$root/renewal622.json"
~~~

只有同时具备原发布运行目录和本工作树下五份授权核对记录（month_smm、month_steel、buffer、calendar、quote_clock）后，才执行原发布档核对。此命令严格比较整份聚合，包含中断前复用的 150 对。不要用全新运行代替原目录做逐项相等检验。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_release --private "$root"
~~~

新目录完成主体复算、五份本地核对记录也齐备后，另用下列命令比较。只允许四个规则的 both_half.reused 从原复用数变为零。其余字段均要求精确一致，浮点差异也会单列字段并返回失败。冷目录比较器有合成测试，本次未重新执行整套冷启动。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_cold --private "$fresh"
~~~

## 公开回执读法

- markets 的 hits 依次为实际现货、产量、厂库、当期升贴水、四项同时方向相符的月份数。matching_path 为沿同一条可行分支连续一、二、三期同时相符的窗口数，分母依次为 22、20、17。error_improved 记录相对 #571 的四项等权误差改善方向，基准本身留空。
- full.bias_pp 依次为库存、产量、反号净退出标准化误差的全窗均值，单位为百分点。level 为产量项对未中心化误差平方和的分摊百分比，variation 为中心化版本。
- union 的 near、band 是两档距离，依次为 1e−8 和 0.01 对数单位。这里 near 与规则名里的限仓设定无关。free、parent 是两种重配权重边界。joint 的三数依次为带内、带外、待定。字母 p、q、i、f 对应现货变化、产量变化、库存变化、升贴水水平。分支组合是对数向量的加权均值。
- evidence 中 steel 与 smm 的两行依次为月初和其他周，各行先列分母、同周目标组合数，有后移窗口的另列下一周目标组合数。quote 两个合约依次为有交易的日报日数、点价区间相交数、完整被包含数。
- rolling 中失败是冻结开端的检验结论。后继通过和开端通过分别核算。公开回执不含逐日行情、调查数值、实际日期掩码、企业私档或可恢复的状态树。
