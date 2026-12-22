# 146　用次月合约给模型持仓定一个数量上限

[来源与下载](../scripts/lc_evidence/position_sources.py) · [计算](../scripts/lc_evidence/position_capacity.py) · [结果](validation/lc_evidence_position_capacity_20261223.json) · [逐约核查](149_lc_position_bars.md) · [测试](../tests/test_lc_position_capacity.py)

**合并统计的四个方向都对，也可能需要超过市场总量的持仓。** 在 15 个月的主批比较中，72 个设计只有 5 个至少有一条模拟历史能在每个月装进次月合约的单边持仓。换成所有未到期合约，71 个能放下。这个差别意味着，一期合约代表次月具体合约，还是多期限风险的集合，会实质改变模型的经济解释。

## 先查真实市场能容纳多少吨

- 中国期货业协会[月度统计](https://www.cfachina.org/servicesupport/researchandpublishin/statisticalsdata/monthlytransactiondata/)的[2023 年末](https://www.cfachina.org/servicesupport/researchandpublishin/statisticalsdata/monthlytransactiondata/202401/t20240102_63316.html)、[2024 年末](https://www.cfachina.org/servicesupport/researchandpublishin/statisticalsdata/monthlytransactiondata/202501/t20250107_77901.html)、[2025 年末](https://www.cfachina.org/servicesupport/researchandpublishin/statisticalsdata/monthlytransactiondata/202601/t20260109_85987.html)附件，逐月提取碳酸锂期货行，排除期权。另查 4 份同期附件。月末持仓是存量，当月成交是流量，两者不可互换。
- 按[上市业务细则](https://www.cnstock.com/image/202307/11/20230711153418761.pdf#page=2)第八条，每手折合一吨。[投资者问答第 62 问](https://edu.xzfutures.cn/upload/file/20200520/1589952606.pdf#page=19)给出单边统计口径。交易所网页直连出现证书主机名不符，本次以本地核验过的两版原细则、年度附件和独立行情交叉核查。原始日线为新浪，月度核对不能替代交易所逐约原件。
- 2023 年 7 月至 2025 年 9 月，33 份合约共 6,119 行，535 个行情日。月末持仓与协会当月栏相符 26/27，有下一月可交叉核对的上月栏相符 26/26。[2024 年 1 月](https://www.cfachina.org/servicesupport/researchandpublishin/statisticalsdata/monthlytransactiondata/202402/t20240202_67095.html)当月栏 137,188 手，[2 月](https://www.cfachina.org/servicesupport/researchandpublishin/statisticalsdata/monthlytransactiondata/202403/t20240305_68972.html)回列 252,537 手，日线汇总与后者相符。两值原样保留。月成交量相符 23/27，2023 年 8 月及 2024 年 2、5、9 月有差异，不拿成交量补持仓缺口。
- 实际比较用 2024 年 6 月至 2025 年 8 月每月第 10 交易日的**日终**持仓。剔除当天到期合约，其他 11 份逐一核实。独立数据复原见[第 149 节](149_lc_position_bars.md)。月产量取锂辉石、云母和盐湖三路线，不含回收。两项都是事后规模核对，未当成下单时已知的信息。

## 净头寸怎样换成最低需要的持仓

生产、下游、金融三方的净头寸为 $h_I,h_D,h_F$，同一合约清算要求三者相加为零。把同一部门内部的相反头寸尽量抵销，单边最少需要

$$
H=\sum_j\max(h_j,0)=\frac12\sum_j|h_j|=\max_j|h_j|.
$$

末个等号适用于三个部门。即使金融方净头寸很小，生产和下游的对冲仍可能占用很大规模。在 $t+1$ 的状态中取 $t$ 决策的头寸，并核对其开仓价格与 $F_t$ 一致。不能将当前状态里的旧仓和当前产量直接配对。

若模型代表全行业，且模型的一期净敞口均由次月合约承载，一个必要条件是每月 $H_t/Q_t\le OI_t/Q_t^{调查}$。模型分母为该条模拟历史当月产量。右侧表示最多能容纳几个月产量的头寸。这里已将全市场可用持仓都让给模型，忽略其他参与者和限仓约束。超过上限说明这套具体映射不成立。通过上限不能说明真实生产商实际持有这样多的空头。

若只代表产量占比 $\lambda$ 的参与者，固定占比的上界为 1 和所有月份“右端除以左端”中的最小值。另放宽月份配对，把两串比值分别从小到大对齐。对任一给定占比，若第 $i$ 小的需要量大于第 $i$ 小的容量，后面的需要量也无法放进前 $i$ 个位置。因此同序配对已给出任意月份匹配的最宽界。

## 与价量、价库、期现关系同时核对

沿用[66 组](126_lc_policy_calendar.md)，另加[联合分线两组](132_lc_plant_queue.md)与[委外选择四组](134_lc_toll_choice.md)。共 72 个设计、70 份不同系数。主批每组 32 条，第二批每组 8 条。表内月度比率取 15 个月的中位数。组合数表示“设计 × 模拟历史”，各格共用冲击，不能作为独立样本量。

|给定的市场容量|中位数|主批逐月通过|其中同时满足四方向|第二批逐月通过|其中同时满足四方向|
|---|---:|---:|---:|---:|---:|
|第十日次月|.728|85/2304|9|20/576|6|
|次月在前十日的最高持仓|.901|147|13|35|7|
|第十日最大单一合约|4.156|602|44|151|18|
|第十日全部 11 份|7.256|2272|59|568|18|
|次月除以 15 个月平均产量|.663|74|9|16|6|
|次月除以含回收的产量|.652|69|9|15|6|

不要求容量时，四方向同时成立为 59 和 18 个组合。允许任意重排次月容量则联合通过 12 和 7 个。前 11 个月按日历对齐的联合通过数为 3 和 7。改变容量情景时保持同一套期现价格序列，不代表改用远月后价差仍会相同。

**为什么 9 个组合只有 3 条历史。** 按次月、15 个月，三类设计都在主批编号 14、18、28 以及第二批 5、6 通过（零起算）。三者共用同一份冲击序列，分别是三期需求 1∶2∶1 的共同开工、分线开工和固定委外对照，均为共同成本传递、库存调整 4。相同的冲击不能算三份独立证据。主批三组分别有 26、27、26 条仅通过容量。对照的 3∶2∶1 共同开工在两批长窗也能给出四个合并方向，但主批月度需要量的中位数达 1.40 倍月产量，按每条历史最紧月份算，参与比例上限中位数仅 12.9%。2025 年 5 月的次月持仓尤其小。

## 新的矿源候选面临更强的约束

[原料实验](144_lc_feed_boundary.md)的四个零风险极限持仓单独比较，不计入前面的路径数。此处以锚点产量归一。共同成本下，即用和储备两组最低需要量分别为 2.31 和 2.52 个月，次月合约可容纳 2 和 1 个月次。差异成本下为 8.42 和 8.06 个月，次月均为 0/15，即使放宽为 11 份合约合计也只有 6/15。原料机制对减产的解释不等于期货头寸也有现实支撑。[第 148 节](148_lc_contract_hedge.md)检查实际结算口径能改变多少。

## 复算

需已有本地逐合约行情、第一阶段产量表、72 个设计的冻结归档及其母政策。下载脚本遇到校验不符即停止。公开版本只包含合并统计、来源与文件指纹。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = "$base/排产时点_20261220"
$d = "$base/供需与库存_20261222"
$n = "$base/夜间推进_20261223"
$run = "$n/复算_$([Guid]::NewGuid())"
python -B -X utf8 -m scripts.lc_evidence.position_sources --out "$n/持仓口径"
python -B -X utf8 -W error -m scripts.lc_evidence.position_capacity --root "$n" --base "$base" --out "$run/持仓检验"
python -B -X utf8 -m unittest tests.test_lc_position_capacity -q
python -B -X utf8 -c "from tests.test_lc_position_capacity import histories;from pathlib import Path;import sys;histories(Path(sys.argv[1]))" "$n"
```
