# 413　让下游在借款上限处做决策，逐月重算能多走几步

[预设](../references/lc_evidence_live_credit_20261225.json) · [逐月求解](../scripts/lc_evidence/live_credit.py) · [独立核账](../scripts/lc_evidence/live_credit_verify.py) · [分支复验](../scripts/lc_evidence/live_credit_report.py) · [正式汇总](validation/lc_evidence_live_credit_20261225.json) · [边界测试](../tests/test_lc_live_credit_verify.py) · [报告测试](../tests/test_lc_live_credit_report.py)

**执行下游借款约束后，深度 3 自由头寸组的八条加权轨迹由全部中断变为全部走完。** 但在 23 个能完整替换下一期决策的检查点，原当期条件无一仍满足容差。借款边界解释了部分路径为何中断，逐月决策的跨期偏差仍在。

## 改了哪条条件

[第 412 节](412_lc_live_roll_failure.md)发现，部分未来分支的下游债券余额低于下限。沿用原下限和现金预算，只对下游执行 E35 的互补条件。设 $s_t=B_{D,t+1}-\underline{B}_D$，$q_t^b$ 为债价，$M^D_{t+1}$ 为下游消费贴现因子，则动态节点满足

$$
0\le s_t\ \perp\ \eta_t=q_t^b-E_t[M^D_{t+1}]\ge0.
$$

尚有借款空间时，债价等于预期贴现因子。借款到顶时允许两者出现非负差额。期货和订单仍按各自原有的消费贴现因子定价。末期下游消费取原目标与预算上限中较小者，末期触限只表示边界规则生效。劳动者和生产者债券仍须高于原下限，金融交易者的抵押要求不变。

## 同一批创新能否连续走完

沿用[第 411 节](411_lc_live_roll.md)的低库存起点、劳动者末期调整、种子 2026122601 和全部序列。2024 年 5 月起继承 27 项状态，至 2025 年 9 月共 16 步。只有父解与新起点完全匹配时才使用旧解作初值，可再尝试继承子树和原锚点。失败即停，不更换序列。下表为走完的条数与计划条数之比，箭头两侧依次为原检查和执行互补条件后的结果。

| 深度与头寸 | 代表轨迹 | 需求与成本加权 | 无条件抽样 | 本次通过的不同前缀 |
|---|---:|---:|---:|---:|
| 3，自由 | 0/2 → 2/2 | 0/8 → 8/8 | 0/8 → 4/8 | 276/280 |
| 3，近月限量 | 2/2 → 2/2 | 8/8 → 8/8 | 3/8 → 3/8 | 275/280 |
| 4，自由 | 0/2 → 2/2 | 未安排 | 未安排 | 73/73 |
| 4，近月限量 | 2/2 → 2/2 | 未安排 | 未安排 | 71/73 |

前缀包含检查点旁支，组内去重。706 个前缀共尝试 729 次，核验 2,088,464 个条件后继。695 个通过，其中 515 个沿用核验无误的原解。按尝试计，32 次违反经济约束、2 次残差超限。按前缀末次尝试计，11 个仍违反经济约束，深度 4 近月限量组的两处都在旁支。

已通过的树中，动态节点有 1,527 处下游债券触限，末期有 75,848 处触限。沿各条轨迹实际采用的新根决策没有一次触限。未来分支必须允许边界生效，即使当月仍有借款空间。不同树的节点共享历史，触限数不能直接解释为现实发生概率。

## 市场误差与跨期条件

采用[第 390 节](390_lc_live_replay_data.md)的整月需求和成本代理作事后加权，树内预期保持 16 支等概率。前两步用于形成需求兑现历史。按第 411 节的口径，对 2024 年 8 月至 2025 年 9 月的 14 个月取组内平均，比较实际现货、原生产量、冶炼库存的对数变化及次月合约对数升贴水。下表为相对零变化或零升贴水的均方根误差，联合列为四项平方均值开根。

| 深度与头寸 | 序列 | 现货 | 产量 | 库存 | 升贴水 | 联合 |
|---|---|---:|---:|---:|---:|---:|
| 3，自由 | 加权 | 0.836 | 1.073 | 1.060 | 1.085 | 1.019 |
| 3，近月限量 | 加权 | 0.838 | 1.070 | 1.071 | 1.124 | 1.032 |
| 3，自由 | 代表 | 0.852 | 1.104 | 1.128 | 1.463 | 1.157 |
| 3，近月限量 | 代表 | 0.853 | 1.096 | 1.152 | 1.505 | 1.175 |
| 4，自由 | 代表 | 0.852 | 1.104 | 1.129 | 1.463 | 1.158 |
| 4，近月限量 | 代表 | 0.854 | 1.097 | 1.155 | 1.504 | 1.176 |

无条件组均未全数完成，不用幸存路径计算全期成绩。自由头寸加权组原先没有完整成绩，不能据此声称市场误差已较原方案下降。近月限量加权组的四项误差与原方案相同。

每组在第一条代表轨迹第 0、3、6、9、12、15 步复查。深度 4 近月限量组第 9 步只有 6 个实体后继通过，保留为不完整。其余 23 处保留当期选择，将原树预定的下一期行动换成各分支重规划后的首期行动。当期原量纲最大误差由不超过 $3.1\times10^{-14}$ 升至 0.0350 至 0.0776，均高于 $10^{-8}$。分项见[第 414 节](414_lc_live_roll_gap.md)。本节针对已知失败开展，不能当作新样本预测或长期均衡验证。

## 复算

两套上游分区的复核结果均与正式汇总一致。授权环境保留第 411 节原归档及其依赖。下列命令默认复验已存解，打开重建开关可在新目录求解。仅做公开检查时运行最后一条命令。

~~~powershell
$study = $env:LC_STUDY
$live = "$study/实据校核_20261225"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS="1"
$tag = [guid]::NewGuid().ToString("N")
$archive = "$live/借款约束A"
$rebuild = $false
if ($rebuild) {
  $archive = "$live/借款约束复算$tag"
  foreach ($i in 0..3) {
    $groups = @("modal")
    if ($i -lt 2) { $groups += @("both","prior") }
    python -B -W error -X utf8 -u -m scripts.lc_evidence.live_credit --study "$study" --archive "$archive" --index $i --group @groups
    if ($LASTEXITCODE) { throw "solve" }
  }
}
foreach ($v in "A","B") {
  $dest = "$live/借款复核$tag$v"
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_credit_report --study "$study" --archive "$archive" --version $v --dest "$dest" --index 0 1 2 3
  if ($LASTEXITCODE) { throw "audit" }
  python -B -W error -X utf8 -m scripts.lc_evidence.live_credit_report --study "$study" --archive "$archive" --version $v --dest "$dest"
  if ($LASTEXITCODE) { throw "join" }
  if ((Get-FileHash "$dest/audit.json").Hash -ne (Get-FileHash "docs/validation/lc_evidence_live_credit_20261225.json").Hash) { throw "archive differs" }
}
python -B -W error -X utf8 -m tests.test_lc_live_credit_verify --study "$study"
if ($LASTEXITCODE) { throw "witnesses" }
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_credit_verify tests.test_lc_live_credit_report
~~~
