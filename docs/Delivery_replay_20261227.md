# 排产、库存与有限期实验复核说明

[结论和限制](549_lc_delivery_plans.md) · [主窗](validation/lc_evidence_delivery_book_20261226.json) · [延长窗](validation/lc_evidence_delivery_tail_20261226.json) · [双期限汇总](validation/lc_evidence_delivery_public_depth_20261226.json)

## 先看两种期限的对照

在首期外生量取中性值的第 480、483 节，分别求解四步和五步树。主窗 528/528 个目标组合、延长窗 120/120 个目标组合通过，包含替代的前期交付安排和相同月份的重复比较。计入锚点后各有 536 和 128 次求解。主窗比较 22 个月，后段 5 个月仅作覆盖核对。两部分都使用已有政策作为终端条件。

两种需求设定、两种持仓、三档交付和两个深度构成 24 个设计。按相同需求、持仓和交付配对，只有 **12 对** 深度比较。最初的公开核验器把两种深度各计一次，错误地要求 24 对。本次修正公开计数并增加拒绝重复计数的测试，未变动树和私有结果。12 对均完整，五步相对四步的期初、后继产量及实物库存均值更低，库存净变化也更低。

在原有报价与排产基准上加入第 484 节的条件加权修正，两种产量口径各有 24/24 项的产量误差下降。价格直接沿用基准，库存与四项联合误差均无一项下降。第 486 节按生产、库存变化、净退出及交货核对，22 个月中 13 个月的产量在允许范围内，进一步要求同一方案覆盖联合实物账后只余 4 个月。

[第 526 节](../references/lc_evidence_delivery_inherited_depth_20261226.json)沿上期开端多走一步，与每月重新开盘比较。18 对普通相邻月、四套设定、两种期限、重设和继承两种处理共 16 组，厂库均值均持续下降。当月兑现、自由持仓的主口径产量方向命中在四步重设与继承中为 4 和 10 次，在五步的两组中为 4 和 5 次。第 519、531、549 节涉及有符号首期或更早内生父节点，不能与本节中性首期的计数相加。

## 便携检查

~~~powershell
python -B -W error -X utf8 -m scripts.lc_evidence.delivery_book_report --scope book
python -B -W error -X utf8 -m scripts.lc_evidence.delivery_book_report --scope tail
python -B -W error -X utf8 -m scripts.lc_evidence.delivery_history_release --check
python -B -W error -X utf8 -m scripts.lc_evidence.delivery_informed_report --check
python -B -W error -X utf8 -m unittest discover -s tests -p 'test_lc_delivery_*.py' -q
~~~

便携命令检查已发布的结构、文件指纹、场景数与数值门槛。调查原表、逐月实量、完整解和第 484、486 节的精确比较证书只保存在授权环境。便携测试的跳过项须单列。

## 授权资料与重解

以下为 PowerShell 7 命令。`$study` 指向归档、校准和已复验实据的共同目录。`$base` 为其中保留第 489、495、510、513、514、515、531 节私档的子目录。使用新的实验目的目录，保留已有结果。没有原档不能从公开摘要逆推出这些输入。所有加速仅用于计算更新步，保存后按原始方程另验。

~~~powershell
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
foreach ($i in 1,3) {
  foreach ($m in 'free','near') {
    foreach ($d in 'ratio','level') {
      $x=@('--ix',$i,'--mode',$m,'--denom',$d)
      python -B -X utf8 -W error -m scripts.lc_evidence.delivery_history --study $study --base $base --dest "$base/历史均衡532" @x
      python -B -X utf8 -W error -m scripts.lc_evidence.delivery_history_replay --study $study --base $base --archive "$base/历史均衡532" --dest "$base/历史复验533" @x
      foreach ($v in 'A','B') {
        python -B -X utf8 -W error -m scripts.lc_evidence.delivery_history_report --study $study --base $base --archive "$base/历史均衡532" --review "$base/历史复验533" --dest "$base/同窗历史538" --edition $v @x
      }
      python -B -X utf8 -W error -m scripts.lc_evidence.delivery_history_report --dest "$base/同窗历史538" @x
    }
    foreach ($action in 'run','verify') {
      python -B -X utf8 -W error -m scripts.lc_evidence.delivery_informed --study $study --base $base --dest "$base/实报排产544" --ix $i --mode $m --action $action
    }
  }
}
~~~

第 532 节按存产比升序热启动，前一个数值解不代表真实上一月状态。第 544 节每个原始分支独立使用第 489 节同一条件的已验解。两条流程均不在复验阶段训练或替换决策。

## 复核既有留存

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_history_release --base $base --check
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_informed_report --base $base --check
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_informed_sensitivity --base $base
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_informed_permutation --base $base --dest "$base/错配反例549" --check
$copy="$base/双深度授权副本"
$work="$base/双深度研究"
python -B -W error -X utf8 -m scripts.lc_evidence.delivery_public_depth --base $base --isolated-root $copy --work $work --summary "$work/汇总/summary.json"
Push-Location $copy
try { python -B -W error -X utf8 -m scripts.lc_evidence.delivery_inherited_depth --dest "$base/继承526组" }
finally { Pop-Location }
~~~

首次生成第 549 节检验时，先用 `python -B -W error -X utf8 -m scripts.lc_evidence.delivery_informed_report --base $base > "$base/审定汇总547.json"` 在新目录保存核对过的汇总，再对错配反例运行不带 `--check` 的命令。不同机器生成的求解文件若数值或指纹有异，须另存并重新核验。私有双深度副本须在非 Git 路径，完整精确比较只允许在该副本重建。
