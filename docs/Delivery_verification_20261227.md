# 历史状态、借款约束与库存范围复算

[研究结论和范围](576_lc_delivery_worker.md) · [前序开端](Delivery_replay_20261227.md)

## 授权复算

从[公告更新与前置步骤](570_lc_delivery_announcement.md)中的完整前序归档开始，`$study` 指向授权研究目录，`$base` 指向其下的 `交付与存量_20261226`。先使用未含本组新产物的独立副本运行。子目录不能在 Git 工作树内。第 558、571、575 节分别对应较宽历史范围、前一期幅度、较宽范围加借款互补，均采用第 544 节的早期公告和全部开端符号。第 571 节每种规则分四批，其余每种分两批，逐批或并发计算都按同一编号复核。

~~~powershell
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS="1"
$base=Join-Path $study '交付与存量_20261226'
function Invoke-DeliveryStudy([string]$name, [string[]]$options) {
  python -B -X utf8 -W error -u -m "scripts.lc_evidence.delivery_$name" --base $base @options
  if ($LASTEXITCODE) { throw $name }
}
foreach ($i in 1,3) {
  foreach ($m in 'free','near') {
    Invoke-DeliveryStudy 'memory_local' @('--dest',"$base/开盘切线557",'--ix',$i,'--mode',$m)
  }
}
Invoke-DeliveryStudy 'memory_support' @('--dest',"$base/历史支撑557")
foreach ($i in 1,3) {
  foreach ($m in 'free','near') {
    foreach ($name in 'memory_solve','lag','worker') {
      $paths=@{memory_solve='开盘扰动558';lag='前期载荷571';worker='工人制约575'}
      $last=if ($name -eq 'lag') { 3 } else { 1 }
      foreach ($l in 0..$last) {
        foreach ($a in 'run','verify') {
          $opts=@('--ix',$i,'--mode',$m,'--action',$a,'--lane',$l,'--dest',(Join-Path $base $paths[$name]))
          Invoke-DeliveryStudy $name $opts
        }
      }
    }
  }
}
foreach ($i in 1,3) {
  foreach ($m in 'free','near') {
    foreach ($l in 0,1) {
      foreach ($name in 'worker_extension','worker_descent') {
        foreach ($a in 'run','verify') {
          Invoke-DeliveryStudy $name @('--ix',$i,'--mode',$m,'--lane',$l,'--action',$a)
        }
      }
    }
  }
}
foreach ($slot in 0..7) {
  foreach ($a in 'run','verify') {
    Invoke-DeliveryStudy 'worker_fifth' @('--slot',$slot,'--action',$a)
  }
}
foreach ($rule in 'i1_free','i1_near','i3_free','i3_near') {
  Invoke-DeliveryStudy 'worker_trial' @('--rule',$rule)
}
foreach ($slot in 0,2,4,5,6) {
  foreach ($a in 'run','verify') {
    Invoke-DeliveryStudy 'worker_extra' @('--slot',$slot,'--action',$a)
  }
}
foreach ($r in 'memory_report','news_report','lag_report','worker_report','worker_extension',
               'lag_diagnosis','worker_reconcile','worker_progress','worker_accounts','lag_components',
               'lag_continuity','lag_recenter','lag_deflator','worker_horizon','worker_direction',
               'lag_title','worker_trial','lag_calendar','worker_extra') {
  Invoke-DeliveryStudy $r @('--check')
}
Invoke-DeliveryStudy 'lag_crosscheck' @()
~~~

完整存档重放时，跳过 `memory_local`、`memory_support` 及 `worker_trial --rule` 的新建步骤，只运行 `verify` 和带 `--base` 的报告检查。保留仓库内已发布的公开摘要作参照。使用本提交整套已安装的公开摘要，第 592 节选取试验前也会核验第 581 节。第 594 节仅重建第 582 节初始方向和局部试步。第 596 节重读第 571 节全部分支，核对第 572 和 580 节的已验收分支和调查口径。第 598 节报告读取 `修正试步598` 的双份逐例试步记录并核对原试验。单步效果若要重新计算，须在尚无该目录的副本中运行 `worker_trial --rule`。第 600 节独立重算两版月度库存坐标，第 601 节的 `末期续算601` 需要第 592 节完成的全部候选及检查。第 558 节不齐的月份会保留在失败清单中。第 577 节对满足初始规则的失败对续查，输出写至 `迭代续查577`。第 582 和 592 节分别写到 `下降复查582` 和 `终端后移592`。第 568 节按完整性规则停止输出对应经济比较。第 570 节已单独检验不依赖该组结果的公告实验。第 571 节的前一期幅度只定义历史状态敏感性，不能替代原实验失败的分支。

第 602 节在授权副本上对 A 版的两种历史、四条规则、两类指标逐窗做线性规划。每组按两段月历检查 $8\times9/2+14\times15/2=141$ 个窗口。以不能通过的窗口为区间，每次划去结束最早的未覆盖区间的末月，核对最少须舍弃的月数。这个核验和第 599 节的区间递推使用同一批观测，不能增加样本。

## 公开副本

公开副本的命令只核对摘要、计数、阈值及源码指纹。没有商业调查或私有分支时不能用其替代授权复算。

~~~powershell
foreach ($r in 'memory_report','news_report','lag_report','worker_report','worker_extension',
               'lag_diagnosis','worker_reconcile','worker_progress','worker_accounts','lag_components',
               'lag_continuity','lag_recenter','lag_deflator','worker_horizon','worker_direction',
               'lag_title','worker_trial','lag_calendar','worker_extra') {
  python -B -X utf8 -W error -m "scripts.lc_evidence.delivery_$r" --check
  if ($LASTEXITCODE) { throw $r }
}
python -B -X utf8 -W error -m unittest discover -s tests -p 'test_lc_delivery_*.py' -q
~~~
