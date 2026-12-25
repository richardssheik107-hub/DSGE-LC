# 397　提高期初冶炼库存后，哪些条件树能通过核验

[设计](../references/lc_evidence_live_opening_20261225.json) · [延续求解](../scripts/lc_evidence/live_opening.py) · [独立核账](../scripts/lc_evidence/live_opening_verify.py) · [汇总程序](../scripts/lc_evidence/live_opening_report.py) · [公开证书](validation/lc_evidence_live_opening_20261225.json)

**按四月冶炼库存与原生产量之比设定起点，四期、五期各有 4 套合格解，三期没有沿本次延续路径到达该点。** 最初的实物存量相同，五期树首次决策释放的库存反而更多。增加一期会改变延续价值，不能把不同深度的首期决策串成一条去库路径。

## 改了哪个初值

[第 395 节](395_lc_live_ownership.md)显示，仅改变调查覆盖的货权范围，仍很难解释库存差距。本次读取[第 364 节](364_lc_live_cover.md)保留的 **SMM 冶炼厂库存 U**，另取同期月产量。原生为锂辉石、锂云母和盐湖合计，总量再含回收。四月取 2024 年 4 月 25 日的末次周标签，前期中位数取 2023 年 6 月至 2024 年 4 月共 11 个月各自比值的中位数。周标签与生产月不能证明当时已获完整数据。

将覆盖月数乘以模型稳态月产量，减去原有履约备货和受托货，余量全归生产方机动库存。债务、持仓、订单排程、原料存量等均留在各自基准，未给新增库存附加融资负担。此处给定了货权和资金安排，调查本身未识别两者。期末目标仍以原锚为中心。

首次试跑 `期初A` 将前期总量中位数排在四月原生之前。更正这两个中间目标的顺序后，以 `期初B` 重新运行全部组合。正式证书只取后者。自低锚 0.1415 个月出发，按下表自上而下延续。每个深度均包括[自由持仓](375_lc_live_floor.md)与[次月持仓规模上限](380_lc_live_quota.md)，各配劳动者调整和共同调整两种期末规则，固定第 6 组参数与原冲击核。

|目标及分母|覆盖月数|三期|四期|五期|
|---|---:|---:|---:|---:|
|四月，总量|0.7564|4 通过|4 通过|4 通过|
|四月，原生，主目标|0.8654|4 未通过|4 通过|4 通过|
|前期中位数，总量|0.8826|4 未抵达|2 通过、2 未通过|4 通过|
|前期中位数，原生|1.0927|4 未抵达|2 未通过、2 未抵达|4 未通过|

## 通过与失败的界限

起步 0.1 个月，上限 0.25，失败后将实际试探距离折半，低于 0.0125 则停止。四期达到第三目标的两组均有次月规模上限。三期最后通过的中间值为 0.8245 至 0.8518 个月，五期为 0.9220 至 0.9614 个月。它们只是当前算法探到的位置。[第 399 节](399_lc_live_opening_fold.md)在三期同一中间起点找到了不同合格解，不能从延续停滞断言经济不可行或解唯一。

- 141 次尝试中，26 个正式目标和 55 个中间步通过。60 次失败中，四期次月上限、劳动者调整的最高目标有一次矩阵奇异，未产出解数组。其余 59 次保留了候选树，独立复验均有原式和缩放误差超限，涉及预算、资源、库存及债券条件。四期次月上限、共同调整的最高目标还违反严格余量要求。
- 对有数组的 140 棵树，从初值重建状态，展开抵押冲击的两个符号，逐父节点核对全部 16 支，共 4,890,304 个后继。原式和缩放门槛均为 $10^{-8}$，状态衔接 $10^{-11}$，结算 $10^{-12}$。26 个正式通过目标的独立动态原式、缩放和结算最大误差分别约为 $6.81\times10^{-12}$、$6.88\times10^{-12}$、$1.34\times10^{-17}$。
- 主目标下，所有非末端节点均无加急，费用同为零。按稳态月产量计，首次决策实物释放量在自由持仓下由四期的 0.0782—0.0784 增至五期的 0.1009—0.1010，在次月上限下由 0.0906—0.0909 增至 0.1093—0.1096。[第 405 节](405_lc_live_flat_end.md)另改期末库存规则检验幅度。[第 398 节](398_lc_live_opening_replay.md)和[第 407 节](407_lc_live_dated_opening.md)分别检验固定和逐月起点下的市场表现。

## 复现

在含上游授权资料和既有低锚解的独立副本执行。需全量重解时使用空的 `期初B` 路径，已有正式解可跳过第一段循环。两批复验读取同一份解，分别核对 A、B 上游版本。两份 `audit.json` 与公开证书 SHA256 相同。

```powershell
$study = $env:LC_STUDY
$live = "$study/实据校核_20261225"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach ($d in 3,4,5) {
  foreach ($m in "free","near") {
    foreach ($t in "worker","shared") {
      python -B -W error -X utf8 -u -m scripts.lc_evidence.live_opening --study "$study" --out "$live/期初B" --mode $m --term $t --depth $d
      if ($LASTEXITCODE) {throw "solve"}
    }
  }
}
foreach ($v in "A","B") {
  $out = "$live/期初复验重放$v"
  python -B -W error -X utf8 -m scripts.lc_evidence.live_opening_report --study "$study" --archive "$live/期初B" --version $v --dest "$out"
  if ($LASTEXITCODE) {throw "audit"}
  python -B -W error -X utf8 -m scripts.lc_evidence.live_opening_report --study "$study" --archive "$live/期初B" --version $v --dest "$out" --join
  if ($LASTEXITCODE) {throw "join"}
}
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_opening_verify tests.test_lc_live_opening_report
```
