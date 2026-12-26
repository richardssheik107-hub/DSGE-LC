# 519　价量同向的分支很多，为什么逐月比较仍有偏差

[起点及残差](489_lc_delivery_arrival.md) · [方向与连续路径](validation/lc_evidence_delivery_signs_489_20261226.json) · [工艺与库存核验](validation/lc_evidence_delivery_mechanisms_489_20261226.json) · [复算程序](../scripts/lc_evidence/delivery_signed_release.py)

第 489 节恢复了首期创新，仍给定上期排产和头寸。这批有限期条件解能区分三件事：某种走势是否可能、按既定概率求得的平均变化朝哪个方向、沿同一条路径能否接连出现市场上的变化。三者给出的判断有明显差异。

## 一个月内看价量

用 2024 年 8 月至 2026 年 6 月的 22 个目标月。缺少 2025 年 4 月的可比变化，不跨过缺口拼接。2026 年 3 月沿用登记的延迟起点。两个产量口径单列，每个月等权，同月内按原定概率积分。四行沿用[需求兑现与头寸设定](441_lc_live_arrival.md)，当月兑现和两月对半兑现对应的消息尺度也不同。

|需求兑现、头寸|分支中现货价与产量同向占比，约|条件均值价升量降的月份|主口径价量幅度可覆盖|钢联口径价量幅度可覆盖|
|---|---:|---:|---:|---:|
|当月，自由|87%|22/22|2/22|5/22|
|当月，近月限量|82%|22/22|2/22|5/22|
|对半，自由|56%|22/22|7/22|5/22|
|对半，近月限量|56%|22/22|6/22|5/22|

市场中，主口径价量同向 13 个月，价升量降只有 2 个月。钢联分别为 11 和 4 个月。各月能找到与市场同象限的分支。表中最后两列进一步允许按月任意调整分支权重，但要求同一权重同时覆盖价格和产量的变化幅度。对数变化的均值、增长倍数均值的对数、前后水平均值之比的对数给出的覆盖计数一致。这种宽松检验通过也不能据此改变概率。

按[协方差分解](../references/lc_evidence_delivery_signs_20261226.json)，四组同一开盘内的价量协方差都为正。只看各月条件均值时，跨月协方差在自由头寸下为正，在近月限量下为负。早期需求消息项的贡献在当月兑现时为负，对半兑现时为正。最后一层需求项贡献为正，原料项为负。各项来自模型分支，不能直接给历史月份指派冲击。

## 沿同一条路径走下去

同时检查现货价、产量、厂内实物库存的对数变化方向与当期期货升贴水 `log(F/P)` 的符号。每次从窗口起点出发，后面沿同一棵树推进，只用非终端决策。表内为至少存在一条完整匹配路径的窗口数，单元格顺序为主口径／钢联。

|需求兑现、头寸|连续 1 个月，共 22 窗|连续 2 个月，共 20 窗|连续 3 个月，共 17 窗|
|---|---:|---:|---:|
|当月，自由|7／6|1／0|0／0|
|当月，近月限量|7／7|1／0|0／0|
|对半，自由|10／10|3／2|1／1|
|对半，近月限量|10／10|3／2|1／1|

连续三个月的联合方向最多只覆盖 1 个窗口。窗口彼此重叠，不能把这些计数当作样本外命中概率。每个月都用真实库存重新开盘会掩盖部分跨期矛盾。

[按货权拆开库存](../references/lc_evidence_delivery_components_20261226.json)后，四组在 22 个月的条件均值上都持续指向去库。共检查 928 个压缩父状态和 7,424 个子状态，没有可售库存小于等于 `1e-8` 的情形。按月等权合并，模型净去库约 98.35% 来自可售库存，提前履约备货与客户货各约 0.82%。这些比例描述净变化，不能解释为实际库存占比。剩下的问题是为何模型持续给出去库倾向。

## 将产量偏差定位到工艺

[分工艺对照](../references/lc_evidence_delivery_capacity_joint_20261226.json)覆盖 2024 年 8 月至 2025 年 6 月其中 10 个月。比较辉石对云母的相对产量对数变化 `q` 和相对产能对数变化 `c`。产量含自营和委托，模型用启用工位对应的能力近似调查产能。相对负荷变化由 `q−c` 推得。

四组规则在 10 个月中都只有 1 个月的 `c` 单项超出区间，`q` 却有 10 个月超出。即便允许所有分支任意混合，联合检验仍有 10 个月无法覆盖。使用共享坐标轴的读图误差，负荷变化有 5 个月无法覆盖，放宽成独立区间后有 4 个月。

据此追加[自营调配检验](../references/lc_evidence_delivery_dispatch_envelope_20261226.json)。固定上期、总产量、启用工位、委托量和盐湖产量，只允许当月两条矿石路线调配自营产量。每组 10 个月都能找到至少一支在实物上容许目标 `q`。固定原料压力并计及产能约束租，达到目标所需的辉石相对边际成本调整有 5 个月向上、5 个月向下。这个诊断只放宽分配，未同时要求该分支的 `c` 匹配。企业是否有相应到料、成本信息与调整激励，仍需另验。

[回收量核对](511_lc_delivery_recycling.md)表明，补入回收项后仍有跨来源差异。[产线事件记录](512_lc_delivery_events.md)区分点火、首批产出和投产，不能直接据此认定某月满产。前期计划和持仓最优条件也未通过。下一步固定实物开盘并内生求解这些决策，再比较同一批月份。现阶段保留四组对照，不据此进入正式估计。

## 复核

公开环境运行 `python -B -X utf8 -W error -m scripts.lc_evidence.delivery_signed_release --family 489 --check`，只查源码与两份汇总的登记指纹和部分计数关系。授权环境使用第 489 节完整的 `$study` 和 `$base`（该节的 `$new`）。以下命令要求 PowerShell 7.3 或更新版本，并使用未被占用的输出目录。最后一条校验保留的汇总和私有记录。

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
foreach($case in '509:capacity_joint','510:signs','514:sequences','518:dispatch_check') {
  $id,$name = $case.Split(':')
  $out = "$base/联合$($id)组489a"
  $extra = @()
  if ($id -eq '518') {
    $out = "$base/调配518组489a"
    $extra = @('--source',"$base/联合509组489a")
  }
  foreach($v in 'A','B') {
    python -B -X utf8 -W error -m "scripts.lc_evidence.delivery_$name" --family 489 --dest $out --base $base --study $study --version $v @extra
  }
  python -B -X utf8 -W error -m "scripts.lc_evidence.delivery_$name" --family 489 --dest $out @extra
}
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_quadrant --family 489 --study $study --base $base --dest "$base/反证516组489"
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_components --family 489 --base $base --dest "$base/组成517组489"
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_signed_release --family 489 --base $base --check
~~~
