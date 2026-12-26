# 489　从已披露的库存出发，企业上月的计划是否成立

[求解约定](../references/lc_evidence_delivery_arrival_20261226.json) · [完整分支复查](../scripts/lc_evidence/delivery_arrival_verify.py) · [四期汇总](validation/lc_evidence_delivery_arrival_20261226.json) · [上期计划核验](../scripts/lc_evidence/delivery_parent_optimum.py) · [上期汇总](validation/lc_evidence_delivery_parent_optimum_20261226.json) · [测试](../tests/test_lc_delivery_parent_optimum.py)

**给定开盘，四期条件树通过了数值检查。倒推形成这个开盘的决策，104 个情形的预设排产都没有满足生产方的一阶条件。** 这两项检验问的是不同问题。前者检验接受既定合约与库存后能否继续决策，后者检验上一期企业是否会主动选择这份排产和持仓。

## 开盘如何进入模型

用可在排产公布前取得的最近一期厂库，除以同统计期的钢联实产，换算成覆盖月数。模型端按这一比率和参考产量设定实物库存，再扣除提前备货得到机动库存。该换算没有给出厂库的真实货权。其他开盘状态取参考值。两套需求时序、两种头寸规则各自独立求解。

四项市场数据可共同核对的 22 个月为 2024 年 8 月至 2026 年 6 月，缺 2025 年 4 月。另五个月只做实物核对。2026 年 3 月的近一期库存未能在公告日前单独确认，与 2 月共用 2025 年 12 月末余额，沿同一棵树多走一步。27 个目标月对应 26 个不同开盘。详见[披露日历](Delivery_clock_20261226.md)、[主窗口](../scripts/lc_evidence/delivery_book.py)及[实物延长](../scripts/lc_evidence/delivery_tail.py)。

恢复首个决策时点的需求、共同原材料成本、投资品成本和抵押要求四个二点创新。抵押正负两支在核验可共用控制后才压缩。每个开盘的 8 组控制都逐一展开检查两种抵押符号。每棵树有 4 次转移，末层沿用既有终端条件。A 读入留存的解和分支账，B 另读签收版本，从保存的控制重建全部状态并复核原始方程。两次复核共用已求出的根。

|检查项|结果|
|---|---:|
|26 个开盘 × 4 套规则 × 8 对首期符号|832 / 832 对通过|
|计入两种抵押符号的首期状态|1,664|
|逐节点核对的动态分支，含抵押双支|15,575,040|
|最大原始残差|9.862 × 10⁻¹¹|
|最大缩放残差|9.962 × 10⁻¹¹|
|初值最大误差|0|

一次转移的 16 种符号后继，在每层已压缩的父节点上检查。每个首期状态对应 $16(1+8+64+512)=9\,360$ 个检查项。计数不能用作独立市场样本量。跨库存开盘复用的控制仅作为迭代初值，每一开盘仍逐项验算。原始和缩放残差的验收上限均为 $10^{-8}$，内部迭代目标为 $10^{-10}$。

## 为什么“落在产量范围内”仍然不够

在当前排产交叉项为零的设定下，生产方在上期制定的计划 $H$ 应等于按自身边际效用加权的产量。对一个固定开盘的 16 种等概率结果，记生产方消费为 $c_{I,s}$，则

$$
H^\star = \frac{\sum_s c_{I,s}^{-\gamma_I} Q_s}{\sum_s c_{I,s}^{-\gamma_I}}.
$$

预设的 $H$ 在 104 个情形中都落在下一期最低和最高产量之间，却没有一次等于规定权重下的 $H^\star$。单独检查生产方与下游的持仓最优条件，104 个情形中有 102 个未通过。余下两个情形虽然没有被该项检验排除，仍未满足计划条件。对照已求出的真实模型父节点，四组最大正控误差均小于 $10^{-14}$。这里检验模型内的计划，并未把调查公布的排产当作企业最优计划。

期货头寸达到多头上限时只要求估值减报价非负，达到空头下限时只要求该差非正，内点才要求零。金融方的无楔子公式只覆盖抵押乘子为零的情形。后续固定同一实物开盘，将计划、报价、两个独立持仓与全部续期决策一起求解，另查上期的库存、原料、财务和资源约束。即便这四个共同决策满足必要条件，也不能推出整段前史存在。

## 授权复算

公开源可执行 `python -B -m scripts.lc_evidence.delivery_arrival_verify` 和 `python -B -m scripts.lc_evidence.delivery_parent_optimum` 检查登记、源码指纹和汇总恒等式。原始逐月资料、全部树和分支账仅在授权环境可用。以下命令用于具备第 441 节及签收调查的环境，`$study` 指向已签收工作稿目录，`$new` 指向独立的新输出目录。按顺序执行，任一命令失败即停下检查。

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$study = Read-Host '已签收工作稿目录'
$new = Read-Host '新的私有输出目录'
foreach($ix in 1,3) {
  foreach($mode in 'free','near') {
    foreach($kind in 'book','tail') {
      $tag = if ($kind -eq 'book') {''} else {'后段'}
      $tree = "$new/交付树$($tag)A"
      python -B -X utf8 -W error -m "scripts.lc_evidence.delivery_$kind" --study $study --archive $tree --ix $ix --mode $mode --depth 4
      foreach($v in 'A','B') {
        python -B -X utf8 -W error -m scripts.lc_evidence.delivery_book_report --scope $kind --study $study --version $v --archive $tree --dest "$new/交付复核$tag$v" --ix $ix --mode $mode --depth 4
      }
    }
    $params = @('--study',$study,'--base',$new,'--archive',"$new/首月创新A",'--ix',$ix,'--mode',$mode,'--pair') + (0..7)
    python -B -X utf8 -W error -m scripts.lc_evidence.delivery_arrival @params
    python -B -X utf8 -W error -m scripts.lc_evidence.delivery_arrival_verify @params
  }
}
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_arrival_verify --base $new --archive "$new/首月创新A"
foreach($v in 'A','B') {
  python -B -X utf8 -W error -m scripts.lc_evidence.delivery_parent_optimum --study $study --base $new --version $v --dest "$new/前期检验493$v"
}
~~~

第 489 节复核会检查既有回执。第 493 节还需单独对照 A、B 与既有汇总。若工件有差异，保留新版本并查明原因后再另行签收。已保存的独立复核结果见[价量、库存和分工艺对照](519_lc_delivery_mechanisms.md)。
