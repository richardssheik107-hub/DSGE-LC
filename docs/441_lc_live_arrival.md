# 441　把需求提前到当月或前两月，六期均衡能否接续

[核验约定](../references/lc_evidence_live_arrival_20261225.json) · [计算](../scripts/lc_evidence/live_arrival.py) · [汇总](validation/lc_evidence_live_arrival_20261225.json) · [测试](../tests/test_lc_live_arrival.py)

[完整验算](../scripts/lc_evidence/live_arrival_verify.py) · [从磁盘复核](../scripts/lc_evidence/live_arrival_report.py) · [市场比较](442_lc_live_arrival_market.md)

**四个五期设定和两个六期设定都通过。** 这项检查说明从指定起点能得到符合原容差的有限期条件解。它不能代替无限期检验，也没有解决[滚动重解](414_lc_live_roll_gap.md)出现的跨期不一致。

## 用哪一段资料确定冲击

[前期实物代理](367_lc_live_demand.md)使用磷酸铁锂与三元 622 的相对量价。沿用[第 384 节](384_lc_live_timing.md)截至 2024 年 4 月的校准，在持续系数 0.8 下，按原规则匹配去持续性、趋势和日历因素后的残差能量。原 1∶2∶1 的整次创新尺度约 0.32078。一次兑现为 0.19243，前两个月对半兑现为 0.27554。改变的是整个消息过程，不能把结果解释为只改兑现时点、振幅不变的效应。尺度单位为模型的对数胜算，不能读作现实终端需求增幅。

对[第 385 节](385_lc_live_timedtree.md)第 1 与第 3 套输入，各自恢复对应的政策、载荷和所有初始头寸。沿用[第 417 节](417_lc_live_deep_credit.md)的劳动者末端闭合、下游债务互补及末期产量与开工调整。保留六个生产约束、机动库存下限和原料账户，逐棵重解。五期均通过后，各自从自由头寸解接出六期。近月限量仅作五期对照。每步允许最多 10 次回溯，全程最多 18 次更新。小树并行与串行结果逐元素相等。

|消息、头寸|深度|更新次数|最大原始误差|最大缩放误差|
|---|---:|---:|---:|---:|
|当期，自由|5|4|2.14e−14|3.64e−13|
|当期，近月限量|5|3|2.49e−14|2.94e−14|
|对半，自由|5|5|2.07e−14|4.33e−13|
|对半，近月限量|5|4|2.24e−14|8.02e−14|
|当期，自由|6|6|2.76e−14|4.19e−13|
|对半，自由|6|9|2.60e−14|1.14e−11|

每个父节点有 8 种实物后继，逐一恢复两种抵押符号、核对 16 个分支，五期每棵 74,896 次，六期每棵 599,184 次。按各自分期重新核算下一期状态、商品与现金账、资产价格条件和不等式。六棵树的下游借款互补条件均无触限节点，最小严格余量均为正，原始和缩放误差都在 $10^{-8}$ 内。两个版本从同一套已保存解读档，以各自输入重算通过。这里没有把重复核验计作更多独立样本。

## 授权复算

保存[前期时序解](385_lc_live_timedtree.md)和两套输入，指定工作稿根目录。原任务为六期两次计算分别设 06:20、07:03 的运行停止时间，均提前收敛。复算省去一次性的日期上限。只读复验可直接令 `$tree="$study/实据校核_20261225/提前兑现A"` 并跳过前两个求解循环。六期建议串行安排以控制峰值内存。

~~~powershell
$study=$env:LC_STUDY
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
$out="$study/实据校核_20261225/时序复算_$([guid]::NewGuid())"
$tree="$out/树"
foreach($i in 1,3){
  foreach($m in 'free','near'){
    python -B -W error -X utf8 -u -m scripts.lc_evidence.live_arrival --study "$study" --archive "$tree" --ix $i --mode $m --depth 5 --workers 4
    if($LASTEXITCODE){throw 'five'}
  }
}
foreach($i in 1,3){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_arrival --study "$study" --archive "$tree" --ix $i --mode free --depth 6 --workers 7
  if($LASTEXITCODE){throw 'six'}
}
foreach($v in 'A','B'){
  python -B -W error -X utf8 -m scripts.lc_evidence.live_arrival_report --study "$study" --archive "$tree" --version $v --dest "$out/$v" --extend
  if($LASTEXITCODE){throw 'check'}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json"
python -B -X utf8 -W error -m unittest -q tests.test_lc_live_arrival
~~~
