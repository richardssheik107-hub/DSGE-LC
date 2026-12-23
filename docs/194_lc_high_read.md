# 194　高库存能让企业暂停加急多久

**在四个月的条件实验中，期初额外给 0.20 个月的产量，企业只在首月免于加急。给 0.36 个月，前三个月都不用加急。给 0.50 或 0.60 个月，四个月内均不用加急。** 把终端预测当作下一期决策继续使用时，1,120 个抽查点全部超差。只报告给定终端预测下的短期响应。

[求解](../scripts/lc_evidence/high_solve.py) · [参考路径](../scripts/lc_evidence/wealth_path.py) · [终端规则](../scripts/lc_evidence/transient.py) · [冻结复核](../scripts/lc_evidence/high_read.py) · [逐案结果](validation/lc_evidence_high_read_20261223.json) · [财富复算](../scripts/lc_evidence/high_wealth.py) · [财富结果](validation/lc_evidence_high_wealth_20261223.json) · [独立检查](../tests/test_lc_high_read.py)

## 首月为什么能留住更多可售货

沿用[第 177 节](177_lc_main_candidate.md)的共同成本和分工艺成本两套 G6，各取初始创新编号 0、14。只给期初可售库存增加一笔实物禀赋，增量按稳态月产量 $Q^*$ 计，不抵扣债券财富。不开启降载或额外正常提前交付窗口。下表选用终端保留现货报价、调整工资的方案（wage）。每行取四组结果的范围，价格和产量相对本组不增库的同月基准计算。后续各月对全部历史的 $I_t/Q_t$ 求等权平均。

|额外期初存货 / $Q^*$|首月末可售库存 / 产量|第四个月末可售库存 / 产量|首月现货变动|首月期货变动|首月产量变动|
|---:|---:|---:|---:|---:|---:|
|0|4.12%–4.14%|4.06%–4.19%|基准|基准|基准|
|20%|19.94%–19.97%|11.41%–11.57%|−4.48% 至 −4.37%|−3.05% 至 −2.92%|−1.00% 至 −0.90%|
|36%|33.45%–33.51%|17.78%–17.97%|−6.96% 至 −6.77%|−5.12% 至 −4.88%|−1.81% 至 −1.64%|
|50%|45.98%–46.07%|24.47%–24.71%|−8.51% 至 −8.27%|−6.43% 至 −6.13%|−2.32% 至 −2.10%|
|60%|55.15%–55.28%|29.98%–30.26%|−9.45% 至 −9.17%|−7.22% 至 −6.88%|−2.63% 至 −2.38%|

期初可售货可以直接满足提前交付需求，存货逐月消耗后，加急缺口重新转正。以增库 36% 为例，首月新采购承诺比基准高 2.96%–3.04%，下月计划产量低 1.42%–1.64%。首月现货降幅大于期货，第四个月全部 16,384 个分支均恢复加急。四组不增库基准全程加急。

增库 36% 和 50% 的首月库存比例分别超过[第 186 节](186_lc_free_stock_floor.md)两种调查范围下 31.10% 和 44.07% 的最低峰值。那些下界约束的是整段日历中至少一个月的峰值。这里从外部赋予期初存货，尚未解释企业此前为何积累这些货，也未逐月联合匹配两张调查表。

## 哪些日期真正解过均衡

[第 193 节](193_lc_duration_read.md)直接接回原 G6，高库存下很快超差。本次沿条件均值路径逐月更新局部近似的中心与斜率，末端由 G6 提供近似。$T$ 是这条参考路径的月数。实际联合求解只有 $H$ 个月，覆盖 $t=0,\ldots,H-1$。每期预期仍枚举全部 16 个等概率创新，均值路径仅用来定位近似中心。验证读取冻结控制，重新构造全部状态。仅担保品不同的分支共用相应控制，逐一核账。

原始残差上限 $10^{-8}$，结算误差上限 $10^{-12}$，可行余量严格为正。共 80 组、267,600 个树内动态节点通过，最大残差 $9.92\times10^{-12}$，含全部 $t=H$ 后继的静态账检查。到 $t=H$，单独取创新编号 0 和 15 构成的全部 $2^H$ 条历史，沿同一局部规则再展开各自 16 个后继，检验这期决策本身的动态最优性。下表末列是各组抽查峰值的范围。

|$T$ 月|$H$ 月|终端调整对象|树内通过组数|延续超差点数 / 抽查点数|延续误差峰值|
|---:|---:|---|---:|---:|---:|
|24|3|现货|20/20|160/160|0.003735–0.003792|
|24|4|现货|20/20|320/320|0.005001–0.005488|
|24|4|工资|20/20|320/320|0.000879–0.001148|
|48|4|现货|20/20|320/320|0.005001–0.005488|

## 终端报价与财富要分开查

库存商和下游各自继承的期货头寸，相对参考头寸多出的结算款会改变其可用财富。先按局部预测现货 $P_0$ 计算这笔差额，再为满足 CES 价格指数调整现货至 $P_1$，会让预测所用的相对财富少计或多计 $(h-\bar h)(P_1-P_0)$。这里 $h,\bar h$ 是实际和参考的上期头寸，$P_0,P_1$ 指同一时点调整前后的两个报价。

- **调整现货（price）**。终端按仅担保品不同的重复分支合并后，174,080 个状态中有 174,076 个的相对财富偏差超过 $10^{-12}$，最大 $3.15\times10^{-6}$。延续抽查的 12,800 个后继中也有 12,084 个超差。此方案只保留作敏感性比较。
- **调整工资（wage）**。保留现货报价，终端 81,920 个合并状态及抽查的 5,120 个后继均无上述偏差。两种方案按最终报价重算的四方预算、净结算和资源账误差均小于 $1.34\times10^{-15}$。实际资金收支配平，仍可能用错预测财富。

固定 $T=24,H=4$，换用工资调整后，首月库存产量比的最大差异不足 0.00057 个百分点。但独立重算发现，工资方案 320 个延续点的债券与库存最优条件仍全部超差，最大误差分别为 $1.15\times10^{-3}$ 和 $6.26\times10^{-4}$。即使未增库也出现超差。第 195 节需单独检验延续规则，现阶段不能把这四个月的解逐期滚动使用。

## 复核与重算

公开测试核对代码指纹、两份汇总的求解来源和判定规则。本地检查再比对 A 版原归档，独立计算抽查路径的四方债券、三方期货及可售库存最优条件。

~~~powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$root = Join-Path $base '夜间推进_20261223'
$bench = Join-Path $base '高库存持续降载_20261223'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -X utf8 -m unittest tests.test_lc_high_read -q
python -B -X utf8 -m tests.test_lc_high_read --local "$root" "$bench/高库存求解A" "$bench/高库存复核A" "$bench/高库存财富A"
~~~

从授权的 G6 归档重新求解时，接上面的路径设置，在新目录执行。新压缩包的时间戳可能改变，单独核验其指纹后比较数值。

~~~powershell
$work = Join-Path $bench ('高库存复算_'+[guid]::NewGuid().ToString('N'))
$solve = Join-Path $work '求解'
$review = Join-Path $work '复核'
foreach ($role in 'reference','alternative') {
    foreach ($sign in 0,14) {
        python -B -X utf8 -m scripts.lc_evidence.high_solve --root "$root" --out "$solve" --role $role --sign $sign
        python -B -X utf8 -m scripts.lc_evidence.high_read --root "$root" --src "$solve" --out "$review" --role $role --sign $sign
    }
}
python -B -X utf8 -m scripts.lc_evidence.high_wealth --root "$root" --src "$solve" --out "$work/财富"
@"
import sys
from pathlib import Path
from scripts.lc_evidence import high_read as hr, high_wealth as hw
v = hr.collect(Path(sys.argv[1]))
w = hr.validate(hr.read(hr.OUT))
for key, row in v['jobs'].items():
    hr.require(row['results'] == w['jobs'][key]['results'], key)
z = hw.validate(hr.read(Path(sys.argv[2])/'audit.json'))
for key, row in z['jobs'].items():
    hr.require(row['cases'] == hr.read(hw.OUT)['jobs'][key]['cases'], key)
"@ | python -B -X utf8 - "$review" "$work/财富"
~~~
