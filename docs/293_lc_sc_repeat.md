# 293　扩展库存训练后，原路径和存量压力点能否全部通过

[第 285 节规则](285_lc_wealth_stock.md) · [历史输入](256_lc_ratio_joint.md) · [库存压力](269_lc_inherited_inventory.md) · [冻结路径](../scripts/lc_evidence/sc_paths.py) · [同点重放](../scripts/lc_evidence/sc_endowments.py) · [重建与汇总](../scripts/lc_evidence/sc_repeat.py) · [独立核验](../tests/test_lc_sc_repeat.py) · [记录](validation/lc_evidence_sc_repeat_20261225.json)

**三套规则在原来的整批路径与全部库存压力点上均满足数值标准。** 这次只复核第 285 节已冻结的调库系数 4 三套政策。保持四维两点创新及每期全部 16 个分支，当前与下一期均使用同一张规则。没有重新训练，也没有对失败点单独修正。未变动的系数 1 三组不重复计入。

|交叉项系数|120 个月完整路径|240 个月完整路径|两段最大原始残差|原压力超差点|本次压力超差点|压力最大原始残差|
|---|---:|---:|---:|---:|---:|---:|
|0|16/16|32/32|7.265e−9|878|0|1.606e−9|
|+0.5|16/16|32/32|8.638e−9|476|0|2.463e−9|
|−0.5|16/16|32/32|6.563e−9|42|0|1.374e−9|

## 两种检验分开计数

- 从各自锚点及其风险头寸出发。每组 1,920 加 7,680 个决策点，三组合计 28,800 个。每条都按新决策逐月转移。历史种子 202612250001 与 202612250002，首期穷举 16 个符号，长组重复两轮。重建三工艺自营及委托量、两种到货及原料收支，最大差 8.33e−17。
- 固定第 269 节的原始输入，每组 160 个过去状态 × 16 个当月分支 × 8 种初始条件。可售货按稳态月产量的 0.5% 或 1% 增减，分别带或不带同额资金转移。每组 20,480 点，三组合计 61,440 点。旧的 1,396 个超差点全恢复，未出现新超差。这里的起点沿用旧政策历史，并非新路径自然到达频数。
- 两批的原始条件均要求最大绝对值不超过 1e−8，结算替代误差不超过 1e−12，可行余量严格为正。最小余量大于 0.00130，最大结算误差小于 7.11e−18。路径原始残差已接近判据，不向更大扰动外推。

训练扩展发生在发现原始问题之后。这是回归检验，不能再称为未知样本。路径元数据中的 256 指来源章节编号，每组实际使用 48 条路径。training 字段为第 283 节候选档案指纹，correction 才是第 285 节含财富扩展的规则指纹。第 287 节的九条长路径没有加进此表。库存适用范围之外的长期延续、真实样本的拟合和参数识别另行判断。

## 复算

沿用第 285 节的 $base、$old、$night，$day 为新工作目录。若只验现存档案，直接用末两条。

~~~powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
foreach ($l in "separate","plus","minus") {
  $loc = @("--base",$base,"--old",$old,"--root","$night/交互A","--bank","$night/资产存量A","--label",$l)
  foreach ($d in "first","long") {
    python -B -W error -X utf8 -m scripts.lc_evidence.sc_paths @loc --design $d --out "$day/整程A" --resume
  }
  python -B -W error -X utf8 -m scripts.lc_evidence.sc_endowments @loc --source "$night/期初存量A" --out "$day/存量A"
}
python -B -W error -X utf8 -m scripts.lc_evidence.sc_repeat --folder "$day/整程A" --source "$night/期初存量A" --stress "$day/存量A" --out "$day/整程复核A"
python -B -W error -X utf8 -m tests.test_lc_sc_repeat --local "$day/整程A" "$night/期初存量A" "$day/存量A"
python -B -W error -X utf8 -m unittest tests.test_lc_sc_repeat
~~~
