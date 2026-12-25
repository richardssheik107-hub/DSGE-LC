# 417　同时执行借款下限与末期产量条件，六期树能否通过

[预设](../references/lc_evidence_live_deep_credit_20261225.json) · [整树求解和复核](../scripts/lc_evidence/live_deep_credit.py) · [独立核账](../scripts/lc_evidence/live_combined_verify.py) · [正式汇总](validation/lc_evidence_live_deep_credit_20261225.json) · [测试](../tests/test_lc_live_deep_credit.py)

**自由头寸和近月限量两棵六期树均通过全分支核验。** 自由头寸下，原有 64 个末端状态的下游债券余额不足。联合重解后，末端有 64 处借款触限，无一越过容差。与同口径五期树相比，两组的库存变化误差缩小，产量和升贴水误差扩大，联合误差均上升。

## 六期树怎样延长

[第 400 节](400_lc_live_endogenous_leaf.md)让末期产量与分线开工联合决定，净加工费恢复为正，但自由头寸、劳动者分担末期调整的一组仍有债券越界。本节只考察劳动者分担的两种头寸情景，沿用 6 号设定、初始状态、价格单位、冲击核与政策导数，不改变借款下限。

采用[第 413 节](413_lc_live_credit.md)的下游动态互补条件，末期消费受预算上限约束。沿用[第 415 节](415_lc_live_combined.md)的独立账本，逐节点检查现金、库存、六项产能、加工净费、债券、期货和抵押余量。自由头寸组以原六期树为初值，联合重求各期决策与状态。近月限量组原解已经满足新增条件，直接复验，未再求解。

## 整树结果

每棵树从第 0 层到第 6 层共有 299,593 个存储节点，末期有 262,144 个。对每个非末期节点展开两种抵押创新及其余三项创新，共核验 599,184 个条件后继。下表的越界、触限和误差均指各自整棵树。

| 检查项目 | 自由头寸 | 近月限量 |
|---|---:|---:|
| 原末期下游债券越界数 | 64 | 0 |
| 最终动态节点借款触限数 | 0 | 0 |
| 最终末期借款触限数 | 64 | 0 |
| 最终末期最小债券余量 | 约 0 | 0.30135 |
| 最终末期最小净加工费 | 0.28731 | 0.28806 |
| 最大原量纲残差 | $2.35\times10^{-14}$ | $7.65\times10^{-14}$ |
| 最大标准化残差 | $1.32\times10^{-12}$ | $3.57\times10^{-13}$ |

自由头寸组末期最小债券余量由约 $-5.19\times10^{-4}$ 变为 $-2.22\times10^{-16}$。按原 $10^{-8}$ 容差记为触限。该处执行的是终端消费预算规则，没有下一期可用于检验动态最优条件。两棵树都从同一类低库存参考状态出发，不能据此判断逐月继承后的债券约束也只在末期生效。

## 共同第四层的市场对照

两种深度均按[第 391 节](391_lc_live_replay.md)计算。每个窗口从参考根重新开始，比较第三至第四层的现货、产量和库存对数变化，以及第四层的 $\log(F_1/P)$。对同一批 4,096 条第四层历史，用 622 材料相对需求与两矿混合成本代理给权，需求按三个月兑现。14 个重叠窗口的评分月为 2024 年 8 月至 2025 年 9 月。表中前四项为对数单位均方根误差，联合列先按各自零基准归一化，再对四项等权合并。

| 头寸与深度 | 现货 | 产量 | 冶炼端库存 | 升贴水 | 联合 |
|---|---:|---:|---:|---:|---:|
| 自由，五期 | 0.08483 | 0.09231 | 0.18700 | 0.02869 | 1.0205 |
| 自由，六期 | 0.08483 | 0.09271 | 0.18293 | 0.03089 | 1.0300 |
| 近月限量，五期 | 0.08475 | 0.09203 | 0.19340 | 0.02879 | 1.0315 |
| 近月限量，六期 | 0.08471 | 0.09263 | 0.18484 | 0.03156 | 1.0376 |

五期对照也通过了借款条件复核。延长一期后，第四层机动库存触零数在自由组由 32 变为 35，近月限量组由 176 变为 240。前者两次均触零的只有 19 个，后者为 144 个。零库存边界仍随规划期限移动，触零仅指可另售的机动部分。

本节检验固定起点下有限期解的可行性和期限敏感性。[逐月滚动](411_lc_live_roll.md)则将上月状态带入下月并重新规划。两种设计的分数不能直接用来判断延续一致性，也不能作为样本外预测或长期均衡已成立的证据。

## 复算

A、B 两版复核记录均与正式汇总一致。授权环境需保留第 400 节五期、六期解和两版复核记录，以及第 391 节数据和上游政策。下列命令默认只读已存解，打开重建开关可在新目录执行完整计算。仅做公开检查时运行最后一条命令。

~~~powershell
$study = $env:LC_STUDY
$live = "$study/实据校核_20261225"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS=$env:NUMEXPR_NUM_THREADS="1"
$tag = [guid]::NewGuid().ToString("N")
$archive = "$live/六期借款A"
$rebuild = $false
if ($rebuild) {
  $archive = "$live/六期借款复算$tag"
  foreach ($mode in "free","near") {
    python -B -W error -X utf8 -u -m scripts.lc_evidence.live_deep_credit --study "$study" --archive "$archive" --mode $mode --workers 4
    if ($LASTEXITCODE) { throw "solve" }
  }
}
foreach ($v in "A","B") {
  $dest = "$live/深树复算$tag$v"
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_deep_credit --study "$study" --archive "$archive" --version $v --dest "$dest"
  if ($LASTEXITCODE) { throw "audit" }
  if ((Get-FileHash "$dest/audit.json").Hash -ne (Get-FileHash "docs/validation/lc_evidence_live_deep_credit_20261225.json").Hash) { throw "archive differs" }
}
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_deep_credit
~~~
