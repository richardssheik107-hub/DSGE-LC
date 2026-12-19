# 32j　低消费和持续冲击后的政策复核

[旧方案的失败记录](31b_lc_checks.md) · [固定检验设计](../scripts/lc_evidence/region_scope.json) · [分组汇总与指纹](validation/lc_evidence_region_20261219.json)

## 结论

**新候选 B 在限定样本内通过。** 253,593 次状态评价全部满足原始条件和结算容差。包括 5,929 次已知状态回放、223,280 个路径时点及 24,384 个另行枚举的后继。路径有重合前缀，评价次数不等于独立样本数。原经济方程、三个月合成建设期、四维等概率正负创新、四项 0.01 载荷和持久性均保持。没有替换存档政策。

|检查组|范围|最大原始绝对残差|
|---|---|---:|
|固定重放|R7C 旧异常 164 点，两套后继各 2,624 点，W 的 462 个切换点和一个短脉冲点，S 的 54 点|1.785×10⁻⁹ 以下|
|同号及方向翻转|16 条同号、64 条翻转、160 条短脉冲|3.564×10⁻⁹ 以下|
|曾用于开发的两批续接|各 256 条|3.098×10⁻⁹ 以下|
|新随机续接|同号 36、48、60、65 个月后每种方向独立接 8 条后缀，合计 512 条|3.788×10⁻⁹ 以下|
|新独立常规路径|16 个新种子各 128 条，每条 69 个月|9.692×10⁻¹⁰ 以下|
|另行枚举|复查 164×16 个后继，并在五种前缀后查 16 个方向各 16+256 个分支|1.776×10⁻⁹ 以下|

最大误差为 $3.78764331\times10^{-9}$，发生在 60 个月持续冲击后新接的第 68 个时点（从零计为 67），仍为生产方 E35。原始绝对容差 $10^{-8}$，不靠缩放通过。结算最大绝对误差 $6.51\times10^{-16}$，容差 $10^{-12}$。八项不同单位的可行余量均正，全部库存为零，最低条件价格方差约 $2.41\times10^{-6}$。抵押及产能约束在已检查区域留有余量，不能把未触发约束的结果推广到绑定区间。三条财富方向的中性根与长期分布问题依然存在。

## 解法和冻结顺序

从 `82109af6f6d36349a3cf9f28e767635087362f87` 及其对应的 R7C 资料起步。此前的切换失败、后继及随机样本都按开发资料处理。保留 3,502 个点的原导数，另用 54 个旧失败状态、1,412 个存档点、384 个一般状态、4,800 个分支点、2,688 个续接点，共 12,840 行。同一状态重复具有重复权重。另有 1,008 个探测点与 7,680 个开发对照点。

在已有特征上增加三次项与分母幂次的组合，重点改善低消费附近的刻画。两个方案均作四次离线更新，方程权重及惩罚仅用于拟合。R 给生产方用 4 和 7 次幂，B 用 3、5 和 7 次幂，金融方均用 5 次幂。第四步在三套开发资料中的最差约化误差分别为 $5.3132\times10^{-9}$、$5.0331\times10^{-9}$，按较小值冻结 B 的 4,120 个系数。选择发生在独立验收之前。不同硬件和线性代数库重新拟合可能有末位差异，复核本次运行须读取同一冻结文件。

- 权重 SHA256 为 `36899a4b3b5465fe94d301355f8c2cf4c41d29ab1b89c49188791bd7eaf3a8bb`。
- 运行索引及各组代码、配置、检查时刻、权重和汇总的 SHA256 记在上述核验记录中。使用 NumPy 2.4.6、SciPy 1.17.1。
- 条件残差按 E01—E40 的原始定义检查。每个点保留 431 个检查量的最大值、对应条件和四项债券残差，出现失败另存全部条件。431 是含分支和派生恒等式的记录数。当前决策及每个后继都调用同一规则及其内部预算与结算步骤。验收无重新估计、逐点改系数或按结果换规则。
- 额外检查 1,372 次逐支接口，差异最多 $7.78\times10^{-16}$。再对 16 个分组的最大残差点各自用逐支标量流程复算，并以 60 位精度复算生产方债券条件，差异在 $2\times10^{-16}$ 内。路径另查创新传递、成熟产能、爬坡、在建、上一期产量与采购承诺、持仓和旧期价。未将有限核验写成全局解的证明。

## 复现

在仓库根目录令 `base` 表示已验收工作稿根目录，`reg` 为独立试验目录。已有冻结政策可以从 region_paths 开始，已有完整轨迹从 region_audit 开始。全程使用同一套原件。新目录须位于仓库以外或忽略目录。恢复中断的分块计算会检查已完成部分的哈希。公开核验只运行末两行。

```powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -u -B -X utf8 -W error -m scripts.lc_evidence.region_nodes --base $base --out "$reg/开发网格" --workers 7
$env:OPENBLAS_NUM_THREADS='6'
$env:MKL_NUM_THREADS='6'
python -u -B -X utf8 -W error -m scripts.lc_evidence.region_fit --base $base --root $reg --workers 7
python -u -B -X utf8 -W error -m scripts.lc_evidence.region_fit --base $base --root $reg --workers 5 --variant B --ridge 2e-12
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -u -B -X utf8 -W error -m scripts.lc_evidence.region_compare --base $base --root $reg --workers 6 --variant R
python -u -B -X utf8 -W error -m scripts.lc_evidence.region_compare --base $base --root $reg --workers 6 --variant B
python -u -B -X utf8 -W error -m scripts.lc_evidence.region_policy --base $base --root $reg --candidates R B
python -u -B -X utf8 -W error -m scripts.lc_evidence.region_paths --base $base --root $reg --workers 10
python -B -X utf8 -m scripts.lc_evidence.region_audit --base $base --root $reg --out "$reg/验收复核"
python -B -X utf8 -m scripts.lc_evidence.region_audit
python -B -X utf8 -m unittest tests.test_lc_region -q
```
