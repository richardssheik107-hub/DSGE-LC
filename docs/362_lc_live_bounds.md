# 362　冻结政策能产生多大的同合约重新定价

[预设和种子](../references/lc_evidence_live_branches_20261225.json) · [分支展开](../scripts/lc_evidence/live_branches.py) · [报价范围](../scripts/lc_evidence/live_bounds.py) · [汇总](validation/lc_evidence_live_bounds_20261225.json) · [独立解法](../scripts/lc_evidence/live_hull_check.py) · [交叉验证](validation/lc_evidence_live_hull_check_20261225.json) · [测试](../tests/test_lc_live_hull_check.py)

**旧的小冲击政策能在这些历史上满足方程，但同一合约的月度价格变化远大于模型允许的范围。** 按[第 361 节](361_lc_live_curve.md)第十交易日、25 次实际价格变化，即使把所有历史混在一起取最宽界，收盘仍有 23 次在界外，结算有 24 次。不能把该结果移用到重新定标后的大冲击树。

## 哪个合约发生了变化

记 F₁、F₂ 为当前下月、再下月交割合约，F₁′ 是下个观察日的下月合约。核对代码后，F₁′ 和 F₂ 对应同一交割月。把 log(F₁′/F₁) 拆成两部分，一部分是当期曲线斜率 log(F₂/F₁)，另一部分是同合约重新定价 log(F₁′/F₂)。跨月的实际口径用 CPI 平减，月内比值无需折算。

模型只直接交易一期合约。用一期后前月合约报价为终值，计算三类交易人的边际效用影子估值，并求下列两种更宽松的范围。没有假定三位交易人对第二份合约估值相等，也没有把它加入模型交易。

- 任意非负权重加总为 1，给定每个起点，影子报价可以在所有后继一期报价的最小和最大值间变化。
- 在上述条件上，再要求同一组权重将下期现货重定价到当期一期合约报价，误差不超过 10⁻⁸。保留可行端点及连接两个不同现货价格的边与两条边界的交点。

下表按最宽和附加一期定价限制两种口径列出第十交易日越界次数。每列均为 25 次，观察水平从 2024 年 5 月至 2026 年 6 月。

| 观察量 | 最宽，收盘 | 最宽，结算 | 限制后，收盘 | 限制后，结算 |
|---|---:|---:|---:|---:|
| 当期曲线斜率 | 10 | 8 | 17 | 13 |
| 同一交割月的重新定价 | 23 | 24 | 25 | 24 |
| 前月报价跨月变化 | 25 | 25 | 25 | 25 |

同合约变化的最宽对数区间约为 [−0.00580，0.00580]。跨交易日位置和两种报价核对，前 21、25 次实际变化至少有 17、21 次越界，按 30 次名义变化至少有 26 次越界。25 次实际变化即使允许任意固定水平平移，所需额外对称半宽最少仍为 0.19645 对数点。这个量是市场极差减模型极差的正部除以二，与单次平均误差含义不同。

## 数值与口径检查

复用前期份额政策和三批既有路径，各 16 条，长度 120、240、240 个月，种子依次为 202612251439、202612251732、202612251841。50 个年度分块中，9,600 个起点和 153,600 个后继分别复算原方程，最大误差 6.56×10⁻⁹ 以内；2,457,600 个二期叶点只检查静态账和可行性。重复引用的原路径没有增加独立样本数。

独立程序用另一种凸包算法检查全部起点，再固定每块首尾两个月的 1,600 个状态，解 3,200 个最大、最小线性规划，核对原始可行性和对偶界。两份行情归档的汇总逐字节一致。公开版仅留汇总与文件指纹。单独运行和联跑使用同一 HiGHS 线程配置，避免同一个 Python 进程初始化两套线程池。

```powershell
foreach ($k in 'paired','comparison','untouched') {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_branches --run "$run" --dest "$live/分支复算" --design $k
}
python -B -W error -X utf8 -m scripts.lc_evidence.live_bounds --run "$run" --folder "$live/分支复算" --quotes "$live/曲线A" --dest "$live/判读复算"
python -B -W error -X utf8 -m scripts.lc_evidence.live_hull_check --run "$run" --folder "$live/分支复算" --quotes "$live/曲线A"
python -B -W error -X utf8 -m unittest tests.test_lc_live_bounds tests.test_lc_live_hull_check -q
```
