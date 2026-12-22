# 100　只增加三种独立于需求的工艺供给变化，能否解释分化

[第 95 节的工艺限制](95_lc_route_dimension.md) · [调查利用率](99_lc_intensity_dimension.md) · [程序](../scripts/lc_evidence/dispatch_contrast.py) · [汇总](validation/lc_evidence_dispatch_contrast_20261222.json) · [测试](../tests/test_lc_dispatch_joint.py)

**云母相对辉石的产量增速与现货涨幅、总产量增速分别正相关。** 27 个月中，价量齐升有 6 个月，其中 5 个月云母增速超过辉石。反过来看，云母增速超过辉石的 13 个月里只有 5 个月价量齐升，不能将它当成涨价信号。若在共享生产技术下增加三条纯供给过程，允许它们彼此相关，但与原有的需求、成本等消息无关，则当前一阶模型要求的两项期望交叉积要么异号，要么同为零。这个限制与观察到的样本方向有冲突。

## 为什么同一条相对产量不能随意解释为矿源紧缺

将[第 92 节](92_lc_dispatch_equilibrium.md)的 $u_i$ 写成 $\exp(-x_i)$。这里的 $x_i$ 是工艺特有的供料紧张程度。给三条路线各自一个过程，均沿用 $z_m$ 的持续性 0.75，同月创新可有任意固定半正定协方差，跨月独立，且与原有四个冲击在各期正交。仅作切线必要条件检验，没有新建或估计六阶三矿源政策。

工艺份额正比于 $w_i\exp(-x_i)$。两工艺的相对产量变化 $R_{ij}=\Delta\log(q_i/q_j)$ 等于 $-\Delta(x_i-x_j)$。一阶总供给通过 $\sum w_i x_i$ 进入全体决策。用云母候选减无额外紧缩的候选、再除以云母权重，得到纯供料紧张的价格与总产量响应。改用辉石独立求解后重复这一步，两种响应逐项最大差小于 $10^{-12}$。这依赖相同锚点、状态持续性以及线性叠加。

设 $G$ 为单位紧张信号对 27 个月状态变化的响应矩阵，$H_P,H_Q$ 为其引起的价格和总产量对数变化响应，每列对应 69 个创新月份中的一个。$M$ 表示共同的去均值投影。由于每条原料过程的时间响应相同，无论工艺间协方差怎样取，$R_{ij}$ 与价量的期望交叉积都等于同一个未知标量分别乘 $\langle MG,MH_P\rangle$ 和 $\langle MG,MH_Q\rangle$。因此

$$
k=-\frac{\langle MG,MH_Q\rangle}{\langle MG,MH_P\rangle},\qquad
E\left[(MR_{ij})^\top M(\Delta\log Q+k\Delta\log P)\right]=0 .
$$

$k$ 从原模型切线求得，普通窗口为 1.0314，同时扣除年份与日历月后为 1.0175。下面把括号内的组合记为 $Y$。表内相关只用于统一量纲。约束针对期望交叉积，不能把样本相关直接当成总体参数。

## 2023 年 2 月至 2025 年 4 月

|相对产量，分子减分母的对数变化|与月均实际价|与总产量|与 $Y$|逐一删月后与 $Y$|允许各项 ±5 吨后的绝对相关下界|
|---|---:|---:|---:|---:|---:|
|辉石减云母|−0.512|−0.310|−0.497|−0.582 至 −0.435|0.479|
|辉石减盐湖|−0.139|+0.354|+0.080|+0.018 至 +0.212|0.065|
|云母减盐湖|+0.330|+0.551|+0.492|+0.426 至 +0.561|0.472|

- 改用日均总量、月内最后一次实际报价或同时扣除年度和公历月，组合成 8 种口径。每次删月先固定真实相邻月变化，再用剩余月份重新求投影和 $k$。辉石减云母始终为负，云母减盐湖始终为正。辉石减盐湖对口径敏感。三项相对产量线性相关，不可算作三次独立支持。
- 对四舍五入，吨数水平 $q$ 浮动 $d$ 时，对数误差至多 $-\log(1-d/q)$。相对变化将两条路线前后两期的界相加，合计量允许 ±15 吨。正交投影不增大欧氏范数。若投影后两向量为 $x,y$，范数扰动不超过 $u,v$，则交叉积绝对值至多下降 $\|x\|v+\|y\|u+uv$，分母至多为 $(\|x\|+u)(\|y\|+v)$。该界只处理报数舍入。
- 三工艺合计包含云母，存在组成上的机械联系。年度和月份同时处理后只剩 13 个残差自由度。这里未把这组方向当成正式拒绝，也未根据这项诊断倒推冲击或调参。

**下一项应当检验的是，订单增加后，哪类企业还有能力接单。** 同样是现货走高，锁定低成本矿料的自营线、缺矿的边际线和执行客户指令的委外线，扩产的条件不同。先用签约时已经知道的矿料量、计价条款和未占用设备验证差异。若只有事后市场均价，保留缺口。不同工艺有不同持续性、矿源与需求同受一条消息影响，或者生产对订单有不同响应时，以上同一比例限制都可能改变。

```powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$e = Join-Path $base '排产时点_20261220'
$out = Join-Path $base ('相对供应_' + [guid]::NewGuid().ToString('N'))
$env:OPENBLAS_NUM_THREADS='1'
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_contrast --base "$base" --e "$e" --out "$out"
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_joint -q
# 核对主窗口的事件计数，四个输出依次为 27、6、13、5。
@'
import sys
from pathlib import Path
import numpy as np
from scripts.lc_evidence import dispatch_moments as dm
base, e = map(Path,sys.argv[1:])
panel = [v for v in dm.sr.cost.panel(base) if '2023-01'<=v['month']<='2025-04']
x = np.diff(np.log([float(v['mica_t'])/float(v['sc_t']) for v in panel]))>0
up = (dm.observed(base,e)[:,:2]>0).all(1)
print(len(x),up.sum(),x.sum(),(x&up).sum())
'@ | python -B -X utf8 - "$base" "$e"
```
