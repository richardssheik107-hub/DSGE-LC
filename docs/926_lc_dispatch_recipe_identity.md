# 926　从原 D 的需求、工资与产品量复核两月恒等式

**原 D 在 20 个自然相邻窗口的 13,824 条连续路径上满足同一个需求恒等式。** 这是对 [925 的首次结果](validation/lc_evidence_dispatch_recipe_absorption_20261230.json)和先前私有核验的事后复核，只检查原方程、地址和调查日期是否一致。未重解、估计或改变原有筛选标准。

## 从两边分别核算

令 $f$ 为机动采购，$L$ 为原合同实提，$P$ 为实价，$\pi=P+\kappa(f-f_*)_+$ 为机动采购的边际价格。下游产品收入为 $R=p_B Y_B$，工资为 $w$，非锂产品产出为 $Y_0$。需求份额 $\omega$ 满足 $\operatorname{logit}\omega=\operatorname{logit}\bar\omega+z$。原 D 两条投入边际条件给出 $R=\pi f/s$、$N=nR/w$。令 $s=0.15,c=0.10,n=0.60$，用 $Y_B=A_B H^\phi N^n f^s L^c$ 代入

$$
\frac{Y_B}{Y_0}=\frac{\omega}{1-\omega}\left(\frac{p_B}{w/A_0}\right)^{-1.5}.
$$

整理得到

$$
Z=z+\log Y_0+1.2\log w
=K+1.2\log\pi+1.125\log f-0.05\log L,
$$

其中 $K=-0.5\log[A_B H^\phi(n/s)^n]+1.5\log(A_0/s)-\operatorname{logit}\bar\omega$。两月相减后 $K$ 消失。程序先用原树的需求状态、工资与非锂产出逐节点检查水平，以防两期相同的错项在差分中抵消，再对照 925 从右侧计算的变化。最大水平残差和差分残差均小于 $3\times10^{-15}$，原容差为 $10^{-10}$。

## 地址与观测

沿用 [816 的原 D](816_lc_dispatch_v2_reference.md) 双行开端和原有策略。两套档案各核验 176 对开端，20 个窗口使用其中 160 对。剔除无后继的两个月，不跨越 2025 年 4 月。同一棵树内有 216 个首月前父节点、1,728 个首月地址，每址保留八个次月后继。2026 年 3 月起窗取第 2、3 层，其余取第 1、2 层。抵押符号和双档复核均不增加样本数。

钢联另刊的全国月耗用按 [901](901_lc_dispatch_hours_demand.md) 保留月总量与半吨显示半径，22 个月中 14 个月通过刊期筛查。两个端点都通过的窗口为前段 1/7、后段 9/13。按 [873](873_lc_dispatch_industry_spot_leg.md) 以第十交易日现货除以统计月 CPI，分别核对收盘与结算档的实价变化。刊期筛查不能证明月内信息已可见。

$Z$ 包含内生工资和非锂产出。实价与边际价、全国月耗用与模型机动采购或合同实提的对应关系仍须另外论证。此处没有用外部数据倒填原树，也不增加 925 的独立市场证据。

## 复算

公开命令校验程序、上游证书及聚合结果。授权本地加 --lab 可从原存档及 925 的首次签收重建两档，不依赖此前的私有核验脚本。

~~~powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_recipe_identity
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_recipe_identity --lab "$lab"
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_recipe_identity
~~~

后续使用模块的 load(lab, ed) 读取已验签的私有面板。month 记录 20 对日期，offset 的相邻端点按左闭右开切分 x 和 Z。x 依次为路径、月份和 $(f,L,P,\pi,z,w,Y_0)$。每窗按开端对、父行、首月支、次月支排列。use_t、real_spot、strict 按窗口和两个月排列，strict 两列同时为真才属于严格窗口。

[登记](../references/lc_evidence_dispatch_recipe_identity_20261230.json) · [汇总](validation/lc_evidence_dispatch_recipe_identity_20261230.json) · [程序](../scripts/lc_evidence/dispatch_recipe_identity.py) · [测试](../tests/test_lc_dispatch_recipe_identity.py)
