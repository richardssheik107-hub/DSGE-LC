# 946　把固定投料放到中间环节，保留后续组装

**只允许在普通月和压力月各做一次第 0 对开端的曲率核对。** 两地的局部联合缺口均有所减小，压力月在 64 个地址中连四个方向都没有同时满足。局部计算没有给出新均衡。

## 为什么区分加工和组装

[945](945_lc_dispatch_nest_conversion.md) 发现单位投料折成的月度变价较接近铁锂报价，但扣除锂盐的金额长期变化很大。[944](944_lc_dispatch_formula_rebase.md) 显示把整个最终品直接解释为铁锂，会显著改变劳动和收入基准。这里保留原 D 的最终需求篮子与固定要素，用一个归一化中间品和两种专用工时替代买方的原生产函数。这个构造只检验工序间不能共用劳动的情形。同质可混的合同实提和机动接货仍按各自的合同支付。

记 $f,L$ 为机动接货和已扣提货损耗的合同实提，$U=f+L$，$N_0,Y_0$ 是用原中心实际实提重算的劳动和最终含锂品产出。参照份额 $s_*=0.584825565$ 来自 [935](935_lc_dispatch_formula_anchor.md)。定义混用程度 $b$ 和分工程度 $c$，只让两者一起从 0 走到 1，其余方向只在原点做拆分。

$$
\log X=(1-b)[0.6\log(f/f_0)+0.4\log(L/L_0)]+b\log(U/U_0),
\quad a=0.25+c(0.25/s_*-0.25),\quad n=0.85-a.
$$

$$
N_m=\ell X,\quad \ell=(a-0.25)N_0/0.6,\quad N=N_m+N_a,\qquad
Y_B=Y_0 X^a[N_a/(N_0 n/0.6)]^n .
$$

令 $\pi$ 为机动边际成本，含原来的紧急接货加价。$h_f=\partial_f\log X$，$h_L=\partial_L\log X$。扣除中间品用工后，最优条件为

$$
V=\pi/h_f,\qquad aR=V+wN_m,\quad wN_a=nR,\quad \mu_L=Vh_L.
$$

加工工资只付一次。$R=p_BY_B$，内部材料边际价值不增加总收入。端点两类接货边际相同，$V=\pi U$。参考单位保持原量级，不强求原中心同时为两种技术的均衡。两路混用后若需要保持两种不同影子价格，端点无法满足。固定加工工时只是一种可否决的假设，不能把企业的其他材料成本全部认作劳动，亦未指定最终品就是方形铁锂电芯。

## 同地址核验

沿 [875](875_lc_dispatch_industry_opening_clock.md) 的报价开端，原创新与原终端不动，存档 A 解方向，B 重新构造全部原式，核对状态传递与求解方向。两个月各 8 对，全程保留全部分支、两个抵押符号的既有等价要求和两种报价。原点精确回退，最大原式或缩放误差 $1.88\times10^{-11}$ 以内，端点静态恒等差 $4.45\times10^{-16}$ 以内，两个步长的读数核对差小于 $1.91\times10^{-11}$。

下表把产量、厂库和两份同码重估对实测的最大绝对误差减 0.01，再在同一地址上取最小值。乐观一栏允许每项使用完整单位步长的导数大小并任选有利方向，按 [929](929_lc_dispatch_clock_screen.md) 另核同一步长与同向约束。

|日期|报价|原缺口|乐观缺口|同一步长缺口|同向闭包可行地址|
|---|---|---:|---:|---:|---:|
|2026 年 1 月|收盘|0.35905|0.33565|0.33565|0/64|
|2026 年 1 月|结算|0.38147|0.35806|0.35806|0/64|
|2025 年 10 月|收盘与结算|0.08462|0.07314|0.07314|31/64|

压力月联合方向上的产量均值绝对误差导数为 −0.00229，厂库为 +0.01048。普通月两项分别为 +0.00384 和 −0.00849。单独加工方向能使某一个同码重估移动超过 0.03。两种报价的乐观缺口均至少减少 0.01，满足事前的小试条件。导数无法约束非线性余项，亦不能用不同地址分别补足各项。

复算时先运行 [切线程序](../scripts/lc_evidence/dispatch_nest_local.py) 的压力月第 0 对，再补齐其余 15 对，最后执行下列汇总。第一步需要保留 [技术实现](../scripts/lc_evidence/dispatch_nest_model.py) 和 875 的签名政策。已封存的目录只复核，新的切线文件使用独立副本。

~~~powershell
python -B -X utf8 -m scripts.lc_evidence.dispatch_nest_local --lab "$lab" --day 2026-01 --lane 0
foreach ($i in 0..7) {
  foreach ($d in '2026-01','2025-10') {
    if ($d -eq '2026-01' -and $i -eq 0) {continue}
    python -B -X utf8 -m scripts.lc_evidence.dispatch_nest_local --lab "$lab" --day $d --lane $i
  }
}
python -B -X utf8 -m scripts.lc_evidence.dispatch_nest_screen --lab "$lab"
~~~

[登记](../references/lc_evidence_dispatch_nest_screen_20261230.json) · [程序](../scripts/lc_evidence/dispatch_nest_screen.py) · [复核](validation/lc_evidence_dispatch_nest_screen_20261230.json) · [测试](../tests/test_lc_dispatch_nest_screen.py)
