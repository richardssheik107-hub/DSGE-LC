# 504　同一祖期能否同时满足交货、劳动与资源约束

[预先登记](../references/lc_evidence_delivery_prior_resource_20261226.json) · [反推程序](../scripts/lc_evidence/delivery_prior_resource.py) · [合成测试](../tests/test_lc_delivery_prior_resource.py) · [第 441 节正控来源](441_lc_live_arrival.md)

## 适用条件

从同一开局按原顺序取足 16 个等概率后继，核对抵押成对控制和共同继承量 $X$。下标按程序从零起算。祖期指产生这 16 个后继的共同父节点。要求[第 494 节](../scripts/lc_evidence/delivery_reverse.py)反推及[第 500 节](../scripts/lc_evidence/delivery_production.py)单期生产检查相容，祖期自由库存选择 $I=X[18]>0$，工人、生产者与下游债券均为内点。只检验金融交易者抵押严格松弛的分支。给定第 494 节债价 $q$，四类主体的祖期消费分别为

$$
c_j=\left[\frac{q}{\beta\,\mathrm{mean}_r(c_{jr}^{-\gamma_j})}\right]^{1/\gamma_j}.
$$

候选点仍须直接检验 $qB_F-\kappa P|h_F|>0$。期货估值相等不足以推出抵押松弛。

当末段消息权重与祖期待兑现的末段消息均为零，祖期需求状态为 $z_-=(X[23]-\mathrm{later}\,s\sigma)/\rho_0$，其中 $\sigma$ 是整次消息尺度。按基准消费权重的对数胜算加 $z_-$ 得到 $\omega$。分别计算 $s=-1,+1$，另容许 $s=0$ 的初始化。任意外加的样本前消息不在检验范围内。

**修订依据。** 祖期收到了正负消息，仍可能使用外生给定的更早订单和产量。半期兑现时，两种消息下的需求权重也不同于零消息初始化。因此分别保留带符号的两种前史，各自再计算一次放宽版。前史要求再前一笔订单为正，且再前期产量受当时开工能力约束。放宽版和零消息初始化仅要求旧产量和旧计划为正，保留本期交货、产能和预算条件。

## 从一笔报价到一份预算

**交货和调度。** 记 $n$ 为扣除紧急交付抵减后的现货价，范围由第 494 节的净价上界和非负期初库存共同限定。设 $Q=X[4]$，$\nu$ 为存续率，$E=eX[19]/\nu$ 为本期新增预留量，$T$ 为来料加工量，$d$ 为紧急交付份额。由 E24 的库存内点式和实物流量式，

$$
\begin{aligned}
J&=J_{\rm raw}+n/k_I,& S&=Q+\nu J-I-T/\tau,\\
L&=(T/\tau-E)/(1-e),& P&=n+du[d(Q-I-E)-(1-d)\nu J]_+ .
\end{aligned}
$$

$J_{\rm raw}$ 是第 494 节库存式的未截断截距，$J$ 是祖期期初自由库存，$S$ 是灵活销量，$L$ 是祖期到期量。紧急量可为零。

沿用第 500 节的自营供给 $F(h)=\sum_i O_i\min\{U,r_0+(h-\rho_i)/s_i\}$。$h$ 为共同边际成本增量，$O_i,\rho_i,s_i$ 分别为自营工位、原料影子价与工艺斜率。令 $A$ 为全额预付单价，$g=(A-s_0-n)/\tau$，$G(T)$ 为加工线加权边际成本相对基准的增量加上错配项 $\xi(T-\theta Q)$。先解 $T+F(G(T)-g)=Q$。若加工上限先触及，则令 $T$ 等于该上限，再由 $F(h)=Q-T$ 反推非负加工租金总量 $h-G(T)+g$。自营满载已包含在 $F$ 内。

**劳动与需求。** 给定 $\omega$，令 $R=PS/\alpha_s$，$y=Y/R>1$，$\ell$ 为下游劳动份额，$B=a_b\bar f^\phi$。用下游生产函数和 CES 价格指数消去部门价格，得

$$
y^{1-\ell}(y-1)^\ell=\frac{(1-\omega)^\ell}{\omega}
\left[\frac{a_0^\ell R^{1-\ell}}{B\ell^\ell S^{\alpha_s}L^{\alpha_c}}\right]^{\epsilon-1}.
$$

工资 $w=a_0[(1-\omega)y/(y-1)]^{1/(\epsilon-1)}$，劳动需求 $N=Q/a_l+(y-1+\ell)R/w$。在 $k_I>du(1-d)\nu$、$\epsilon>1$、$1-\ell-\alpha_s>0$ 下，随 $n$ 上升，$T,L$ 不增，$P,S,y,N$ 严增，$w$ 严降。因此在正销量、正到期量区间，劳动供给条件 $w=\chi_N N^\varphi c_W^{\gamma_W}$ 至多给出一个候选。

**资源界限。** 从 $Y$ 扣除四类消费、材料、工艺、原料账户、建设、仓储、预留保管、紧急交货、错配和订单调整成本。旧预付货物释放时不再收费。余额须覆盖开工成本及产量、计划两项调整费。令 $\Delta=Q-Q_{\rm old}$，$a_q$ 和 $k$ 为两项调整系数。由 E23，

$$
\Lambda=n-w/a_l-MC+a_q q(\mathbb E_I^*Q^+-Q),\qquad
C_{\rm adj}=\tfrac12[a_q\Delta^2+(\Lambda-a_q\Delta)^2/k].
$$

$MC$ 含原料与工艺边际成本及错配修正，$\mathbb E_I^*$ 用生产者归一化边际效用加权。按旧产量、旧计划的正性及适用的产能上界限定 $\Delta$，取凸二次式的区间极值。对第 500 节允许的有效产能区间等分 64 段，逐段包住开工与启停费，并对可能同时满载的加工线保留租金分配余地。上述外界允许不同成本项在不同产能处取极值，余额落入其中仍不足以证明存在共同解。

## 判定与复核

单个情景下，劳动条件无可行根、必要余量为负或资源余额越出成本外界，且超出 $10^{-8}$ 容差，记为 **contradicted**。近边界、计算精度不足或无法分辨的情形记为 **ambiguous**。前置条件不适用时记为 **ineligible**。输入支持不完整或顺序不符时拒绝计算。**compatible** 仅表示本轮没有排除。状态与劳动方程复核精度为 $10^{-11}$。

|程序字段|纳入的情景|全部排除时的含义|
|---|---|---|
|`history_status`|正负两种带更早转移条件的前史|在这两种前史中未找到可行祖期|
|`registered_status`|上述前史与零消息初始化|保留修订前的判定，供复核原口径|
|`status`|正负两种放宽版与零消息初始化|排除本节定义下三种单期入口|

任一情景相容就保留该组。其余情形中，只要有一个情景未决，就不判整组不可行。合成测试包含原三种情景都被排除、放宽版正消息仍相容的反例。

第 441 节四棵五期树各取首个父节点及下一层八个父节点，共 36 个，含 4 个初始化、16 个负消息和 16 个正消息。两次独立读档均保留所有已知父节点。消费、报价、交货、工资、产出和预算等回放的最大绝对误差约为 $3.32\times10^{-15}$。两份核验记录及明细逐字节相同。已知父节点均无工艺线触限，满载分支只经合成测试。另有合成反例分别检验资源不足、资源剩余过多及单一消息分支误排。

修订后另行核对 32 个带符号父节点。放宽版均包含原前史的成本区间，两者的需求权重、净价、工资、产出、来料量与资源余额一致。修订前后的正控明细逐字节相同，核验记录随源码和登记指纹更新。

在仓库根目录运行下列命令。预先令 `$study` 指向有权读取第 441 节解的工作稿根目录，`$out` 指向仓库外的新输出目录。每次复核使用空目录。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python -B -X utf8 -W error -m unittest tests.test_lc_delivery_prior_resource
if ($LASTEXITCODE -ne 0) { throw '合成测试失败' }
foreach ($v in 'A','B') {
    python -B -X utf8 -W error -m scripts.lc_evidence.delivery_prior_resource --study "$study" --version $v --dest "$out/$v"
    if ($LASTEXITCODE -ne 0) { throw "正控复核失败 $v" }
}
foreach ($file in 'audit.json','controls.csv') {
    if ((Get-FileHash -LiteralPath "$out/A/$file").Hash -ne (Get-FileHash -LiteralPath "$out/B/$file").Hash) {
        throw "两版输出不一致 $file"
    }
}
~~~
