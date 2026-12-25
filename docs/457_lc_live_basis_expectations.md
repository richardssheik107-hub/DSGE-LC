# 457　升贴水随消息调整时，预期现货与风险补偿各起了什么作用

[核验约定](../references/lc_evidence_live_basis_expectations_20261225.json) · [计算](../scripts/lc_evidence/live_basis_expectations.py) · [汇总](validation/lc_evidence_live_basis_expectations_20261225.json) · [测试](../tests/test_lc_live_basis_expectations.py)

**四组连续两次转移后仍在动态决策层的结果都指向预期现货。** 引入公告前价格变化后，风险补偿的变化量很小。对这四组，保留风险补偿略微减小了升贴水误差，但没有一组超过报零的基准。这是对现有模型的定价核算，无法由此确定市场实际风险溢价。

## 先在下一期节点定价，再对消息加权

保留[原价格消息](452_lc_live_dated_children.md)、[同一条件均衡树](441_lc_live_arrival.md)和均衡中的头寸约束。每个第一次转移后的节点有现货 $P_1$、次月期货 $F_1$。再展开下一期原有的 16 个分支计算 $P_2$，不把第一次消息权重套到第二次转移上。定义

$$
M=E_1\log(P_2/P_1),\quad
J=\log E_1P_2-E_1\log P_2,\quad
R=\log(E_1P_2/F_1).
$$

$G=M+J$ 是条件均价相对现货的对数比，$B=G-R$ 才是对数升贴水。上式对每个节点成立，再按原权重或更新权重平均。$R$ 与水平风险溢价 $E_1P_2-F_1$ 同号。真实的下一月现货实现减期货包含事后价格意外，不能直接当风险溢价数据。

六期树第三层的四组在第二次转移后到第五层。另 10 组第二次转移抵达终端处理层，只列边界对照。按[上期调研公告与主收盘价](449_lc_live_prequote.md)取 22 个升贴水。对未来现货增幅和该增幅减当期升贴水，收盘口径用 21 次、结算口径用 19 次。2026 年 6 月的升贴水保留。7 月第十个交易日为 7 月 14 日，原 SMM 日表截至 6 月 12 日，Wind 至 7 月 6 日。第 361 节合约表 7 月的现货和 CPI 等列未填。[官方 CPI](../data/derived/nbs_monthly_chain_2020-01_2026-11.csv)可以另核，实际缺的是同源现货，未用期货或不同来源补值。

## 原误差与风险项的大小

|按消息加权|动态 4 组|涉及末层 10 组|
|---|---:|---:|
|仅用 $G$ 对照升贴水的相对误差|1.029–1.186|1.069–1.219|
|完整 $B$ 的相对误差|1.028–1.185|1.071–1.221|
|风险项降低上述误差的组数|4|2|
|$M$ 对次月实际现货变化，相对零|0.992–1.025|1.023–1.042|
|$R-J$ 对实际增幅减升贴水，相对零|1.0001–1.0041|1.0001–1.0041|

单独报告 $G$ 是恒等分解，原均衡中始终保留风险承担。记一次消息更新对各分量造成的变化为 $\delta$。动态四组的 $\delta G^\top\delta B/\|\delta B\|^2$ 为 0.9974–1.0039，$\|\delta R\|/\|\delta B\|$ 为 0.0012–0.0039。两项变化方向有时相反，所以前一个比率可以超过 1。它只描述模型内部变化的投影，不能解读为实际市场误差的因果占比。

如果另加非负风险溢价约束，则在 $G$ 固定时有 $B\leq G$，误差平方至少为 $\sum_t\max(b_t-G_t,0)^2$。该限制并非原有各组的共同性质。立即兑现、自由头寸的六期树第 3→4 层有 2,112/4,096 个子节点的风险溢价为负。该组及其他负值均保留，不能用这个假设界排除它们。

两批读回原树和报价。另行复核 172,032 个子节点、2,752,512 个二阶分支、2,352 行分解、448 个分数与 224 个变化归因，评分差异低于 $2\times10^{-14}$。原始条件最大误差低于 $3\times10^{-14}$。未来收益检验严格按相邻自然月，未评分的 2025 年 4 月仍是 3 月的下一月。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/价格预期复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_basis_expectations --study "$study" --version $v --dest "$out/$v" --archive "$study/实据校核_20261225/提前兑现A"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_basis_expectations_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_basis_expectations
~~~
