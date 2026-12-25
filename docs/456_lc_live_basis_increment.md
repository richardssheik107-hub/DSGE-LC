# 456　升贴水偏差来自原定价，还是来自公告前的消息

[核验约定](../references/lc_evidence_live_basis_increment_20261225.json) · [计算](../scripts/lc_evidence/live_basis_increment.py) · [汇总](validation/lc_evidence_live_basis_increment_20261225.json) · [测试](../tests/test_lc_live_basis_increment.py)

**两部分都带来误差。** 用 22 个月主收盘价比较，即使只取消息引起的修正、舍去原有升贴水水平，14 组预测的升贴水误差仍全部高于报零。对其中 9 组，修正与实绩内积为正，但按模型给出的完整幅度调整，改善不足以抵消调整自身造成的平方损失。

## 固定报价和数量判断

按[公告前的信息](449_lc_live_prequote.md)，现货判断均为 $b_0+z$，产量和厂库均用[第 452 节](452_lc_live_dated_children.md)价格距离加权后的结果。单独比较模型原来给出的下期对数升贴水 $B_0$、加入同约价格消息后的 $B_1$、差值 $d=B_1-B_0$，以及[两张合约的日历价差](454_lc_live_curve_bridge.md) $S$。$S+d$ 可能重复计入同一段消息。混用市场价格和模型预测只作误差分析，不产生新均衡。

令实绩为 $b$。一组升贴水判断 $a$ 相对报零的平方误差变动为

$$
L(a)=\frac{\lVert a\rVert^2-2a^\top b}{\lVert b\rVert^2},\qquad
L(B_1)=L(B_0)+L(d)+\frac{2 B_0^\top d}{\lVert b\rVert^2}.
$$

$L(B_0)$ 为 0.029–0.408，$L(d)$ 为 0.032–0.179。二者的交叉项为 −0.038 至 0.007。将 $B_1$ 的均值与月间变化分开，后者的损失贡献在 14 组均为正。只改平均水平不能消除这部分偏差。另有 5 组 $d^\top b\leq0$，相对零，即使把 $d$ 换成任意正倍数也不能单独改善升贴水。

## 同一组预测可以改善期货价格，同时恶化升贴水

|升贴水判断|升贴水相对误差|四项联合误差|四项优于公告基准的组数|合成期价有改善的组数|
|---|---:|---:|---:|---:|
|零|1.000|0.795–0.809|10|0|
|原水平 $B_0$|1.015–1.187|0.804–0.858|1|0|
|更新后 $B_1$|1.028–1.221|0.808–0.879|0|2|
|仅变化 $d$|1.016–1.086|0.803–0.836|2|10|
|日历价差 $S$|1.033|0.805–0.819|1|14|
|日历价差加变化|1.075–1.127|0.827–0.842|0|10|

四项仍用各自零判断归一，公告基准为 0.8056。用模型产量和库存、升贴水报零时的 10 组改善，在逐个删除关联原始月后均不能始终保持。结算价共同 20 月仅用修正有 9 组升贴水改善，后 9 月则无一组，结果依赖报价和时期。

合成期价指 $p+b$，即本月第十日次月合约相对上月第十日现货的对数价格变化，含原 CPI 调整。预测为 $\hat p+a$，基准为 $\hat p$。以 $S$ 合成时相当于直接拿公告前的次月报价，14 组实为同一个市场判断。升贴水误差与现货误差方向相反时，两者可以抵消。仅使用 $d$ 时，10 组的合成期价误差下降，只有 4 组在关联删除后始终改善。合成量不再计入四项评分。

本机两批各独立复核 24,696 行误差及 224 行分解，最大差异小于 $3\times10^{-14}$。先前校验曾漏减零基准的单位平方误差，已校正校验恒等式并重跑。计算口径和原公式均保留。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/升贴水分账复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_basis_increment --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_basis_increment_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_basis_increment
~~~
