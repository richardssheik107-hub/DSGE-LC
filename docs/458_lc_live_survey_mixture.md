# 458　同一组模型权重能否兼顾两份厂库调查和期货定价

[核验约定](../references/lc_evidence_live_survey_mixture_20261225.json) · [计算](../scripts/lc_evidence/live_survey_mixture.py) · [汇总](validation/lc_evidence_live_survey_mixture_20261225.json) · [测试](../tests/test_lc_live_survey_mixture.py)

[逐组核对](455_lc_live_stock_target.md)没有找到一组能同时改善两家库存增速和覆盖变化的结果。**允许 14 组预测按统一比例混合，主窗口可以找到同时改善上述四项及两种产量的组合。再要求升贴水同步改善，就能排除全部组合。** 这次给模型的自由度大于单一均衡解。可行只说明事后存在这样的组合，未用它重新定参。

## 比较什么

用原收盘、目标月到期合约、公告前价格距离权重。所有月份、变量和两份调查共用一组非负且加总为 1 的权重 $w$。把原模型产量相对公告的预测偏差、库存增幅和升贴水分别按 $w$ 混合得到 $Y,U,B$。再允许整组变化同时收缩，预测值为

$$
H=g+\alpha Y,\quad \widehat u=\alpha U,\quad\widehat b=\alpha B,\qquad 0<\alpha\leq1.
$$

每项都要严格降低自己的平方损失。现货沿用同一报价，两边相同。逐步增加的目标为

1. 两家厂库增速，分别与零变化比较。
2. 再加两家库存覆盖变化。两边预测产量都是 $H$，因此比较 $\alpha U-H$ 与 $-H$。实绩分母分别是钢联同源实产和 SMM 工作簿总量。
3. 再加钢联实产增幅、原生三线产量增幅，各自与公告 $g$ 比较。
4. 最后加次月升贴水，与零比较。

除 14 组以外，另检验[下一次转移仍在动态层](457_lc_live_basis_expectations.md)的 4 组。SMM 分别用最后周度标签和在两次盘点的库存水平上按天数分摊的月末估值。每一组分别固定 $\alpha=1$ 及允许收缩。每次比较只用当次共同样本。核心 12 次、短间隔 8 次、事后扩展 13 次以及 15 次关联删月均按第 455 节构造。

## 检查依据

对每个目标，记 $\alpha=0$ 时的误差为实绩减简单判断 $r$。基准随权重变化的部分为 $\alpha Mw$，增加的模型预测为 $\alpha Dw$。仅覆盖指标有 $M=-Y$ 对应的各组向量。损失变动除以 $\alpha\|r\|^2$ 得到

$$
L(w,\alpha)=\frac{-2r^\top Dw+\alpha(\|Dw\|^2+2(Mw)^\top Dw)}{\|r\|^2}.
$$

利用 $\sum w_i=1$ 将其写成二次型。若若干目标的凸组合在所有 $w_i w_j$ 上系数均为正，便不可能同时降低各项误差。允许收缩时同时检查 $\alpha=0,1$ 两个端点，前者只用于极限。举出可行例子时，回到原尺度逐项重算，要求相对简单基准平方损失的改善超过 $10^{-8}$。排除证书使用同样的正余量。未找到证据时单独标为未决。

主 12 期的 8 种设置都能找到前六项可行例子，加入升贴水后 8 种全部排除。14 组、末次周标签、允许收缩时，仅 SMM 库存增速和升贴水两项就得到大于 0.045 的证书下界。这是加权标准化损失除以收缩系数后的下界，不是市场误差百分比。

首轮 576 项检验中，316 项有可行例子、213 项可排除、47 项未决。另以原始逐月损失独立展开 16,170 个端点配对和 1,226 个直接目标，最大误差低于 $3\times10^{-15}$。原记录保留，[进一步核验](460_lc_live_survey_bounds.md)处理未决项，[盘点日期检查](459_lc_live_month_bound.md)另行放开月末估值。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/调查混合复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_survey_mixture --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_survey_mixture_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_survey_mixture
~~~
