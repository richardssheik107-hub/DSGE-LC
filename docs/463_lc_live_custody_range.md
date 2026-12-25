# 463　把客户库存计入比例从零连续放宽至全部

[核验约定](../references/lc_evidence_live_custody_range_20261225.json) · [计算](../scripts/lc_evidence/live_custody_range.py) · [汇总](validation/lc_evidence_live_custody_range_20261225.json) · [测试](../tests/test_lc_live_custody_range.py)

**按全部 14 组允许统一收缩时，客户货计入比例从 75% 到 100% 的整段都能排除库存与升贴水共同改善。更低比例还需要额外检查。** 这里固定 12 个共同月份，允许每个月末库存取相邻两次周调查之间的值，且同一个月末在相邻月份共享。

## 先重算被调查到的实物

[模型实物](445_lc_live_stock_channels.md)有机动库存 $I$、生产者履约货 $H$ 和客户货 $C$。调查能看到的部分假定为 $I+H+\lambda C$，其中 $\lambda$ 在所有节点和月份都相同。这只改变观察量。模型持有量、履约约束、定价与各分支概率不变。每个分支以两期合计库存取对数差，再按[公告和报价](452_lc_live_dated_children.md)加权。两期自有货均严格为正，不必给零机动库存加小数。

将 $[0,1]$ 分成 128 段，另算中点。对单个分支，库存对数增幅对 $\lambda$ 的二阶导数是两个平方之差，绝对值不超过两期 $[C/(I+H)]^2$ 较大值。按非负权重加总仍受同一上限 $M$ 约束。间距为 $h$ 时，两端点线性插值的误差不超过 $Mh^2/8$。本批最大误差上界约为 $7.63\times 10^{-6}$。

## 把插值误差算入排除条件

沿用[第 459 节](459_lc_live_month_bound.md)的成对损失系数。两个插值量相乘时，除两项误差和误差乘积，还需给两条直线之积与两端乘积插值之间的差留出 $|\Delta_i\Delta_j|/4$。线性损失项用可取的最大绝对目标值控制误差。用同一组非负乘数检验每段的两个端点，正下界才记为排除。

|可选模型|统一幅度|严格排除的末段|其余未判定格数|
|---|---|---|---:|
|14 组|原幅度|68/128 至 1|68|
|14 组|允许收缩|96/128 至 1|96|
|动态 4 组|原幅度|66/128 至 1|66|
|动态 4 组|允许收缩|86/128 至 1|86|

四种设定合计 512 格，196 格有正下界。剩余 316 格的界不够紧，不能称为可行。另行从原解重算库存和全部 2,048 个共同日历，核对 44,160 条系数。量测曲线最大差异低于 $2\times10^{-16}$。后续的[方向检验](468_lc_live_custody_cone.md)针对同一批预测加严判断，不回写本轮结果。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/客户调查复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_custody_range --study "$study" --version $v --dest "$out/$v" --archive "$study/实据校核_20261225/提前兑现A"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_custody_range_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_custody_range
~~~
