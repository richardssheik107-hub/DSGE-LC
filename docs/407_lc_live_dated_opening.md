# 407　逐月继承调查库存后，库存变化和升贴水能否一起改善

[预设](../references/lc_evidence_live_dated_opening_20261225.json) · [初值与延续](../scripts/lc_evidence/live_dated_opening.py) · [逐支复核](../scripts/lc_evidence/live_dated_report.py) · [汇总](validation/lc_evidence_live_dated_opening_20261225.json) · [测试](../tests/test_lc_live_dated_report.py)

**把期初库存提高到实际调查覆盖水平，能缩小库存水平差，但在可比月份，库存变化和升贴水误差都扩大了。** 四套设定无一覆盖所有 14 个起点。须同时报告未解出的月份。

## 日期和货权

使用 2024 年 4 月至 2025 年 5 月的上月冶炼库存与三条原生工艺合计产量之比，按模型稳态产量换算数量。保留履约和受托部分，将差额视为企业已有的机动实物，不增加期初负债，其他状态保持原锚。这是给定货权的敏感性检验，调查本身没有逐批确权。

根决策从 2024 年 5 月至 2025 年 6 月，各自求解四期树，采用根之后三个月的创新。第一棵用 4 月库存、5 月根决策、6 至 8 月创新，比较 7 至 8 月的变动和 8 月升贴水。最后一棵评分月为 2025 年 9 月。按[第 398 节](398_lc_live_opening_replay.md)对每棵树全部 512 条三步实物历史给权，需求只用能完整观察 1:2:1 分摊的那个月。各窗口重新开始，月末调查只用于事后检验。

## 配对结果

每行只在同一套设定成功的月份内比较低锚、固定 2024 年 4 月库存、当月对应的期初库存。两项信号为 622 材料相对需求和混合成本。四项联合误差沿用[第 391 节](391_lc_live_replay.md)。1 对应零变化、零升贴水。末列为全样本最有利下界，假设所有失败月份四项误差都恰为零。

| 头寸与终端 | 成功起点 | 低锚 | 固定 4 月 | 逐月期初 | 库存覆盖，逐月模型 / 调查 | 全样本下界 |
|---|---:|---:|---:|---:|---:|---:|
| 自由 worker | 9/14 | 1.003 | 1.283 | 1.175 | 0.486 / 0.737 | 0.974 |
| 自由 shared | 9/14 | 1.003 | 1.277 | 1.173 | 0.486 / 0.737 | 0.973 |
| 近月 worker | 10/14 | 1.007 | 1.203 | 1.178 | 0.477 / 0.739 | 1.068 |
| 近月 shared | 10/14 | 1.007 | 1.200 | 1.176 | 0.477 / 0.739 | 1.065 |

- 自由组未覆盖 2024 年 5 至 9 月的期初调查，近月组未覆盖 5 月及 7 至 9 月的调查。两列不可跨样本直接排名。低锚全部 14 个月的联合误差约 1.008。固定 4 月的全样本误差为 1.169 至 1.240。逐月方案没有完整样本分数。
- 自由 worker 的覆盖月数均方根误差从 0.618 降至 0.329，厂库对数变化误差却由 0.168 升至 0.198，升贴水由 0.029 升至 0.044。9 个成功月份都给出去库方向，只对了 3 次。近月 worker 也是 10 次去库、只对 4 次。初值之外还要看货物周转和延续期末的价值。
- 56 个日期与设定组合中有 38 个抵达实际起点。4 个首月复用已核验见证，另外有 80 次新尝试，含中间步和失败步，失败 46 次。所有失败都留有见证。数值延续从最近的已通过低库存起点开始，先尝试精确调查比率，再按预设折半，最小步长 0.0125 个月。求解失败不等于实际调查不可行。

## 复核

保留首次及后续失败残差，未新求解的 4 月不记作零残差。每个新见证重新核算 9,360 个后继。A、B 读取不同上游分区，汇总一致。以下在具有第 397 节四期见证的独立授权副本运行。

```powershell
$study = $env:LC_STUDY
$live = "$study/实据校核_20261225"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
python -B -W error -X utf8 -u -m scripts.lc_evidence.live_dated_opening --study "$study" --out "$live/逐月初存A" --index 0 1 2 3
if ($LASTEXITCODE) {throw "solve"}
foreach ($v in "A","B") {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_dated_report --study "$study" --archive "$live/逐月初存A" --version $v --dest "$live/初存校验$v" --index 0 1 2 3
  if ($LASTEXITCODE) {throw "replay"}
  python -B -W error -X utf8 -m scripts.lc_evidence.live_dated_report --study "$study" --archive "$live/逐月初存A" --version $v --dest "$live/初存校验$v"
  if ($LASTEXITCODE) {throw "join"}
}
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_dated_report
```
