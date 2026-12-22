# 151　把同一个修正带到全部后继决策

[原六阶](145_lc_feed_review.md) · [长路径](150_lc_feed_tail.md) · [状态点](../scripts/lc_evidence/feed_points.py) · [投影](../scripts/lc_evidence/feed_projection.py) · [冻结](../scripts/lc_evidence/feed_projection_audit.py) · [跨成本复核](../scripts/lc_evidence/feed_transfer_read.py)

**四套政策均通过从稳态锚出发的指定随机样本，但都没通过 96 个月的持续同向和中途反转检查。** 在这些压力路径上，分式规则有时更准。没有把几条规则按结果拼在一起。

## 只用训练批确定修正

在原六阶政策 T6 上，用种子 202612235171 抽 32 条独立序列及其逐项反号，共 64 条 96 个月路径。跳过前 8 个月，固定 5,632 个当前状态以及每个状态的 16 个后继。状态坐标考虑实际结算后的财富。以当前坐标构造最高五次、合计 442 列的基函数。对线性化残差系统做一次 Schur 分解后的逐列最小二乘修正，奇次、偶次项分别配到总阶七和八。四组的数值秩均为 442。沿用原持仓函数，其他控制一起调整。这里简称 G6。

冻结后从磁盘分别读取 T6、投影方向和修正系数。当前及未来的价格、产量、消费等都通过 G6 计算，生成新状态后再走下一步。没有在检查点重新求根。独立实现另复核共同成本两组各 4 个非初始状态和各 64 个后继。仅把下一期换回旧规则会改变欧拉残差，故不接受这种混用。

## 通过范围

每组都检查原有的 16 个冲击起点、32×69 主批、8×69 复核批、独立留出批和原有的 16×120 随机延长批。共同成本留出批为 16×96，种子 202612235172。把相同修正方法用于分工艺后，另抽 16×120，种子 202612236173。各行是决策点数。不同组可能共用冲击，不能把这些点数视为独立观测。检查保留第 145 节的原容差、余量和指定两步分支。

|成本与原料|修正文件 SHA256 前八位|通过点数 / 要求点数|这些点最大原始误差|持续同号通过 /1,536|反转通过 /1,536|最早压力超差月|
|---|---|---:|---:|---:|---:|---:|
|共同、即用|7acbc7f5|6,232 / 6,232|9.343×10⁻⁹|530|1,328|24|
|共同、储备|0737e41d|6,232 / 6,232|6.958×10⁻⁹|516|1,248|24|
|分工艺、即用|f4311320|6,616 / 6,616|3.251×10⁻⁹|554|1,356|26|
|分工艺、储备|e516d408|6,616 / 6,616|2.400×10⁻⁹|604|1,406|25|

分工艺即用的原六阶在随机延长批第 9 条、第 72 月首次失效。相同起点和冲击序列下，生产方债券欧拉超差点所在时刻的最大误差由 $1.04013\times10^{-8}$ 降至 $2.85270\times10^{-9}$。修正改变前面各期的决策，故这里比较的是同一历史，不保证到达完全相同的状态。原失败记录保留。持续同号与反转中，没有因经济约束中断路径而跳过后续点，表内压力通过数也不代表整条历史通过。

## 数值通过后再看经济结果

分四批、两个窗口、四套规则共 32 次汇总。价量正、价库负、升贴水与当期涨幅正相关且高于与下期的相关，这四项没有一次同时满足。分工艺储备组在 8 个窗口中有 7 个呈现实测的升贴水时序，共同成本储备组有 4 个。比较有无储备时，16 对窗口的当期减下期相关差都上移。每个窗口都使用完整一批的路径。这里的实测方向以第十交易日为准，短窗、长窗及其重复覆盖月份不独立。

[共同成本签名与明细](validation/lc_evidence_feed_outcomes_20261223.json) · [分工艺签名与明细](validation/lc_evidence_feed_transfer_read_20261223.json) · [原失败点与分式对照](validation/lc_evidence_feed_domain_20261223.json) · [独立求值测试](../tests/test_lc_projected_release.py)

## 复算

接第 145、150 节新目录。每条命令只写新文件，已有结果使用另一路径。

```powershell
foreach ($key in $keys[0..1]) {
  python -B -X utf8 -W error -m scripts.lc_evidence.feed_points --root "$run/原料随机" --key $key --out "$run/原料投影输入/$key"
  if ($LASTEXITCODE) { throw $key }
  python -B -X utf8 -W error -m scripts.lc_evidence.feed_projection --src "$run/原料投影输入" --key $key --out "$run/原料投影政策/$key"
  if ($LASTEXITCODE) { throw $key }
  python -B -X utf8 -W error -m scripts.lc_evidence.feed_projection_audit --root "$run/原料随机" --src "$run/原料投影输入" --fit "$run/原料投影政策" --key $key --out "$run/原料投影冻结/$key"
  if ($LASTEXITCODE) { throw $key }
  python -B -X utf8 -W error tests/test_lc_projected_release.py --local "$run" $key
  if ($LASTEXITCODE) { throw $key }
  python -B -X utf8 -W error -m scripts.lc_evidence.feed_projected_tail --root "$run" --key $key --out "$run/投影扩展/$key"
  if ($LASTEXITCODE) { throw $key }
}
python -B -X utf8 -W error -m scripts.lc_evidence.feed_domain --root "$run" --out "$run/原料边界复核"
python -B -X utf8 -W error -m scripts.lc_evidence.feed_outcomes --root "$run" --out "$run/投影经济"
foreach ($key in $keys[2..3]) {
  foreach ($stage in @("draw","fit","freeze","stress")) {
    python -B -X utf8 -W error -m scripts.lc_evidence.feed_transfer --root "$run" --key $key --stage $stage
    if ($LASTEXITCODE) { throw "$key $stage" }
  }
}
python -B -X utf8 -W error -m scripts.lc_evidence.feed_transfer_read --root "$run" --out "$run/成本复核"
```
