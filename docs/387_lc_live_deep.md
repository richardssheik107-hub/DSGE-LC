# 387　期限延长一个月后，触零历史和加工费是否仍可行

[预设](../references/lc_evidence_live_deep_20261225.json) · [联合求解](../scripts/lc_evidence/live_deep.py) · [独立复核](../scripts/lc_evidence/live_deep_verify.py) · [冻结重读](../scripts/lc_evidence/live_deep_report.py) · [结果](validation/lc_evidence_live_deep_20261225.json) · [测试](../tests/test_lc_live_deep_report.py)

**四套六期树数值上都收敛，经济可行性均未通过。** 每棵树有 128 个末端节点的净加工费不为正。这些节点都没有出现机动库存触零，不能把失败归于库存非负约束。

沿用[第 375 节](375_lc_live_floor.md)和[第 380 节](380_lc_live_quota.md)第 6 组已验收五期见证。保留原三期分摊、冲击量级、期初继承和交易设定，原来的第 5 层改作有未来决策的节点，第 6 层才施加终端投影。worker 和 shared 分别由劳动者一方或多方分担末端消费调整。近月上限取自前期市场容量情景。

| 头寸及终端 | 第 4 层原触零 | 延期后触零 | 两次都触零 | 退出 / 新增 | 最大数值残差 | 最小净加工费 |
|---|---:|---:|---:|---:|---:|---:|
| 自由 worker | 32 | 35 | 19 | 13 / 16 | 2.43e−11 | −0.07188 |
| 自由 shared | 32 | 48 | 32 | 0 / 16 | 4.95e−13 | −0.07340 |
| 近月 worker | 176 | 242 | 146 | 30 / 96 | 4.29e−13 | −0.07282 |
| 近月 shared | 176 | 255 | 159 | 17 / 96 | 4.27e−11 | −0.07461 |

各行按同一组 4,096 条实物历史配对。总数相近也可能掩盖具体路径的变化。每棵树共 299,593 个不同节点，对 37,449 个非叶节点展开并核对 599,184 个一期后继。独立计算的账目和互补残差均低于 1e−8，结算误差低于 1e−12，复算转移与存盘完全一致。

严格条件将委外加工费扣除相应赶工边际成本。第 0 至 5 层无违规。每套的 262,144 个叶端中，128 个净加工费不为正，其中 64 个扣减前已不为正。原终端规则将产量锁在局部近似上，同时重算受限的分线生产和启用决策。下一步仅改变终端产量与分线边际条件的衔接，保留全部原失败见证。上述计数不能当作现实违约概率或长期库存频率。

## 复算

在含第 375、380 节归档的授权副本运行。每次新建独立研究根目录，既有解不要覆盖。A、B 采用独立上游分区复读同一套树，四份逐树结果和合并报告逐字节一致。

```powershell
$study = $env:LC_STUDY
$live = "$study/实据校核_20261225"
$run = "$study/真实校准_20261225"
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS="1"
foreach ($mode in "free","near") {
  $parent = if ($mode -eq "free") {"库存底线A"} else {"限仓树A"}
  foreach ($term in "worker","shared") {
    python -B -W error -X utf8 -u -m scripts.lc_evidence.live_deep --run "$run" --local "$live/双标尺A" --hedges "$live/仓量A" --parent "$live/$parent" --mode $mode --term $term --dest "$live/六期A/${mode}_$term" --workers 4
    if ($LASTEXITCODE) { throw "solve" }
  }
}
foreach ($v in "A","B") {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_deep_report --study "$study" --dest "$live/六期复验$v" --version $v --index 0 1 2 3
  if ($LASTEXITCODE) { throw "audit" }
  python -B -W error -X utf8 -m scripts.lc_evidence.live_deep_report --study "$study" --dest "$live/六期复验$v" --version $v
  if ($LASTEXITCODE) { throw "combine" }
}
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_deep_verify tests.test_lc_live_deep_report
```
