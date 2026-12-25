# 372　把三条路线的自营和委外上限写进生产决策

[数值边界](../references/lc_evidence_live_cap_20261225.json) · [生产分配](../scripts/lc_evidence/live_cap.py) · [求解](../scripts/lc_evidence/live_cap_run.py) · [独立账簿](../scripts/lc_evidence/live_cap_book.py) · [逐层重放](../scripts/lc_evidence/live_gates.py) · [记录](validation/lc_evidence_live_conditional_372_20261225.json)

[第 371 节](371_lc_live_tree.md)有一类失败来自生产分配越过可用能力。为锂辉石、云母、盐湖各设自营和委托加工两个剩余空间。自营按启用量和可用时段计算，委托加工还受专用比例及工艺结构制约。六个乘子和六个剩余空间分别非负，逐项积为零。企业在各路线之间调配自营生产时重新计入矿源机会成本和能力影价。委外报价差是部门之间的转移，最终资源支出不增加同一笔款项。

终端继续结清旧合约，把实际盈亏放回财富状态。劳动者调整和四部门同比例调整是两种预算闭合，工时按同期期末边际条件和约束共同决定。终端规则不能代替下一期的动态最优条件。

## 哪些困难得到解决

- 16 号三期树在两种闭合下都通过。劳动者调整时，原始误差最大约 $6.11\times10^{-14}$。两套各有 16 个末端状态触及上限，其中盐湖自营 8 个、云母委托加工 16 个，有重叠。
- 共保存 76 棵不同深度和闭合的树，68 棵通过。0、1、5、10、15 号两种闭合均通过到第五期。1 号劳动者闭合的第五期树有 256 个非末端状态至少有一项能力上限生效。
- 6 号第四期的方程能解，但叶端出现负机动库存。延长至五期后，负库存已经出现在具有下一期决策的第四层。11、16 号第四期直接求解未达到容差。上述 8 次失败分别保留。
- 合格部分将 8 种不同实物后继恢复为 16 种完整创新核价，共 863,808 次一期条件分支重放，含多深度重复状态。原始及归一化误差均小于 $5.3\times10^{-11}$。这里检查的是有限跨度和特定初态。

后续将[冲击幅度延续](373_lc_live_continuation.md)和[非负库存决策](375_lc_live_floor.md)分开处理。历史调查给出投入与波动的参考，六项约束的触发次数不代表真实企业停工记录。

## 本机复算

`$run` 为早期校准目录，`$live` 为本轮授权目录，沿用第 370 节单线程 BLAS 和完整父系数。用户资料不进入 Git。

~~~powershell
foreach ($who in 'worker','shared') {
  python -B -W error -X utf8 -m scripts.lc_evidence.live_cap_run --run "$run" --local "$live/双标尺A" --parts 5 --id 16 6 11 1 15 5 10 0 --closure $who --last 5 --out "$live/上限树A"
}
python -B -W error -X utf8 -m scripts.lc_evidence.live_gates --run "$run" --local "$live/双标尺A" --parts 5 --hedges "$live/仓量A" --folder "$live/上限树A" --dest "$live/查树372A" --part 372
~~~

`live_gates` 对本节和第 373、375、378、380 节都在第二进程中用 `双标尺B`、`--parts 4`、`仓量B` 和新目标目录核对归档树。非限仓检查不读仓量系数。各自两次 `audit.json` 一致。完整重建公开记录时仅首轮追加 `--public`。
