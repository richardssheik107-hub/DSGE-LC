# 400　生产线遇到限制时，末期产量还能沿用原来的线性目标吗

[预设](../references/lc_evidence_live_endogenous_leaf_20261225.json) · [重解](../scripts/lc_evidence/live_endogenous_leaf.py) · [独立核验](../scripts/lc_evidence/live_leaf_verify.py) · [汇总程序](../scripts/lc_evidence/live_leaf_report.py) · [结果](validation/lc_evidence_live_endogenous_leaf_20261225.json)

**四种六期设定的加工费都恢复为正，三种通过整棵树的检查。** 余下的自由头寸、劳动者承担末期调整一组，在 262,144 个末期状态中有 64 个下游债券余额低于下限。这组不报市场分数。放开末期产量有助于延长求解期限，但通过的三组在市场上的联合误差均略有增加。

## 末期规则改变了什么

[第 387 节](387_lc_live_deep.md)在末期用局部线性目标固定总产量，即使部分生产线已经需要支付容量稀缺租金。四棵六期树各有 128 个末期状态的净加工费不为正。保留这些失败记录。先对自由头寸、劳动者调整组的原失败叶和等量对照逐点重求，继承状态固定。再重解全部时期，不固定内部状态。

新规则把末期总产量和三项开工决策放在一起求解。以波浪号表示不计约束的线性目标，末期总产量条件采用

$$
MC-\widetilde{MC}+\mathrm{share}\,(U-\widetilde U)
 +[k+\mathrm{adjQ}(1+\beta)]\,(Q-\widetilde Q)=0 .
$$

计算两侧边际成本时分别带入对应的产量与开工量，保留原料、拥挤和容量的影子成本。上式在参考现货价格下缩放。这里固定的是延续端的边际参照，未给手续费设置下限。其他末期条件、内点原式、此前的等概率分支和容差均沿用。该规则仍是有限期限的末期近似。

## 逐组复核

三至五期 12 棵树全部通过。六期每棵检查 599,184 个条件分支，包含两种抵押冲击。按同一组继承状态复算，目标没有超过能力的末期节点，产量未因新规则变化。每组第四层有 4,096 个实体历史，触零指机动库存。

| 头寸及末期分担 | 末期目标超限数 | 最小净加工费 | 第四层触零 | 五期联合误差 | 六期联合误差 |
|---|---:|---:|---:|---:|---:|
| 自由，劳动者 | 30,921 | 0.2873 | 35 | 1.0205 | 未通过 |
| 自由，共同 | 30,932 | 0.2869 | 48 | 1.0207 | 1.0294 |
| 近月，劳动者 | 31,789 | 0.2881 | 240 | 1.0315 | 1.0376 |
| 近月，共同 | 31,819 | 0.2877 | 252 | 1.0321 | 1.0372 |

净加工费为模型单位。自由头寸、劳动者承担一组的最小下游借款余量为 −0.000519，数值残差已小于门槛仍记为经济失败。市场评分沿用[同一组 14 个重叠窗口](391_lc_live_replay.md)的需求和成本距离加权，取第四个月，1 对应四项零基准。五期和六期的比较没有新增市场月份。

## 复验顺序

使用含前期求解见证的独立授权副本，`$study` 是本地工作稿根，`$live` 为其下 `实据校核_20261225`。原夜间任务设停机时间，复现时省略已经过期的截止时间。中间迭代快照不作可恢复的完成解。A、B 分别沿两份输入记录复核同一批冻结解。

```powershell
python -B -W error -X utf8 -m scripts.lc_evidence.live_endogenous_leaf --study "$study" --mode free --term worker --depth 6 --out "$live/末期调整A/free_worker/d0" --probe
foreach ($mode in 'free','near') {
  foreach ($term in 'worker','shared') {
    foreach ($d in 3,4,5,6) {
      $workers = if ($d -eq 6) {4} else {0}
      python -B -W error -X utf8 -m scripts.lc_evidence.live_endogenous_leaf --study "$study" --mode $mode --term $term --depth $d --out "$live/末期调整A/$($mode)_$term/d$d" --workers $workers
    }
  }
}
foreach ($v in 'A','B') {
  foreach ($i in 0,1,2,3) {
    python -B -W error -X utf8 -m scripts.lc_evidence.live_leaf_report --study "$study" --version $v --dest "$live/末期复验$v" --index $i --depth 3 4 5 6
  }
  python -B -W error -X utf8 -m scripts.lc_evidence.live_leaf_report --study "$study" --version $v --dest "$live/末期复验$v"
}
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_leaf_report tests.test_lc_live_leaf_verify
```
