# 977　高库存末支的末三层联合校正

**没有产生新的可接受步。** [965](965_lc_dispatch_timing_continuation.md) 前七支维持原结果，第 7 号后继仍未通过。父决策不变，未接回父层，未计算父层债价或 E35 验收。保留旧轨迹，不用本次局部计算覆盖它。

## 试验为何从第七步开始

在原求解接近停滞时登记，待原失败确认后执行一次。沿用同一 27 维开端与 [962](962_lc_dispatch_timing_parent.md) 的父控制、原六次转移、冲击、限仓与工人末端规则。原第八步只能取 1/128，因此复用原先七个接受步，计入 18 步总预算。在第八个方向的整步上，先核对原始及缩放残差，再尝试同时调整末三层。

每个第 4 层状态对应一个包含本节点、8 个直接后继和 64 个叶节点的子树。新状态由上层候选控制唯一确定。在同一新状态上比较试步和旧控制，选峰值较低者作局部起点。逐块求解时，持仓仍受原限额约束。若所有超出旧峰值的块都降到旧峰值以下，才有资格合并并对整树重新验算。任何一块失败均放弃整组。局部改善不能代替全树验收。

## 发生了什么

| 记录 | 结果 |
|---|---:|
| 继承第七步后的全树峰值 | 8.34763336e−5 |
| 整步初始峰值 | 0.06604642 |
| 第四层子树中需要修正的数量 | 16 / 4,096 |
| 局部试步、局部下降、整组采用 | 285、99、0 |
| 低于原峰值的子树 | 15 / 16 |
| 编号 4070 的局部起点与十次更新后的峰值 | 1.78071948e−4 → 9.46714711e−5 |

第 4070 块没有降到原峰值以下。舍弃整组后，普通回溯的八个试步逐项复现原第八步。1/128 仍可把整树峰值降到约 8.28242e−5，却与原轨迹完全相同。按登记在第七步停下，记为 `no_new_step`。本次求解约 290 秒。原轨迹另有 17 个接受步，第 18 个方向失败，两个停止点分列。见 [978](978_lc_dispatch_support_rejection.md) 对普通回退记录、拒绝块和后一次失败的复核。

## 复算边界

原执行在 2026 年 12 月 30 日 13:52 至 13:57 完成。原数值入口为以下第一条命令，要求独立的授权目录具备 965 封存结果且尚无本项记录。程序的当日 16:10 派单截止已写入登记，过期后使用其余命令核对存档。省略第二条的目录参数可验公开回执。

```powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_support_families --lab "$lab" --solve
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_support_families --lab "$lab"
python -B -X utf8 -m unittest tests.test_lc_dispatch_support_families
```

本项验签读取存档，未重新优化被拒绝的 16 块。原始与缩放方程门槛仍为 1e−8。这个结果限制的是此次数值方法和指定开端，不能据此判定高库存均衡不存在。

[登记](../references/lc_evidence_dispatch_support_families_20261230.json) · [程序](../scripts/lc_evidence/dispatch_support_families.py) · [复核](validation/lc_evidence_dispatch_support_families_20261230.json) · [测试](../tests/test_lc_dispatch_support_families.py)
