# 473　期初旧货和月度生产批次能解释多少库存

[核验约定](../references/lc_evidence_live_cohort_turnover_20261225.json) · [计算](../scripts/lc_evidence/live_cohort_turnover.py) · [汇总](validation/lc_evidence_live_cohort_turnover_20261225.json) · [测试](../tests/test_lc_live_cohort_turnover.py)

[上一轮市场对照](472a_lc_live_decision.md) · [用更早产量检验旧货来源](474_lc_live_prior_production.md)

**钢联 22 次厂库水平不能只靠样本开始以来的生产批次解释。允许另有一批数量不明、只能减少的期初旧货后，结果反转。** 两者相差的这笔旧货必须进一步追溯。把它作为可自由调整的余额，会掩盖周转规则自身的局限。

## 每个月跟踪同一批货

沿用[模型库存范围](467_lc_live_coverage_level.md)。每月允许模型解释的实物库存 $B_t$ 独立落在零到 $cQ_t$ 之间，$c$ 取相应模型分支已核准的最高库存覆盖月数，$Q_t$ 为调查月产量。这个范围比要求一条连续路径上的决策都成立更宽松。另设期初旧货 $O_t$ 非负且只能减少，或全程取零。以 2024 年 8 月为第一个生产月，检查能否满足

$$
I_t=B_t+O_t+\sum_r\sum_{a=0}^{H-1}s_{r,a}X_{r,t-a},\qquad
1\ge s_{r,0}\ge\cdots\ge s_{r,H-1}\ge0 .
$$

$X$ 为[锂辉石、锂云母、盐湖和回收四项实产](320_lc_emp_routes.md)，只纳入起算月以后的批次。$s$ 是生产后第 $a$ 个月仍在厂的比例，各批次共用同一套比例，可以按工艺分别设定。$H=0$ 时没有新货项，$H=1$ 时只算当月新货。缺一笔库存水平仍保留那个月的产量。2025 年 4 月公告与报价同日，沿用原规则不评库存，产量照常进入后续月份。

钢联与 SMM 各自保留共同窗口 12 次观测，另检验钢联较长的 22 次。区分全 14 组和后继仍在动态层的 4 组。点值采用同源库存和产量。较宽口径允许周记录间端点、替代分母及工艺量逐项半吨舍入。两家调查互不拼接。

## 钢联较长窗口的结果

每一格有 8 种设定，来自两组模型范围、两种数据口径和两种留存规则。最长一档允许从起算月保留到第 23 个生产月。只删去一个库存约束时，仍保留对应的整月生产。

|期初余量|允许的生产批次|可容纳的完整窗口|可容纳的逐次删月|
|---|---|---:|---:|
|没有|最多 23 个月|0/8|0/176|
|任意非增|没有新货|0/8|未做|
|任意非增|最多 23 个月|8/8|176/176|

用 4 个动态分支范围和调查点值，保留期初旧货时，分工艺的规则在预设的 2 个月档首次可行，统一规则在 12 个月档首次可行。只靠较短的前 12 次钢联观测，分工艺设定即使没有期初余量也能容纳。**这些期限只是试过的档位，无法据此估计实际库龄。**

## 计算核验

把各年龄的留存比例之差转成非负份额，各工艺份额和至多为一。对未能覆盖的差额，求将 $c$ 增加多少个月才能容纳，新增量不得为负。原吨数回代的容差为 $10^{-5}$ 吨，扣除对偶可行性误差后的下界超过 $10^{-7}$ 个月才判排除，介于两者间的情况保留待定。公开下界按每月 30 天向下截到 0.1 天，判定用未截断值。

三套调查窗口合计 336 个完整设计和 736 个删月设计，其中分别排除 214 和 313 个。独立计算直接用非增留存率建模，两批均逐项一致。逐期实物量、线性规划解和约束权重只保留在授权目录。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/批次库存复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_cohort_turnover --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_cohort_turnover_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_cohort_turnover
~~~
