# 476　按生产月区分新旧批次，能否同时解释前后两段库存

[核验约定](../references/lc_evidence_live_vintage_split_20261225.json) · [计算](../scripts/lc_evidence/live_vintage_split.py) · [汇总](validation/lc_evidence_live_vintage_split_20261225.json) · [测试](../tests/test_lc_live_vintage_split.py)

[固定生产窗口的比较](475b_lc_live_survey_comparator.md) · [一次只放开一条工艺](476b_lc_live_route_split.md)

**如果不同工艺的产品都按同样的速度出库，仅把历史分成两段仍解释不了整段钢联库存。区分生产工艺后，允许两段生产的批次使用不同的留存率，32 种设定中有 31 种可以容纳库存水平。**

## 分界前生产的货如何处理

沿用[净入库检验](446_lc_live_survey_balance.md)和[产量实绩比较](453_lc_live_output_increment.md)的分界。以 2025 年 10 月为后段第一个生产月，没有用库存误差重新挑日期。前段有 13 次库存观测，后段有 9 次。生产从 2024 年 7 月到 2026 年 6 月，每个月都保留实产。

同样是 2025 年 10 月末的库存，9 月生产、仍未出库的货沿用前段批次的次月留存率。10 月的新货才使用后段的当月留存率。分段之日不能重新填入一笔库存。令 $r$ 表示工艺，$a$ 表示自生产月起的月龄，$g(t-a)$ 是该批货生产时所属的时段。检查以下实物账能否成立。

$$
I_t=B_t+O_t+\sum_{r}\sum_{a=0}^{H-1}s_{r,a,g(t-a)}X_{r,t-a}.
$$

各段各工艺的留存比例在零和一之间，随月龄不增加。已知产量 $X$ 分别取钢联实产和四项工艺实产。$H$ 取 1、2、3、6。$H$ 超过 2 时，允许未知的 2024 年 7 月前余量 $O_t$ 在货龄限制内逐步退出。$H$ 为 1 或 2 时没有这种未知余量。原分支允许的库存 $B_t$ 仍可逐月独立取值。取值区间、舍入和货龄边界与[上轮同窗检验](475b_lc_live_survey_comparator.md)一致。

## 哪些条件改变了判断

每种规则下有 32 种设定，即两种生产来源、两组模型上限、两种计量口径和四个期限。下表为能容纳观测的设定数。

|约束的库存观测|统一留存率|区分工艺|
|---|---:|---:|
|22 次，所有生产批次沿用同一组规则|0/32|0/32|
|只约束前 13 次，规则固定|0/32|31/32|
|只约束后 9 次，规则固定|32/32|32/32|
|22 次，按生产月份分两段|0/32|31/32|

单看后 9 次，早期生产进入后期库存的部分也用同一套固定系数。联合检验中每批货保留原规则，两种检验的含义不同。分工艺分两段仍失败的 1 项使用钢联点值、动态分支上限且只保留当月产品。

**最有用的比较是当月和次月两批货。** 生产历史完整，允许改变留存率前 8 项都被排除，分工艺分段后 8 项都可以容纳。这为后续企业交付机制提供了具体检验对象。分段增加了自由度，不能由此认定真实企业发生过制度变化或库存只留两个月。

## 复核

逐一对照第 475、475b 节未分段的历史结果。主程序按生产月构造各工艺的滞后量，逐批回代，另用留存期限份额独立验证两批各 256 个问题。可行性和数值容差沿用[第 473 节](473_lc_live_cohort_turnover.md)。公开表的四个位置依次对应全窗固定、前段固定、后段固定、全窗分段。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/分期留存复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_vintage_split --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_vintage_split_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_vintage_split
~~~
