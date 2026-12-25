# 475b　统一生产历史起点后，换用钢联产量能否解释厂库

[核验约定](../references/lc_evidence_live_survey_comparator_20261225.json) · [计算](../scripts/lc_evidence/live_survey_comparator.py) · [汇总](validation/lc_evidence_live_survey_comparator_20261225.json) · [测试](../tests/test_lc_live_survey_comparator.py)

[整轮价格、产量、库存与升贴水](472a_lc_live_decision.md) · [旧货与新货](473_lc_live_cohort_turnover.md) · [42 个月实际生产](474_lc_live_prior_production.md) · [钢联口径](475_lc_live_survey_turnover.md)

**单独改用钢联实产，56 项完整窗口比较中没有一项从排除变成可容纳。下一轮优先处理库存交付和货权，保留分工艺生产与公告排产，暂不锁定主模型或启动正式估计。**

## 一、问题出在产量来源，还是期初余额

按月产量折算，钢联与 SMM 同时覆盖的 12 次厂库平均分别为 0.46、0.68 个月。已核对分支的平均值约 0.12–0.14 个月，最高约 0.22 个月。这里比较的是包括客户货在内的厂内实物。它与可立即出售的机动库存是两笔不同的账。

上一项发现，改用钢联调研产量后，一些较长期限的规则可以覆盖厂库。但钢联连续调研量比四工艺资料晚 18 个月开始。可见生产史变短，能自由分配的旧货也随之增多。因此增加这项配对检验。

两边都只使用 2024 年 7 月至 2026 年 6 月的 24 个实际生产月，同一组钢联库存、同一套模型库存上限、同一计龄和旧货退出规则。左边取锂辉石、云母、盐湖与回收四项工艺实产，右边换成钢联实产。统一规则直接使用总量，分工艺规则保留原工艺份额。点值和舍入敏感性分开。每次只按产量来源更换相应的计量范围。

|用工艺实产 → 改用钢联实产|完整窗口|去掉一次库存观测|
|---|---:|---:|
|两边都排除|36|436|
|两边都能容纳|19|247|
|排除 → 能容纳|0|0|
|能容纳 → 排除|1|21|
|合计|56|704|

56 项等于 7 个生产批次期限乘 8 种设定。704 项是 4 档期限、8 种设定和 22 次删月的组合。都反复使用同一段市场历史。完整窗口唯一改变分类的是 12 个月档、4 组动态分支、钢联点值和分工艺留存。两边的最小缺口有时缩小、有时扩大。这里比较的是能否容纳整段库存水平，不能据此评价哪家调查更准确。

## 二、能据此调整什么

1. **不再用手工抬高期初库存来判断模型是否合格。** 允许有一笔随意下降的旧货时，钢联 22 次库存对照可以容纳。用 2023 年起的已知分工艺产量追溯，这一结果消失了。尚未观察到的早期余量、样本范围变化和企业实际交付都有可能造成差异。
2. **保留每个月的实物转移。** 同一起点下，两套实产在最多保留 1、2、3、6 个月的各档均不能覆盖完整窗口。更长档位同时放宽了旧货，不能据此推断长期积压货实际存在。下一步按货权区分可售、履约与客户委托货，跟踪出库、延期、转为可售和资金占用。每笔出库都要有上期结存或本期实产作来源。
3. **继续用市场资料约束均衡。** 直接用排产、可见合约价和零变化仍是比较基准。目标是同一条路径上的价格、产量、库存和期货升贴水共同得到解释。先核对企业及调查口径，再对候选机制重新求解并验证原方程。这里没有更新模型参数，也没有产生新的随机均衡政策。

## 三、复核与交付范围

[复核程序](../scripts/lc_evidence/live_turnover_release.py)及[测试](../tests/test_lc_live_turnover_release.py)覆盖第 473、474、475 和本节，每批 1,072、464、760、760 项，共 3,056 项约束检验。每批 1,945 项排除、1,111 项可容纳，没有数值待定项。两批使用同一批市场资料。原始解和对偶界限逐项回代，另一套独立实现复得相同分类。**可容纳只说明没有被这组必要条件排除。** 模型库存部分已允许在每个月独立选择，尚未要求连续决策与资金约束全部成立。

~~~powershell
python -B -W error -X utf8 -m scripts.lc_evidence.live_turnover_release
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_cohort_turnover tests.test_lc_live_prior_production tests.test_lc_live_survey_turnover tests.test_lc_live_survey_comparator tests.test_lc_live_turnover_release
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
python -B -W error -X utf8 -m scripts.lc_evidence.live_turnover_release --study "$study"
~~~

前两条只需公开仓库和项目依赖，第三条需要本机 A、B 两份完整授权记录。逐月调查数据、政策状态和线性规划明细均留在本地。本节复算还要读取第 475 节已核准的两批同源周转记录。

## 授权复算

保留上游私有目录，另建目录核验。下列命令不写入原档。

~~~powershell
$study="$HOME/Desktop/组会/碳酸锂DSGE论文工作稿"
$out="$study/实据校核_20261225/同窗周转复算_$([guid]::NewGuid())"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach($v in 'A','B'){
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_survey_comparator --study "$study" --version $v --dest "$out/$v"
  if($LASTEXITCODE){throw "audit $v"}
}
Get-FileHash "$out/A/audit.json","$out/B/audit.json","docs/validation/lc_evidence_live_survey_comparator_20261225.json"
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_survey_comparator
~~~
