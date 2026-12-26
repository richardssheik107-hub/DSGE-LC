# 481　两个月的批次规则能否延续至 2026 年 11 月

[登记](../references/lc_evidence_delivery_extension_20261226.json) · [计算](../scripts/lc_evidence/delivery_extension.py) · [证例复核](../scripts/lc_evidence/delivery_extension_check.py) · [公开结果](validation/lc_evidence_delivery_extension_20261226.json) · [测试](../tests/test_lc_delivery_extension.py)

**7 至 11 月的总产量与厂库没有进一步区分通过历史筛查的规则。** [第 477 节](477_lc_delivery_balance.md)先前通过的 68 项，在本轮两种工艺构成限制下都存在一套前后连贯的账。原来未通过的 452 项仍保留。能容纳存量的方案继续依赖每月自由调整模型库存部分，未解决它调整过快的问题。

## 新核对的是什么

采用[登录正文核对后的调查档](../scripts/lc_evidence/delivery_vintage.py)，读取钢联调研实产和厂家月末库存。7、8 月已有网页正文，9 至 11 月的证据得到核对。实产数值、公告来源和时间逐项对应[第 359 节](../scripts/lc_evidence/live_plan.py)。11 月实产于 11 月 30 日公布，厂库在 12 月 2 日公布。原来已经接触过这些统计期的数据，这次延长属于事后核验。

[第 326 节](326_lc_emp_late.md)中的通惠 8 月 28 日版只为本段提供了 7 月的完整四工艺产量。锂辉石、锂云母、盐湖和回收加总等于其印刷总量。没有证据说明通惠与钢联覆盖同一批企业。一个检验允许每个月按任意非负权重分配钢联实产，权重合计为一。另一个仅把通惠 7 月构成按比例套在钢联 7 月实产上，作为外部限制。8 至 11 月不填入任何工艺份额，没有用开工率替代缺失的产量。历史以外部工艺吨数为起点的组在延长段改用钢联总量，只作换口径的敏感性比较。

## 怎样确保用同一批货做检验

保留 2024 年 7 月起的连续生产、22 次历史厂库水平和 2025 年 10 月起的后段规则。6 月批次按原量进入 7 月的次月留存项。设第 $t$ 月钢联实产为 $Q_t$，其未知构成为 $w_{tr}$。对每一条工艺 $r$，当月留存率 $s_{r0}$ 和次月留存率 $s_{r1}$ 都沿用该批货生产时的规则。在延长段，批次贡献为

$$
R_t=Q_t\sum_r w_{tr}s_{r0}+Q_{t-1}\sum_r w_{t-1,r}s_{r1}.
$$

同一批次在两个年龄使用同一构成。调查总量减去批次贡献后，剩余部分仍须落在指定的模型库存覆盖区间。点值使用已刊实产，宽口径中延长段允许实产与分母各自取发表精度半单位范围，厂库存量保持原值。不添加期初货，不在 7 月另选新规则。每个检验在所有能通过历史条件的留存率中寻找可共同解释历史和延长段的一套。不同截止月可以得到不同证例，不能把这些证例接成一条估计路径。

## 逐段结果

每行包括两种历史产量来源、两组分支、两种计量口径以及 13 种工艺变化限制。每格是 104 项中可容纳对应库存的数量。两种工艺构成检验逐项判定相同。

|模型库存可用范围|原历史未通过|至 7 月|至 8 月|至 9 月|至 10 月|至 11 月|
|---|---:|---:|---:|---:|---:|---:|
|零至全库上限|44|60|60|60|60|60|
|自有下限至全库上限|96|8|8|8|8|8|
|只计全库|104|—|—|—|—|—|
|只计自有库存|104|—|—|—|—|—|
|各月冻结权重最宽范围|104|—|—|—|—|—|

横线表示历史已排除，没有进入延长段。冻结权重未向后外推。每个截止月在两项构成检验下各有 68 个历史合格方案，全部有实物账证例。680 个条件检验没有新增排除或未决结果。它们共用同一历史，不能解释为 680 次独立预测成功。7 月构成约束没有新增排除，不能据此认定 8 至 11 月企业确实按所求构成生产。

## 计算与复核

约束包含未知工艺份额与未知留存率的乘积。程序先求线性外界，必要时对留存率区间细分。通过必须有共同份额与留存率的直接证例，排除必须有覆盖整个区间的对偶证书。达到预设搜索上限则保留未决。本轮全部可行证例在首个区间找到，未使用细分。复核逐月按生产批次累加，核对前后段留存率、变化方向、实物边界和份额总和，最大数量误差低于 $2\times10^{-11}$ 吨。两批归档一致，另有 6 项便携测试覆盖跨期、拒绝证书和公开汇总。

在仓库根目录将变量 STUDY 指向授权工作稿目录，保留第 477 节本机输入。命令使用新的输出目录。

~~~powershell
$study = $env:STUDY
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
$root="$study/交付与存量_20261226"
$out="$root/批次延长复算_$([guid]::NewGuid())"
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_extension --study "$study" --base "$root/可调库存A" --version A --dest "$out/A"
if($LASTEXITCODE){throw 'A'}
python -B -X utf8 -W error -m scripts.lc_evidence.delivery_extension --study "$study" --base "$root/可调库存B" --version B --dest "$out/B" --match "$out/A"
if($LASTEXITCODE){throw 'B'}
python -B -X utf8 -W error -m unittest -v tests.test_lc_delivery_extension
if($LASTEXITCODE){throw 'portable'}
python -B -X utf8 -W error -m tests.test_lc_delivery_extension --study "$study" --a "$out/A" --b "$out/B"
if($LASTEXITCODE){throw 'private'}
~~~
