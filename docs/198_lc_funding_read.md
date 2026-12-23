# 198　库存的缓冲作用是否只来自生产企业变富

**在本次规定的转账方式下，即使把多出来的货按锚定价格从生产方金融资产中扣除，供给受限后的累计减产仍然明显较小。** 只调整金融资产而没有增加货物，减产幅度几乎不变。

[求解 E](../scripts/lc_evidence/funding_solve.py) · [核验](../scripts/lc_evidence/funding_read.py) · [汇总](validation/lc_evidence_funding_read_20261223.json) · [独立验证](../tests/test_lc_funding_read.py)

## 把实物和金融资产分开

[上一节](197_lc_robust_read.md)给企业的额外库存同时增加了实物和账面财富。保留同样的模型、期初创新、三个月限制与无事件基准，另把价值相当于 0.36 个稳态月产量的一笔期初债券余额从生产方转给下游。金额按稳态现货价计算为 0.04348604 个模型货币单位。金融资产加总不变，原有持仓、代管、生产线及采购承诺均不变。无论企业是否获得实物，转账额都相同。

由此有四种组合。D 为原对照，E 重新生成参考路径、二阶近似和三个月随机均衡。每行的冲击反应均相对**该行自身的无事件解**，并列出两套成本假设和两种初始创新的范围。表内每行含四对各自重新求解的条件实验。

|新增可售货 / 锚定月产量|生产方金融资产转出|首月现货对联合限制的反应|三个月合计产量反应|
|---|---|---:|---:|
|0|无，D|+0.29165% 至 +0.36546%|−0.34447% 至 −0.29261%|
|0|有，E|+0.29163% 至 +0.36544%|−0.34443% 至 −0.29258%|
|36%|无，D|−0.00238% 至 −0.00009%|−0.02490% 至 −0.00194%|
|36%|有，E|−0.00238% 至 −0.00009%|−0.02491% 至 −0.00194%|

在**无供给限制**时，另以第一行的首月现货价为分母。只转金融资产，现货价变动约 −0.000066% 至 −0.000057%。增库同时扣款，价格下降约 6.77%–6.96%。两种比较采用不同分母，前者检验同样限制对不同企业状态的影响，这里检验起点本身的水平差。

转账前后，低库存组每棵树的 273 个决策节点都出现到货上限约束和临时开动。增库 36% 后，到货上限仅在第三个月部分历史中触发，每棵树合计为 0 或 16 个节点。四组的加班节点数分别为 264、264、96、196，转账前后完全相同。节点按月份分别为 1、16、256，不能把跨月节点数相加再当成发生概率。

## 可以解释到哪一步

- 这笔转账抵消了生产企业按锚价计算的新增账面价值。均衡现货价会变化，实际财富、全社会实物总量和各部门的福利没有同时保持不变。该比较不能替代真实采购融资、授信限制或客户仓储合同。
- 用于本试验的货必须能由生产方决定是否出售。已经转移货权、正在等客户提走的货和委托加工成品都不能按同样办法进入可售状态。[货权调查](190_lc_title_scope.md)尚未给出这一比例。
- E 的 16 组共 4,368 个决策节点通过原门槛，最大原始残差 9.908e−12。每组另核 4,096 个直接后继账。128 个预设末期探针均出现债券和存货边际条件超差，最大 2.3592e−5，期货条件在原门槛内。保留[末期误差分解](199_lc_terminal_terms.md)。不得据此做长期模拟或将小额价格反号视作经验结论。

## 复核与重算

公开单测复查哈希与汇总。第二条测试需要本机授权档案。重算沿用第 195 节的 B 版中心，输出到新目录，比较数值和分支。私有压缩文件带有时间等属性，按对应批次的记录核验。

~~~powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$root = Join-Path $base '夜间推进_20261223'
$bench = Join-Path $base '高库存持续降载_20261223'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -X utf8 -W error -m unittest tests.test_lc_funding_read -q
python -B -X utf8 -W error -m tests.test_lc_funding_read --local "$base"
$work = Join-Path $bench ('高库存复算E_'+[guid]::NewGuid().ToString('N'))
foreach ($role in 'reference','alternative') {
    foreach ($sign in 0,14) {
        python -B -X utf8 -W error -m scripts.lc_evidence.funding_solve --root "$root" --src "$bench/高库存求解B" --out "$work/求解" --role $role --sign $sign
        python -B -X utf8 -W error -m scripts.lc_evidence.funding_read --root "$root" --src "$work/求解" --out "$work/复核" --role $role --sign $sign
    }
}
@"
import sys
from pathlib import Path
from scripts.lc_evidence import funding_read as mod
expected = mod.validate(mod.read(mod.OUT))['jobs']
for name, job in mod.collect(Path(sys.argv[1]))['jobs'].items():
    for field in ('results','comparisons'):
        mod.require(job[field] == expected[name][field], name)
"@ | python -B -X utf8 -W error - "$work/复核"
~~~
