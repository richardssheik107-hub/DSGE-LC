# 415　同时处理下游借款约束和末期产量，逐月重解能延续多久

[设计](../references/lc_evidence_live_combined_20261225.json) · [逐月求解](../scripts/lc_evidence/live_combined.py) · [独立核账](../scripts/lc_evidence/live_combined_verify.py) · [分支复验](../scripts/lc_evidence/live_combined_report.py) · [汇总证书](validation/lc_evidence_live_combined_20261225.json) · [边界测试](../tests/test_lc_live_combined_verify.py) · [报告测试](../tests/test_lc_live_combined_report.py)

**给定需求和成本信号选出的历史，两种头寸规则都能连续走完 16 步。但把新一期的决策代回上一期，12 个检查点无一仍满足原条件。** 不按实际信号挑选历史时，自由头寸有 2 条、近月限量有 3 条在途中停止。核对失败档案发现，严格余量首先在末端的劳动者或生产者债券余额上转负。近月限量另有一次状态的两种初值都未达到数值容差。

## 每次向前推进一个月，保留哪些状态

沿用[第 411 节](411_lc_live_roll.md)的连续历史、第 6 组低库存起点及劳动者消费闭合。每次从已接受的树取出选定后继的全部 27 个状态，继承订单、实物、产线、原料、债券和未结算头寸，再求一棵三期树。先用上次计算的相应子树延长一层。若失败，仍在同一组继承状态上改用参考解作初值。相同的创新前缀共用结果。两种初值都失败就停下，后面月份不补齐。

- **末端生产。** 采用[第 400 节](../references/lc_evidence_live_endogenous_leaf_20261225.json)的解作初始参照。根据结算后财富，先求未受约束时的目标产量和三条产线的启用量，再对照实际产能约束下的数量与启用边际。二者同时调整，避免固定产量后只许改开工率。独立核算实物、加工费、产能乘子、库存和市场出清。
- **下游融资。** 沿用[第 413 节](../references/lc_evidence_live_credit_20261225.json)的 E35。动态节点要求下游下一期债券面值高于或等于原下限，债价减下游预期贴现因子非负，两项互补。末端消费取原目标和预算上限中较小者。末端触限没有下一期最优条件的含义。劳动者和生产者债券仍须严格高于原下限。
- **信息和样本。** 实际资料覆盖 2024 年 5 月至 2025 年 9 月，起点采用模型参考状态，后续 16 次月变动对应 2024 年 6 月至 2025 年 9 月。按照[原抽样程序](../scripts/lc_evidence/live_roll.py)固定种子 2026122601，先以全部月份的需求代理与成本残差给创新序列赋权。需求采用三个月按 1、2、1 加权的兑现顺序，开头两期缺前史不参与需求距离计算。最高权重组用同一需求和成本序列配两条相反的投资冲击序列。条件抽样组和等概率先验组各 8 条，两组沿用同一批随机数及其对偶。组别决定沿哪条路径前进，树内决策和定价始终用 16 个等概率后继。

## 可行范围与未通过的路径

|检查项目|自由头寸|近月限量|
|---|---:|---:|
|最高权重组走完 16 步|2/2|2/2|
|条件抽样组走完 16 步|8/8|8/8|
|先验组走完 16 步|6/8|5/8|
|去重后需重解的状态数，含检查旁支|299|299|
|求解尝试 / 通过|301 / 297|302 / 296|
|明确复验的一期后继，含失败尝试|351,568|352,736|
|通过树中下游动态触限 / 末端触限的节点数|467 / 20,446|0 / 320|
|通过树中求解残差最大值|7.27×10⁻¹¹|8.69×10⁻¹¹|

每棵树有 1 + 8 + 64 个动态父节点，每个展开 16 个后继，合计 1,168 个。仅抵押冲击符号不同的两支先核对转移、支付和抵押余量，触限计数按保存的八分支树计算。节点数不代表独立月份或企业数量。两组已通过树的下游互补误差均低于 $7.3\times10^{-12}$。

### 失败落在哪个约束

公开证书对严格余量只存最小值。另读 10 份失败档案的状态和决策，逐层恢复每一项严格余量，核对最低值与原记录一致。下表的路径序号从 1 起算。每一行代表同一继承状态下的两次失败，列出的数量均为一份解中违反该条件的 **第 3 层节点数**。两种初值的失败字段和数量一致。

|头寸规则|先验路径|首次失败步|严格条件|违反数 / 512|两次求解残差较大值|
|---|---:|---:|---|---:|---:|
|自由|3|16|劳动者债券面值|130|3.79×10⁻¹³|
|自由|6|5|劳动者债券面值|232|3.68×10⁻¹³|
|近月|3|16|劳动者债券面值|192|2.15×10⁻¹³|
|近月|5|16|生产者债券面值|8|2.15×10⁻¹³|
|近月|6|5|劳动者债券面值，且方程超差|232|2.64×10⁻³|

前四行的数值方程达标，严格经济条件未通过。最后一行的继承子树与备用初值残差分别约为 $8.67\times10^{-4}$ 和 $2.64\times10^{-3}$，涉及预算、持仓、库存等多项条件。这里记录的是未收敛迭代点上的负余量，无法判定可行解必然违反劳动者的借款限制。全部 10 次尝试均未见净加工费转为非正，也没有把下游合法触限列作严格条件失败。第 5、16 步表示当次重解开始的时点，负余量发生在其三期后的拟议边界，不能解释为真实账户在当月违约。

## 为什么单棵树通过后仍需检查上一期

在第一条最高权重路径的第 0、3、6、9、12、15 步，固定当期决策，让 8 个不同后继各自重新规划三期，再恢复抵押冲击的两个符号，代回原父节点。两组的 6 个检查点都得到全部后继。原树的父节点原量误差均小于 $3.1\times10^{-14}$。替换后，自由头寸的原量误差为 0.0429–0.0780，近月限量为 0.0429–0.0470，均超过 $10^{-8}$ 的容差。债券定价、下游动态互补、持有库存和期货选择均有偏离。各检查点的严格余量仍为正。**滚动延长一期会改变上一期所依赖的未来选择，尚不能把这些局部解当作同一套可持续的随机均衡政策。**

完整组只在 2024 年 8 月至 2025 年 9 月的 14 个月评分。现货按当月 CPI 平减，现货、三线原生产量、冶炼库存取对数变化，次月期货收盘升贴水用当期 $\log(F_1/P)$。逐月先在组内平均，再分别除以零基准的均方根误差。四项相对误差平方等权平均后开根得到联合误差。

|条件抽样组|现货|产量|冶炼库存|升贴水|联合误差|最高权重组联合误差|
|---|---:|---:|---:|---:|---:|---:|
|自由头寸|0.836|1.073|1.060|1.085|1.019|1.157|
|近月限量|0.838|1.070|1.071|1.125|1.032|1.175|

现货一项好于零变化，其余三项仍差。先验组有未完成的路径，整组不评分。同一父节点内按当月资料重新赋权与实际沿选定分支滚动的区别见[第 416 节](416_lc_live_carry_signal.md)。

## 复算

对同一份已保存的求解档案，A、B 两次复验的两个路径文件和汇总证书逐字节一致。两份证书均与公开版本相同。

需要授权工作根的原有资料、第 375、380 节基准解、第 400 节三期解及两批复验、第 390 节月表和第 411、413 节的上游输入。设置环境变量 LC_STUDY。下列命令默认复用原始联合约束档案，已有结果按来源与哈希核对，缺少的尝试按原规则求解。若独立从头求解，先将 LC_ARCHIVE 设为另一个新目录。求解轨迹与文件摘要受本地运行环境影响。

~~~powershell
$study = $env:LC_STUDY
$live = "$study/实据校核_20261225"
if (-not $env:LC_ARCHIVE) { $env:LC_ARCHIVE = "$live/联合约束A" }
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach ($i in 0,1) {
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_combined --study "$study" --index $i --archive "$env:LC_ARCHIVE" --group modal both prior
  if ($LASTEXITCODE) { throw "solve" }
}
$out = "$live/联合复验_$([guid]::NewGuid())"
foreach ($v in "A","B") {
  $dest = "$out/$v"
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_combined_report --study "$study" --version $v --archive "$env:LC_ARCHIVE" --dest "$dest" --index 0 1
  if ($LASTEXITCODE) { throw "audit" }
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_combined_report --study "$study" --version $v --archive "$env:LC_ARCHIVE" --dest "$dest"
  if ($LASTEXITCODE) { throw "join" }
}
foreach ($file in "audit.json","c0/paths.csv","c1/paths.csv") {
  if ((Get-FileHash -LiteralPath "$out/A/$file").Hash -ne (Get-FileHash -LiteralPath "$out/B/$file").Hash) { throw $file }
}
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_combined_verify tests.test_lc_live_combined_report
~~~

为便于从保存的解核对表中的严格条件，接着在同一 PowerShell 会话执行以下只读检查，无需求解器迭代。

~~~powershell
@'
import os
from pathlib import Path
import numpy as np
from scripts.lc_evidence import live_combined as job
from scripts.lc_evidence.record import read, digest, require

study = Path(os.environ["LC_STUDY"])
archive = Path(os.environ["LC_ARCHIVE"])
for i,mode in enumerate(("free","near")):
    t,_ = job.base.op.build(study,"A",mode,"worker",3)
    for f in sorted((archive/f"c{i}").glob("*/*/audit.json")):
        r = read(f)
        if r["accepted"]:
            continue
        path = f.with_name("solution.npz")
        require(digest(path)==r["artifact"] and r["policy"]==t.artifact,"Witness")
        minimum,detail = np.inf,[]
        with np.load(path,allow_pickle=False) as a:
            for j in range(4):
                x,v = a[f"x{j}"],a[f"v{j}"]
                z = t.allocation(x,v)
                margins = job.check.credit.risk.book.detail(t,x,z)["margins"]
                for key,y in margins.items():
                    if key in ("urgency","inv","debt_D"):
                        continue
                    minimum = min(minimum,float(y.min()))
                    if y.min()<=0.:
                        detail.append((j,key,int((y<=0.).sum())))
                if z["fee"].min()<=0.:
                    detail.append((j,"gross_fee",int((z["fee"]<=0.).sum())))
        require(abs(minimum-r["check"]["bad"]["strict"])<1.e-11,"Strict")
        print(mode,len(r["prefix"]),r["seed"],r["limit"],minimum,detail)
'@ | python -B -X utf8 -W error -
~~~
