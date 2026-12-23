# 196　终端二阶近似的步长诊断（C 版）

**38 组有限期决策全部通过，336 个延续检查点全部超差。** 两组步长减半试验的延续误差都增大。C 版保留作数值诊断，库存与降载的联合实验以第 197 节 D 版为准。

[二阶近似](../scripts/lc_evidence/curvature.py) · [联合求解](../scripts/lc_evidence/joint_curve.py) · [冻结复核](../scripts/lc_evidence/joint_read.py) · [逐案结果](validation/lc_evidence_joint_read_20261223.json) · [独立检验](../tests/test_lc_joint_read.py)

## 近似与结算

沿用 B 版 24 个月的参考路径，末月二阶项置零，从第 23 月倒推至第 3 月。27 个状态中，担保品只影响约束余量，两项旧头寸与旧期货价通过结算款进入财富。其余 23 个坐标按各自宽度归一化，拟合 26 项控制的局部二次函数。

给定下一期规则，记含全部 16 个后继的条件残差为 $R(z,u)$。在中心解 $(0,v)$ 用复步法取一阶导数，解 $R_u L=-R_z$ 得控制斜率。令 $g_d(s)=R(sd,v+sLd)$，沿方向 $d$ 的二次项系数满足

$$
R_u Q(d)\simeq-\frac{g_d(h)+g_d(-h)-2g_d(0)}{2h^2}.
$$

先取各坐标方向，再取两两之和并扣除相应对角项，得到含交叉项的 276 个系数。该近似用于终端预测，树内各月另行联合求根。

实际头寸相对参考头寸的结算差额为 $a(P-F)-\bar a(P-\bar F)$，其中 $a,F$ 为上月头寸和约定价。代入现货规则后得到标量二次方程，取与中心连续的根，保留该现货价并调整工资满足 CES 价格指数。按最终报价复算，财富偏差最高 $5.83\times10^{-18}$，四方预算、净结算与资源账误差均低于 $1.34\times10^{-15}$。

## 有限期通过，延续未通过

两套成本规则、初始创新 0 与 14，分别额外赋予稳态月产量的 0%、36%、50%、60% 作为期初可售货。每组比较无事件与[第 193 节](193_lc_duration_read.md)的三个月联合限制（云母降载 15%，辉石自营到货上限 99%），共 32 组三个月树。增库 50% 的共同成本 0、分工艺成本 14 各加做无事件半步和两种情景的四个月树，第四个月解除限制。

- 树内 26,758 个动态节点逐一检查 16 个后继，含终端静态账。最大原始残差 $9.55\times10^{-12}$，低于 $10^{-8}$，结算误差不超过 $10^{-12}$，余量均为正。
- 到终端，将编号 0 和 15 组成的全部历史各向前展开 16 支。债券、可售库存、期货最优条件的最大误差分别为 $8.02\times10^{-5}$、$3.95\times10^{-5}$、$1.09\times10^{-7}$。延长到四个月的 64 个检查点也全部超差。

|增库 50% 且无事件|原步长 $10^{-4}$ 延续峰值|半步 $5\times10^{-5}$ 延续峰值|首月现货绝对差|
|---|---:|---:|---:|
|共同成本 0|$4.35\times10^{-5}$|$7.90\times10^{-5}$|$1.51\times10^{-7}$|
|分工艺成本 14|$2.71\times10^{-5}$|$8.02\times10^{-5}$|$4.33\times10^{-7}$|

首月价格变动很小，延续精度却对步长敏感。相近残差相减的舍入误差可能随 $1/h^2$ 放大。[D 版](../scripts/lc_evidence/robust_curve.py)改在两侧用复步求方向导数，再对导数作中心差分。

## 复核与重算

前两条 Python 命令依次检查公开材料和本地 B、C 原归档。需重算时再执行其余命令，输出到新目录。

~~~powershell
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) '组会/碳酸锂DSGE论文工作稿'
$root = Join-Path $base '夜间推进_20261223'
$bench = Join-Path $base '高库存持续降载_20261223'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -X utf8 -m unittest tests.test_lc_joint_read -q
python -B -X utf8 -m tests.test_lc_joint_read --local "$base"

$work = Join-Path $bench ('高库存复算C_'+[guid]::NewGuid().ToString('N'))
foreach ($role in 'reference','alternative') {
    foreach ($sign in 0,14) {
        python -B -X utf8 -m scripts.lc_evidence.joint_curve --root "$root" --src "$bench/高库存求解B" --out "$work/求解" --role $role --sign $sign
        python -B -X utf8 -m scripts.lc_evidence.joint_read --root "$root" --src "$work/求解" --out "$work/复核" --role $role --sign $sign
    }
}
@"
import sys
from pathlib import Path
from scripts.lc_evidence import joint_read as jr
expected = jr.validate(jr.read(jr.OUT))['jobs']
for name, job in jr.collect(Path(sys.argv[1]))['jobs'].items():
    jr.require(job['results'] == expected[name]['results'], name)
"@ | python -B -X utf8 - "$work/复核"
~~~
