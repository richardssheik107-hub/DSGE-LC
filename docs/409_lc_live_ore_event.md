# 409　分别计入锂辉石和锂云母成本，产量偏差能缩小多少

[费用方案](../references/lc_evidence_live_ore_event_20261225.json) · [条件重解](../scripts/lc_evidence/live_ore_event.py) · [独立账目](../scripts/lc_evidence/live_ore_ledger.py) · [全分支复核](../scripts/lc_evidence/live_ore_report.py) · [汇总](validation/lc_evidence_live_ore_event_20261225.json) · [测试](../tests/test_lc_live_ore_report.py)

**两矿成本差主要改变生产结构。** 把外购成本代理分别传给两条自营路线，辉石相对云母与盐湖合计产量的增速误差在每组比较中均有 11 个月缩小，共考察同样的 14 个月。所有对照中的总量响应改变量最大为 0.00115 个对数百分点。单靠工艺间改配难以消除[给定价格时的总量偏差](402_lc_live_supply_gap.md)。

## 如何记账

沿用[第 408 节](408_lc_live_relative_ore.md)已核对的成本代理和前期固定的过滤方式。共同成本 $m=\bar m\exp(x_1)$ 使用混合成本残差。自营两线以稳态自营量为权重 $\omega_j$，归一为和等于 1。令 $r_j$ 为当期或上期各路线成本创新，附加单位支出为

$$
w_j=m\left(\frac{\exp(r_j)}{\sum_k\omega_k\exp(r_k)}-1\right).
$$

两线实际承担的单位成本之比恰为 $\exp(r_{\mathrm{辉}}-r_{\mathrm{云}})$。稳态组合下净支出为零，改配后按实际自营量支付。盐湖和客户自带料都不追加这笔支出。核对边际生产条件、委外替代价、产线启用偏导、现金收支与总资源，避免把产能影子价格当成真实付款。两项附加费用只在根节点生效，全部后继恢复原方程，共同成本继续按原规律传递。这是相对成本当月全额传递的情景，企业的实际采购合同仍未观测。

## 结果

目标月为 2024 年 8 月至 2025 年 9 月。三期与四期各设自由头寸、近月限量两种规则，均采用 worker 终端。每月独立从未受冲击的同一参考根出发，分别施加同期、滞后一期、同期叠加[行业排产](406_lc_live_schedule_state.md)。表内为每一对设计的相对均方根误差区间，越低越好。联合误差等权合并实际现货、原生产量、冶炼库存的对数变化和当期对数升贴水，各自用零基准标准化。分工艺误差另算，不重复计入联合误差。

| 信息 | 辉石相对其余路线，共同成本 | 拆分后 | 拆分后总产量 | 拆分后四项联合 |
|---|---:|---:|---:|---:|
| 当月成本 | 约 1.008 | 0.982–0.983 | 约 0.982 | 1.005–1.024 |
| 上月成本 | 约 1.015 | 0.995–0.996 | 约 0.979 | 1.020–1.038 |
| 当月成本和排产 | 1.024–1.025 | 0.999 左右 | 0.801 左右 | 0.991–1.013 |

分线后，辉石和云母各自的最大改变量分别达到 0.820、1.054 个对数百分点，远高于行业总量。即使加入排产，四项联合结果仍跨过 1。以当期冲击后的根相对基准根的变化对照市场环比，只检验即时机制和费用的增量作用。每个月都重置起点，无法识别实际采购价传递弹性或跨月因果。月内能看到的信息和风险溢价另见[第 410 节](410_lc_live_ore_pricing.md)。

## 复算

336 个根均在精确输入下直接解出，无须中间步。最大数值误差为 $5.29\times10^{-11}$ 以内，共核对 1,768,704 个条件后继。两组独立上游分区复核一致。下列命令在已有第 375、380、390、406、408 节数据与解的授权副本执行。

```powershell
$study = $env:LC_STUDY
$live = "$study/实据校核_20261225"
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS="1"
foreach ($i in 0..3) {
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_ore_event --study "$study" --index $i --out "$live/两矿成本A"
  if ($LASTEXITCODE) {throw "solve"}
}
foreach ($v in "A","B") {
  foreach ($i in 0..3) {
    python -B -W error -X utf8 -u -m scripts.lc_evidence.live_ore_report --study "$study" --archive "$live/两矿成本A" --version $v --dest "$live/双矿核验$v" --index $i --pair 0 1 2
    if ($LASTEXITCODE) {throw "audit"}
  }
  python -B -W error -X utf8 -u -m scripts.lc_evidence.live_ore_report --study "$study" --archive "$live/两矿成本A" --version $v --dest "$live/双矿核验$v"
  if ($LASTEXITCODE) {throw "join"}
}
python -B -W error -X utf8 -m unittest -q tests.test_lc_live_ore_ledger tests.test_lc_live_ore_report
```
