# 430a　能否在月初前看见磷酸铁锂排产的增长方向

[口径登记](../references/lc_evidence_live_predemand_20261225.json) · [数据接口](../scripts/lc_evidence/live_predemand.py) · [汇总证书](validation/lc_evidence_live_predemand_20261225.json) · [独立复核](../tests/test_lc_live_predemand.py)

**2026 年 2—6 月的五份计划都在目标月开始前刊出，也都早于当月第十个交易日。** 同一份正文中的计划量和上月调研产量按各自末位精度取区间后，五个方向均可确定。后续五份目标月实产调查也有完整正文。这个小窗口只支持检验下游预告方向与市场变化有无联系。

## 同一篇公告里比较哪两个数

[第 351 节](351_lc_emp_steel_demand.md)的正式资料中，部分月份只有摘要。先限定在[第 429 节窗口](../references/lc_evidence_live_scale_decision_20261225.json)内，只保留有成对正文的上述五个月。版本 A 读“钢联需求B”，版本 B 读“钢联需求C”。逐页重新读取磷酸铁锂产量正文及标题，核对前月统计期、次月计划期、页面时间、链接日期、网页哈希、页面原文和两张成对清单。相邻月份共用一篇文章，五组配对涉及六篇正文。

令 $a$ 为同篇公告报告的上月磷酸铁锂产量，$b$ 为该公告对目标月的计划。每个显示值按其各自小数位数 $k$ 从万吨换算为吨，取舍入半宽 $5{,}000\times10^{-k}$ 吨。以 $u,v$ 分别表示 $a,b$ 的半宽。计划相对上月实绩的比例范围为

$$
\left[\frac{b-v}{a+u},\ \frac{b+v}{a-u}\right].
$$

下端严格大于 1 记为正，上端严格小于 1 记为负。接触或跨过 1 记为方向不明。五份正文的前瞻措辞均与吨数方向一致，正文所列环比百分数的舍入区间也都与上述范围重合。分母和分子均是磷酸铁锂月度实物量，没有按自然日换算，也没有把它换成碳酸锂吨数。

目标月实绩文章只核验事后覆盖，不参与比例。修改后续实现量或计划误差不会改变信号。按同篇实绩和计划比较的做法与[第 396 节](396_lc_live_announced.md)、[第 421 节](421_lc_live_inherited_plan.md)相同。第 421 节的原检验期早于本节，未将两批月份合并。调查时点在月末最后一天，仍可能修订，不能视作事后最终核定产量。

## 相对于盐厂排产的时间

核对第 396 节盐厂公告、[第十交易日报价](321_lc_emp_market.md)和第 351 节配对记录。五份磷酸铁锂预告有三份早于相应的盐厂公告，另两份与盐厂公告同日但更晚。因此，若研究盐厂公布计划当时的信息，只有三份在时间顺序上符合要求。若研究目标月第十交易日，两类公告均已刊出。五份盐厂公告中另有三份带原有口径或文字标记，保留原标记，不据此改写磷酸铁锂方向。

这里的“可见”指归档网页显示的刊载时间，不保证每个终端的实际接收时间。终版调查、春节及月长变化、生产安排、在手订单和库存都可能影响计划。不能把月度方向直接赋给模型的需求创新，也不能凭五个重合月份识别因果或估计传导强度。

## 接口和核验

`inputs(study, version)` 返回按目标月索引的字典，月份采用 `YYYY-MM`。有正文但区间无法判定的返回 0，方向明确的返回 +1 或 −1。缺失、仅摘要或时点不符的月份不提供键，归档指纹冲突直接报错。模块提供 `FILES` 和 `OUT` 供后续证据登记。逐月方向、数值、精度和时点仅放在本机 `bridge.csv`，公开证书只列覆盖数量与文件指纹。

两次正式复核的表格逐字节相同。第 321 节的市场 A 保留较早程序的清单，市场 B 登记了增加秩检查后的程序。此处固定核对市场 A 原清单摘要，两版引用的月表均须与第 321 节公开摘要相同。便携检查通过 5 项。本地另用第二种网页解析器、精确分数和逐合约交易日并集核对全部正文、比例端点、公告次序及第十交易日，两个版本均通过。

在仓库根目录将 `$study` 设为授权研究资料根目录。正式结果为“下游预告A、B”。复算使用新目录，最后一条命令独立核验正式目录。

```powershell
$live = Join-Path $study '实据校核_20261225'
$env:PYTHONPATH = (Get-Location).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -X utf8 -m scripts.lc_evidence.live_predemand --study "$study" --version A --dest "$live/下游预告复核A"
python -B -X utf8 -m scripts.lc_evidence.live_predemand --study "$study" --version B --dest "$live/下游预告复核B" --match "$live/下游预告复核A"
python -B -X utf8 -m unittest discover -s tests -p test_lc_live_predemand.py -v
python -B -X utf8 tests/test_lc_live_predemand.py --study "$study"
```
