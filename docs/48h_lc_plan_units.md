# 48h　核准 2023 年 5 月预告单位后，哪一个月仍然偏离

[原件记录](../references/lc_evidence_plan_units_20261220.json) · [核对程序](../scripts/lc_evidence/plan_units.py) · [实物对照](validation/lc_evidence_plan_units_20261220.json) · [测试](../tests/test_lc_plan_units.py) · [同口径限制](43d_lc_outlook_levels.md) · [上月价格与执行偏差](48f_lc_schedule_envelope.md)

**2023 年 5 月预告与初报的相差主要出在比较基期，6 月仍有 4,141 吨实物偏差。** 这两个月在原 28 期 D 中的分项合计约占 71.4%。这是按全期均值和方差分摊交叉乘积的结果，不能理解为这两个月解释了市场波动的七成。

|目标月|上期初报吨数|预告吨数|实绩初报吨数|刊载增速之差|实绩相对预告吨数|
|---|---:|---:|---:|---:|---:|
|2023 年 5 月|27,333|33,556|33,382|14% − 23% = −9 个百分点|−174 吨，约 −0.52%|
|2023 年 6 月|33,382|36,982|41,123|23% − 11% = +12 个百分点|+4,141 吨，约 +11.20%|

[5 月 10 日中文月报](https://news.smm.cn/news/102204820)漏写的单位，经[当日英文版](https://news.metal.com/newscontent/102209373-exclusive-chinas-metals-output-in-april)和[5 月 14 日中文专题](https://news.smm.cn/news/102213294)交叉核实为吨。三份属于同一机构。初报和下一次预告见[6 月月报](https://news.smm.cn/news/102240775)与[英文版](https://news.metal.com/newscontent/RQMQBBPEHTZP7GYQ2UKTX5EK4VQ2B7N7BMI3GJA-exclusive-chinas-metals-output-in-may)。[7 月初报](https://news.smm.cn/news/102279038)及[英文版](https://news.metal.com/newscontent/BY6IJJLJEXRMW367GMAJXYMF2A4B5VXEB3BNKTY-exclusive-chinas-metals-output-in-june)提及矿石供应改善、部分受检查影响的企业复产和新线投产。缺少逐厂反事实，不能把 4,141 吨直接归给需求订单、供给恢复或某一家企业。

若把 33,382 吨直接除以上月初报 27,333 吨，增速约 22.13%，无法得到公布的 14%。刊载环比隐含的比较量约 29,282 吨。具体调整方式未披露，保留两套正式数字。仅为衡量影响，维持原 28 期分母、只用这两个月的对数吨数偏差替换原执行偏差，D 从 0.260 降至 0.181。该混合口径仅作灵敏度检查。

## 可比日期与实物量

对有明确相邻吨数的月份，$Q_t^a$ 为初报吨数，$F_t^a$ 为事先预告吨数。取产量变化 $\log(Q_t^a/Q_{t-1}^a)$ 与预告变化 $\log(F_t^a/Q_{t-1}^a)$，差额为 $\log(Q_t^a/F_t^a)$。重新按初报吨数增速的方差标准化。每种删月都对模型选择同一组日期，先形成历史变化再选择观测行，避免跨越缺月取差。

|取样条件|月数|原底表与刊载增速 D|实物 D|固定响应下放宽同期协方差的期望矩上界|
|---|---:|---:|---:|---:|
|原可核月份|16|0.058|0.121|0.167|
|新增核实后|18|0.281|0.219|0.135|
|只去掉 2023 年 5 月|17|0.183|0.236|0.136|
|只去掉 2023 年 6 月|17|0.156|0.104|0.138|

实物 18 个月对应的印刷精度区间为 0.207 至 0.231，保持已读出的实际增速分母不动，仅放宽偏差分子。将 48f 的 32,768 条 R26 路径限制到这 18 个月，163 条达到实物 D。原 16 个月相应次数为 1,994 条。两组共用历史，删去 6 月后实物 D 已低于放宽的期望矩上界。这个结果依赖价格反转期。现有证据支持把 6 月作为复产与供给恢复的事件检查，但无法仅凭这个月份判定企业长期忽视价格。

**另一处仍保留缺口。** 2024 年 6 月的[中文预告](https://news.smm.cn/news/WBFOWCRUAMRJHH5YIBSFSKNCVLQXRPJS7LKPZJA)和[英文版](https://news.metal.com/newscontent/102797017-exclusive-smm-china-metals-production-in-may-and-forecast-for-june)按原单位换成吨分别为 648,680,000 与 648,680。两者都无法与前值 62,538 吨及增加约 4% 相符。未按猜测移动小数点，未用[事后初报](https://news.metal.com/newscontent/LRQQH52HYNXJZCKVOBA3EUB5XVV6VSBINYY2H3Q-smm-analysis-on-china-june-lithium-carbonate-output-and-july-forecast)回填预告。hicend.com.cn 旧报告链接返回 HTTP 403，未继续访问。

```powershell
python -B -X utf8 -W error -m scripts.lc_evidence.plan_units --base "$base" --original "$e/预告量核对/原件" --source "$e/当月改排" --out "$e/预告量核对/核验"
python -B -X utf8 -W error -m unittest tests.test_lc_plan_units -q
```

保留原 43d、47b、48f 的校验与历史缺失标记。重新读取原件需要本地已核实的五份 HTML。逐月表和摘要在独立进程重算后哈希相同。
