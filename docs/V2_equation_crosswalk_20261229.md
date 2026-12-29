# V2.0 技术索引　原方程组与 D 的执行规则

[816 基准复算](816_lc_dispatch_v2_reference.md) · [作者稿方程链](06_equation_chain.md) · [D 的交付规则](625_lc_dispatch.md) · [公开分层核验](validation/lc_evidence_dispatch_v2_reference_20261229.json)

本表按作者稿的 **40 个经济关系组** 排列。第一栏括号内为方程链源文件的起始行。第三栏链接到执行处或核对该关系的代码。标为“另查”的项目超出 816 本身的验收范围。原稿给出通用条件，冻结的 D 取其中的特定制度和分支，并对生产、交付及交易限制做过改写。本文记录差别，不修订原式。

- **范围**　D 指 607 的 `both / i1_near`。以下用工人、生产商、下游、金融部门称呼四类账户。$Q$ 为实产，$H$ 为生产商提前决定的排产，$C$（代码 `c`）为新订单，$W$ 为已付款待提量，$I$ 为自由库存，$S$ 为厂内实物，$f$ 为机动接货量。家庭消费用 `consumption`，期货头寸用小写 $h$。
- **定位**　[动态与末层列名](../scripts/lc_evidence/dispatch_v2_residuals.py#L21)分别为 `ROWS` 与 `LEAF`。代码数组下标从零计。状态 `x[17]` 是继承的本期排产，正控制还原值第 16 列是本期新定的下期排产，动态残差第 18 列是它的最优条件。三者与原稿仓储费式号没有对应关系。
- **证据**　[回放入口](../scripts/lc_evidence/dispatch_v2_reference.py#L64)重建两个抵押开端，调用原有经济检查、断点恢复和逐行回代。部分关系有独立代数复算，部分沿用原函数或只检查其在其他式中的结果。两版存档相符不代表对原稿全部命题做了两次独立推导。

## 基本面、投入和生产

|原组（行）|D 的执行规则与适用范围|代码定位|
|---|---|---|
|E01（43）|四个二点创新仍有 16 种等概率组合。需求改为分期兑现，状态 0 含当期部分，23、24 传递已知量和余项。原料、投资品、抵押保留各自持续性。每个保留父节点重开 16 支，对照 8 个代表。|[signal 与 transition](../scripts/lc_evidence/live_timed_verify.py#L18) · [父节点](../scripts/lc_evidence/dispatch_screen.py#L19)|
|E02（55）|需求权重用逻辑变换。共同材料成本、建设品成本、抵押系数按各自状态指数映射。工艺用矿与备料成本在这层以外核算。|[需求](../scripts/lc_evidence/dispatch_accounts.py#L81) · [材料](../scripts/lc_evidence/live_cap_book.py#L56) · [建设](../scripts/lc_evidence/live_cap_book.py#L124) · [抵押](../scripts/lc_evidence/live_quota_verify.py#L68)|
|E03（68）|下游技术保留固定要素、劳动和机动投入。原来的上期整笔订单改为当期合同实提量 `picked`，按正投入分支恢复产出。|[adapt](../scripts/lc_evidence/dispatch_model.py#L27) · [技术替换行](../scripts/lc_evidence/dispatch_accounts.py#L64)|
|E04（80）|下游边际投入价为 $P+k_f\max(f-f_*,0)$，与边际产值相等。生产商只按现货价收取机动货款。|[边际价与费用](../scripts/lc_evidence/dispatch_derivative.py#L23)|
|E05（88）|下游当期用量为机动接货加合同实提，等于厂门流出。D 没有下游独立原料库存。旧字段 `physical_delivery` 表示账面交货，不可直接充当出厂量。|[账面与实提](../scripts/lc_evidence/dispatch_accounts.py#L53) · [gate_out](../scripts/lc_evidence/dispatch_accounts.py#L92)|
|E06（98）|原单一负荷成本改为辉石、云母、盐湖三线的自营与受托费用、启用及调整费和自营两矿费用。保留材料与调产成本。另列紧急调度、偏离排产和受托比例偏离费，影子租金不重复计入资源。|[分线成本](../scripts/lc_evidence/live_cap_book.py#L87) · [费用汇总](../scripts/lc_evidence/live_cap_book.py#L116)|
|E07（108）|保留建设品投入、开工二次项和两格在建拥挤，再按本期开工与末格在建量之差计开工调整费。|[开工账](../scripts/lc_evidence/live_cap_book.py#L123) · [Starts](../scripts/lc_evidence/start_rigidity.py#L31)|
|E08（117）|上期产量传入状态 4，调产包络代入本期产量条件。生产商还决定下期排产、各线启用和自营备料。核对的是必要条件，未求出全局值函数。|[产量与启用](../scripts/lc_evidence/dispatch_local_audit.py#L104) · [排产和原料](../scripts/lc_evidence/dispatch_v2_residuals.py#L89)|
|E09（129）|正产量分支含跨期调产、排产偏差、工艺边际成本及受托项。单一产量上界改为三线各两类工位约束，加三条启用条件。六格检查非负、互补及标准化最小值。|[产量回代](../scripts/lc_evidence/dispatch_local_audit.py#L104) · [工位约束](../scripts/lc_evidence/dispatch_accounts.py#L141) · [拼列](../scripts/lc_evidence/dispatch_v2_residuals.py#L132)|

## 建设及产能价值

|原组（行）|D 的执行规则与适用范围|代码定位|
|---|---|---|
|E10（145）|取三期建设。在建两格从 $(x_7,x_8)$ 推进到 $(x_8,J)$。完工量取原第一格，不提前折旧。|[状态换位](../scripts/lc_evidence/live_timed_verify.py#L34)|
|E11（156）|取两期爬坡。首格接原第一格在建量，次格接折旧后的原首格爬坡量。|[爬坡迁移](../scripts/lc_evidence/live_timed_verify.py#L36)|
|E12（165）|成熟量接原成熟和末格爬坡之和再折旧。有效能力取当期成熟量加两格爬坡加权和，另有各工艺实际启用量。|[成熟迁移](../scripts/lc_evidence/live_timed_verify.py#L36) · [有效能力](../scripts/lc_evidence/dispatch_v2_residuals.py#L66)|
|E13（178）|原单线负荷加总量上限租金改为有效能力对分线启用及调整费的边际节约。自营和受托工位的乘子另进启用条件。|[entry 与 rent](../scripts/lc_evidence/live_cap_book.py#L111)|
|E14（186）|成熟、两格爬坡价值按当期分线能力价值及折旧后的贴现后继价值递推。末格指向成熟价值。|[资本价值递推](../scripts/lc_evidence/dispatch_v2_residuals.py#L66)|
|E15（199）|两格建设价值都扣本期开工带来的拥挤成本。第一格接爬坡，第二格接第一格并含开工调整包络。|[队列](../scripts/lc_evidence/dispatch_v2_residuals.py#L79) · [调整项符号](../scripts/lc_evidence/start_rigidity.py#L49)|
|E16（212）|正开工分支把含调整费的边际成本与生产商贴现的末格建设价值相等。未覆盖零开工角点，原稿的跨多期展开式也未另作求解行。|[investment](../scripts/lc_evidence/dispatch_v2_residuals.py#L66) · [正值与余量](../scripts/lc_evidence/live_cap_book.py#L158)|

## 库存、交付和期货

记 $a=0.99$ 为存续率，$\ell=e=0.25$ 分别为第二批比例、预制比例，$r=0.09375$ 为待提系数。相同数值不表示相同经济含义。由[两批账](../scripts/lc_evidence/dispatch_accounts.py#L19)和[迁移账](../scripts/lc_evidence/dispatch_v2_state.py#L29)可直接核对

$$
L_t=(1-\ell)C_{t-1}+\ell C_{t-2},\qquad
W_t=rC_{t-1},\qquad
D^{\rm pick}_t=L_t-W_t+aW_{t-1},\qquad
S_t=I_t+eL_{t+1}/a+W_t.
$$

这里 $L_t$ 表示合同到期量，与原稿建设时长的记号分开。期末预制量 $eL_{t+1}/a$ 含客户与生产商两类，实物按一份计。受托生产已包含在总产量内。

|原组（行）|D 的执行规则与适用范围|代码定位|
|---|---|---|
|E17（237）|条件均价与风险溢价由同一后继核导出。另查 710 的 $E_t P'-F$ 分解。816 核估值及投影，未单独认证原式的条件价格方差。|[710 的 risk](../scripts/lc_evidence/dispatch_settlement_risk.py#L26) · [816 的贴现矩](../scripts/lc_evidence/dispatch_v2_residuals.py#L89)|
|E18（247）|线性及二次仓储费作用于自由货，再计自由库存调整费。预制保管和已付待提保管分账。没有独立估计的便利收益项。|[仓储及调整](../scripts/lc_evidence/live_cap_book.py#L127) · [待提费](../scripts/lc_evidence/dispatch_v2_state.py#L55)|
|E19（256）|生产商按机动现售、当期点价和预制发票入账，承担相应成本。取走旧待提货不另收一次货款。旧期货结算进入财富。|[发票与收入](../scripts/lc_evidence/dispatch_v2_state.py#L50) · [结算账](../scripts/lc_evidence/live_quota_verify.py#L49)|
|E20（266）|新签 $C_t$ 仍相对 $C_{t-1}$ 计调整成本，订单跨两期到期。预制部分、余下点价部分与实提分别计时。生产商的 $H$ 由另一个条件决定。|[订单和价格](../scripts/lc_evidence/dispatch_derivative.py#L23) · [排产](../scripts/lc_evidence/dispatch_v2_residuals.py#L89)|
|E21（274）|实算要求金融部门抵押余量严格为正，另核继承财富。核对抵押创新的两种符号，未求抵押绑定时的乘子。持仓触限与抵押绑定须分开。|[抵押账](../scripts/lc_evidence/live_quota_verify.py#L68) · [正值门槛](../scripts/lc_evidence/dispatch_screen.py#L113)|
|E22（283）|三方同限额。以各方消费核得估值，再把候选头寸投影到限额与净零约束，核报价及两个独立头寸。触限时裸贴现收益可非零。|[pricing 与 intervals](../scripts/lc_evidence/live_quota_verify.py#L18) · [投影回代](../scripts/lc_evidence/dispatch_v2_residuals.py#L129)|
|E23（304）|原单批采购条件改为新订单和到期队列影子价两式。下游贴现核作用于未来实提边际产值、点价及调整项，另计预制价格与待提成本。|[执行式](../scripts/lc_evidence/dispatch_model.py#L65) · [按两种扰动回算](../scripts/lc_evidence/dispatch_derivative.py#L52)|
|E24（315）|自由库存与边际持货成本互补。梯度含当期和下期库存调整、紧急调度节约、存续后的贴现现货收入。厂库为正不足以推断内点。|[carry](../scripts/lc_evidence/live_opening_verify.py#L78) · [互补](../scripts/lc_evidence/live_floor_verify.py#L32)|
|E25（330）|厂门守恒为 $Q_t+aS_{t-1}=f_t+D^{\rm pick}_t+S_t$。另核未履约量、损耗、预制和待提，期货不入物量账。|[gate_balance 与 order_balance](../scripts/lc_evidence/dispatch_accounts.py#L93)|
|E26（338）|按上期头寸乘本期现货减原报价的差额结算。金融部门头寸由净零恢复，工人不交易期货。评分日的新次月合约报价只用于下一次模型结算。|[继承与支付](../scripts/lc_evidence/dispatch_screen.py#L27) · [另查实际交割口径](739_lc_dispatch_delivery_terminal.md)|
|E27（347）|令 $v_i=E[M_iP']/E[M_i]$。每一方分别满足 $E[P']-F=-\operatorname{Cov}(M_i,P')/E[M_i]+v_i-F$。限仓时须保留估值差 $v_i-F$。另查 710，三方结果不加总。|[估值分解](../scripts/lc_evidence/dispatch_settlement_risk.py#L69) · [710](710_lc_dispatch_pricing.md)|
|E28（360）|自由库存内点时，贴现现货项可用债价乘期价加生产商的 $E[M_I(P'-F)]$ 改写，仍须保留存续率、调度和库存调整项。原稿简式只适用于相应附加项消失时。|[e24_wedge 代数核对](../scripts/lc_evidence/live_opening_verify.py#L107)|

## 状态、观测与均衡

|原组（行）|D 的执行规则与适用范围|代码定位|
|---|---|---|
|E29（371）|原稿示例为 18 维。D 用 27 维，增加排产、到期量、三线启用、两格需求消息和两矿余料。两批订单由上次签单及到期量反推。上期现货需另存以算增速。|[27 列转移](../scripts/lc_evidence/live_timed_verify.py#L28) · [逐边恢复](../scripts/lc_evidence/dispatch_v2_state.py#L75)|
|E30（395）|四次动态转移后采用给定末层闭合。每个动态节点沿实际后继回代。中断后恢复与从根回放一致，只说明这一有限树可复现，等长滚动固定点未获验证。|[逐层回代](../scripts/lc_evidence/dispatch_v2_residuals.py#L157) · [断点](../scripts/lc_evidence/dispatch_v2_state.py#L101)|
|E31（408）|另查原评分的实价、产量、厂库对数变化和当期 $\log(F/P)$。开端条件使用公告及历史信号，公告时间和实际可见时间分别核对。816 未估计观测误差分布。|[原评分与披露时点](../scripts/lc_evidence/dispatch_forecast_inputs.py#L91) · [开端依赖](778_lc_dispatch_opening_rows.md)|
|E32（420）|四类消费共享贴现参数，风险厌恶按主体取值。按每个后继的消费比形成随机贴现因子，期望另含分支概率。只核有限期边际条件。|[四方贴现](../scripts/lc_evidence/dispatch_v2_residuals.py#L89) · [16 支定价](../scripts/lc_evidence/live_quota_verify.py#L18)|
|E33（436）|四方预算含旧债、期货结算、分批发票和真实费用。下游预算追加待提保管与超额机动接货费。由净额恢复第四方面额，再核四份预算。|[基础账](../scripts/lc_evidence/live_quota_verify.py#L49) · [D 的费用修正](../scripts/lc_evidence/dispatch_accounts.py#L113)|
|E34（458）|工人供给为静态残差。产业劳动按产量与劳动生产率恢复，下游按劳动收入份额、工资和销售额恢复需求。|[工人供给](../scripts/lc_evidence/dispatch_v2_residuals.py#L59) · [下游劳动](../scripts/lc_evidence/dispatch_model.py#L39)|
|E35（468）|四个债价梯度中，下游借款下界按互补验收。工人、生产商按松弛分支，金融部门按抵押松弛分支核等式。面额净零和清算残差另核。末层的下游消费上限另有闭合规则。|[下游债限](../scripts/lc_evidence/live_credit_verify.py#L35) · [四方与互补](../scripts/lc_evidence/dispatch_v2_residuals.py#L104) · [原余额检查](../scripts/lc_evidence/dispatch_accounts.py#L137)|
|E36（486）|非锂部门按 $p^0=w/A^0$ 和 $N^0=Y^0/A^0$ 恢复，核对相应关系。无单独利润账户。|[基础价格及劳动](../scripts/lc_evidence/dispatch_accounts.py#L96)|
|E37（494）|保留 CES 部门需求，以锂密集品销量及相对价格反推最终品产出，再恢复另一部门产量。价格指数归一为显式静态条件。|[部门需求](../scripts/lc_evidence/dispatch_model.py#L41) · [价格指数](../scripts/lc_evidence/dispatch_v2_residuals.py#L59)|
|E38（513）|工人供给等于三部门用工之和。最终资源账含分线生产、建设、两类调整、仓储与预制保管、紧急及排产等费用，并扣待提与接货费。资金转移相抵，资源账保留为冗余核对。|[费用底账](../scripts/lc_evidence/live_cap_book.py#L123) · [资源与劳动修正](../scripts/lc_evidence/dispatch_accounts.py#L62)|
|E39（528）|核偿付余量、正值和约束，末层采用工人闭合、产量和启用目标、下游消费与自由库存投影等。终端控制不再套用动态行。无限期横截条件及全域可行性未验。|[末层](../scripts/lc_evidence/dispatch_leaf.py#L45) · [两种列序](../scripts/lc_evidence/dispatch_v2_residuals.py#L21)|
|E40（544）|每个有符号开端有 585 个动态节点、4,096 个末层节点，每节点保留 32 列原始与缩放残差。六个工位互补列在两种输出中均已标准化。816 验的是有限期必要条件与复现，未证明全局最优或唯一性。|[动态与末层分流](../scripts/lc_evidence/dispatch_v2_residuals.py#L137) · [覆盖与汇总](../scripts/lc_evidence/dispatch_v2_reference.py#L186)|

## 动态残差列速查

以下列号从零计，限动态层。符号相同的列也要区分原始、缩放及投影前后的量。末层应另查 [LEAF 列表](../scripts/lc_evidence/dispatch_v2_residuals.py#L27)。

|列|提交给求解器的条件|
|---|---|
|0–2|CES 价格指数、工人供给、债券清算。|
|3–5|产量、新开工、新订单。|
|6–9|工人、生产商、下游、金融部门债券条件。第 8 列用下游借款互补。|
|10–12|期货价格投影、生产商头寸投影、下游头寸投影。|
|13–17|成熟、两格建设、两格爬坡影子价值。|
|18–20|内部排产、自由库存互补、到期队列影子价。|
|21–25|辉石、云母、盐湖启用条件，随后为辉石和云母两条自营原料结转条件。|
|26–31|先自营后受托，每组依次为辉石、云母、盐湖工位互补。|

## 使用边界

[816 登记](../references/lc_evidence_dispatch_v2_reference_20261229.json)保留求解残差上限 $10^{-8}$、新增恒等核对上限 $10^{-10}$ 和原检查各自的门槛。两档核同一批历史。公开文件只含聚合结果与指纹，无法仅从汇总恢复每个节点的控制。

[722](722_lc_dispatch_rolling.md) 的高库存续期检验中，八个后继分别过关，接回冻结父决策时两个抵押符号均失败。[782](782_lc_dispatch_inherited_price.md) 限定继承状态和后继首层决策，[805](805_lc_dispatch_roll_patch.md) 再允许报价、排产与相应债券面额移动，仍保留后继实物流和消费。这些条件排除了特定拼接，未排除两代共同调整的政策。816 的断点回放不替代上述续期检验。
