# 11月26日组会汇报

中期答辩后的DSGE模型调整

## 一 中期答辩后的调整思路

上周中期答辩中，金钊老师提出模型中的随机冲击还不够清楚。本周据此重新梳理了冲击的来源和进入方程的位置，并补充家庭预算与市场清算条件。重点是说明需求、成本和融资条件变化后，企业怎样根据未来收益作出生产、投资和套保选择。

主要参考仍是组内生猪论文。原研究中的建设时滞、产能爬坡、库存和预定采购安排继续保留，未来收益的评价和期货定价则与各主体的消费、财富相联系。方程整理时保留E01至E31的对照编号，将新增的家庭、预算和一般均衡条件列为E32至E40，便于和上次汇报逐项对照。

## 二 随机冲击怎样进入方程

DSGE中的S表示随机性。主体在本期作决定时，知道当前的需求和成本，也知道未来扰动的分布，但尚不知道下一期会出现什么新冲击。将四类随机状态统一写为

$$z_{t + 1}^{k} = \rho_{k}z_{t}^{k} + \sigma_{k}\varepsilon_{t + 1}^{k},\quad\quad E_{t}\varepsilon_{t + 1}^{k} = 0.$$

其中，$z_{t}^{k}$是当前已知的状态，$\varepsilon_{t + 1}^{k}$是下一期的新消息，$\rho_{k}$表示冲击的持续程度，$\sigma_{k}$表示创新的幅度。基准设定中，$\left| \rho_{k} \right| < 1$，四类创新相互独立，各以相同概率取$- 1$或$1$。例如，当前经营成本偏高这一状态可以延续到下期，同时下期仍可能出现新的成本变化。

组内生猪论文将扰动放入成本、供给和价格传导环节。Gouel和Legrand（2025）也根据生产决策的时点区分已知信息与未来创新，并将随机需求、生产和库存放在同一市场中分析[1]。结合碳酸锂研究，本次明确以下四类冲击。

| 冲击 | 进入方程的位置 | 影响的选择 |
|---|---|---|
| 终端组合权重 | 最终产品组合中的需求权重 | 下游产品需求和材料投入 |
| 经营成本 | 当期生产成本 | 本期排产与供给 |
| 开工成本 | 新项目建设支出 | 新开工及后续产能 |
| 抵押要求 | 金融主体的头寸约束 | 抵押资产与风险承担 |

需求冲击作用于最终产品组合的权重$\omega_{t}$，写为

$$\omega_{t} = \frac{\exp\left( \operatorname{logit}\overline{\omega} + z_{t}^{\omega} \right)}{1 + \exp\left( \operatorname{logit}\overline{\omega} + z_{t}^{\omega} \right)}.$$

其中，$\operatorname{logit}\overline{\omega} = \log\left\lbrack \overline{\omega}/\left( 1 - \overline{\omega} \right) \right\rbrack$。这一写法使权重保持在0和1之间。碳酸锂密集型产品的权重变化，会通过下游生产影响碳酸锂投入需求。经营成本$m_{t}$、开工成本$p_{t}^{J}$和抵押要求$\kappa_{t}$采用指数形式，保证取值为正：

$$m_{t} = \overline{m}e^{z_{t}^{m}},\quad\quad p_{t}^{J} = {\overline{p}}^{J}e^{z_{t}^{J}},\quad\quad\kappa_{t} = \overline{\kappa}e^{z_{t}^{\kappa}}.$$

经营成本通过$m_{t}Q_{t}$进入生产支出，开工成本通过$p_{t}^{J}J_{t}$进入建设支出。前者影响本期排产，后者影响新项目，项目经过建设和爬坡后才形成供给。抵押要求则通过资金占用影响金融主体能够承担的期货头寸，具体条件放在后面的期货决策中说明。

## 三 跨期决策和市场清算的调整

### 1 补充所有者预算和随机贴现因子

模型区分工资家庭$W$、产业所有者$I$、下游所有者$D$和金融风险交易者$F$。工资和企业经营收支进入各自预算；期货盈亏结转到持有者的消费和财富。Kekre和Lenel（2022）将不同家庭的资产选择、预算和风险承担联系起来[3]，为这里补充所有者账户提供了参考。

以产业所有者为例，将生产、投资、库存和资产选择放进同一预算：

$$\begin{gathered}
c_{t}^{I} + q_{t}b_{t + 1}^{I} + w_{t}N_{t}^{I} + \mathcal{C}_{t}^{Q} + \mathcal{C}_{t}^{J} + g\left( I_{t} \right) \\
 = P_{t}\left( Q_{t} + \alpha_{I}I_{t - 1} - I_{t} \right) + b_{t}^{I} + \Xi_{t}^{I}.
\end{gathered}$$

左边依次是消费、新购债券、工资、生产成本、建设成本和库存持有成本；右边是现货销售收入、到期债券和上期头寸在本期的结算收入。$q_{t}$为一期安全债券价格，$\alpha_{I}$为库存留存率。小写$c$表示最终消费，大写$C$仍表示提前一期的采购安排，$\mathcal{C}^{Q}$和$\mathcal{C}^{J}$表示相应成本。

各类所有者最大化跨期期望效用。采用常相对风险厌恶效用后，未来收益的随机贴现因子为

$$M_{t,t + 1}^{j} = \beta_{j}\left( \frac{c_{t + 1}^{j}}{c_{t}^{j}} \right)^{- \gamma_{j}}.$$

$\beta_{j}$是时间折现因子，$\gamma_{j}$是风险厌恶系数。未来消费较低时，同样一笔收入具有更高的边际价值，因此价格风险会通过所有者的消费影响投资和套保选择。成熟产能的影子价值相应改写为

$$W_{t}^{M} = v_{t}^{K} + (1 - \delta)E_{t}\left\lbrack M_{t,t + 1}^{I}W_{t + 1}^{M} \right\rbrack.$$

$v_{t}^{K}$是有效产能在当期带来的边际价值，$\delta$为折旧率。建设和爬坡的时点沿用原模型，未来价值与贴现因子一同进入条件期望。

### 2 调整期货持仓和定价条件

以月度一期到期净结算合约表示期货。上期头寸在本期产生的结算收入为$\Xi_{t}^{j} = h_{t - 1}^{j}\left( P_{t} - F_{t - 1} \right)$，计入各主体预算。产业和下游所有者在头寸内点时满足

$$E_{t}\left\lbrack M_{t,t + 1}^{j}\left( P_{t + 1} - F_{t} \right) \right\rbrack = 0,\quad\quad j = I,D.$$

这表示主体选择头寸时，要把未来期货收益与自身的消费风险一起考虑。金融主体还需持有抵押资产，本次将其资金占用约束写为

$$q_{t}b_{t + 1}^{F} \geq \kappa_{t}P_{t}\left| h_{t}^{F} \right|.$$

$b_{t + 1}^{F}$是金融主体持有的下一期到期债权，$h_{t}^{F}$为期货头寸。$\kappa_{t}$提高时，同样规模的头寸需要更多抵押资产。参照Azinovic等（2022）将抵押约束与资产最优条件结合的处理[4]，为这一约束引入影子价格$\lambda_{t}^{F} \geq 0$。它按当期边际消费效用归一化，在约束松弛时等于零。非零持仓时，金融主体的期货条件为

$$E_{t}\left\lbrack M_{t,t + 1}^{F}\left( P_{t + 1} - F_{t} \right) \right\rbrack = \lambda_{t}^{F}\kappa_{t}P_{t}\operatorname{sgn}\left( h_{t}^{F} \right).$$

三类主体的头寸满足$h_{t}^{I} + h_{t}^{D} + h_{t}^{F} = 0$。期货价格由这些持仓条件与市场清算共同决定，原来的均值—方差定价式相应替换。结算使各主体的财富发生变化，进而影响下一期的消费和风险承担。

### 3 补充库存条件和总资源约束

库存决策比较当前持有成本与未来折现收益。参照Gouel、Ma和Stachurski（2024）的随机储存模型[2]，将未来现货价格和贴现因子放在同一条件期望中：

$$0 \leq I_{t}\perp P_{t} + g'\left( I_{t} \right) - \alpha_{I}E_{t}\left\lbrack M_{t,t + 1}^{I}P_{t + 1} \right\rbrack \geq 0.$$

这里的$\perp$表示互补关系：库存为正时，当前持有成本等于未来折现收益；库存为零时，保留相应不等式。库存为正且产业借款约束松弛时，结合债券和期货条件，可以得到$P_{t} + g'\left( I_{t} \right) = \alpha_{I}q_{t}F_{t}$，保留现货价格、库存成本与期货价格之间的联系。

将四类主体的预算相加，再结合市场清算，得到总资源约束：

$$Y_{t} = \sum_{j \in \{ W,I,D,F\}}^{}c_{t}^{j} + \mathcal{C}_{t}^{Q} + \mathcal{C}_{t}^{J} + g\left( I_{t} \right) + \mathcal{A}\left( C_{t},C_{t - 1} \right).$$

$Y_{t}$是最终产品总量，$\mathcal{A}$为采购调整成本。最终产出用于消费、生产、建设、库存持有和采购调整；主体之间的工资、中间品支付及金融结算在加总时相互抵消。由此，原来的现货和期货市场与家庭、劳动和债券市场联系起来。

## 参考文献

[1] Gouel, C., & Legrand, N. (2025). The role of storage in commodity markets: Indirect inference based on grain data. *Quantitative Economics*, 16(2), 705–747. DOI: 10.3982/QE2329。[公开作者稿下载](https://www.sfer.asso.fr/source/jrss2023/articles/C11_7_Gouel_Legrand_The%20Role%20of%20Storage%20in%20Commodity%20Markets.pdf)（2023年5月22日稿）。

[2] Gouel, C., Ma, Q., & Stachurski, J. (2024). Interest rate dynamics and commodity prices. *Journal of Economic Theory*, 222, 105915. DOI: 10.1016/j.jet.2024.105915。[公开作者稿下载](https://johnstachurski.net/pdfs/cp_jet.pdf)（2024年9月7日稿）。

[3] Kekre, R., & Lenel, M. (2022). Monetary Policy, Redistribution, and Risk Premia. *Econometrica*, 90(5), 2249–2282. DOI: 10.3982/ECTA18014。[全文下载](https://knowledge.uchicago.edu/records/g64w1-az248/files/Monetary-Policy-Redistribution-and-Risk-Premia.pdf?download=1)（正式发表版）。

[4] Azinovic, M., Gaegauf, L., & Scheidegger, S. (2022). Deep Equilibrium Nets. *International Economic Review*, 63(4), 1471–1525. DOI: 10.1111/iere.12575。[全文下载](https://raw.githubusercontent.com/sischei/cemracs2026_DEQN/main/lectures/lecture_1/readings/Azinovic_Gaegauf_Scheidegger_2022_DEQN.pdf)（作者课程仓库提供的正式发表版）。
