# 碳酸锂机制与观测核验

本目录只对应 `LC_DSGE_EQCHAIN_20261126` 的月度 E01–E40 体系。方程见[现行规范](../../docs/06_equation_chain.md)。以下步骤用于检查证据、重建视图和独立复算。没有更新论文、参数默认值、归档实验或实证估计状态。

## 从公开仓库打开核验页

在仓库根目录运行以下命令，使用新的输出目录。只生成 HTML 时使用 Python 标准库即可。核验页为自包含文件，可以复制到其他机器离线打开。CSV 下载按钮给出原汇总表。指向 GitHub 的来源链接需要联网。

```powershell
python -m scripts.lc_evidence.overview
python -m scripts.lc_evidence.overview --out local/console_01
```

如需 16 比 9 的投屏图，在已配置 Python Playwright 和 Chromium 的机器上运行下列可选命令。可用 `--browser` 指定 Chromium 内核可执行文件。用独立浏览器进程检查桌面、窄屏、四份下载和两张图，输出指纹。像素受本地浏览器和中文字体影响，HTML 与 CSV 另做字节校验。

```powershell
python -m scripts.lc_evidence.render_charts --html local/console_01/研究核验总览.html --out local/plots_01
```

## 证据检验

下列测试需要仓库数值环境。当前复算用 Python 3.11、NumPy、SciPy 和项目原有依赖。独立执行项目检查时保留单线程线性代数设置。若算法库或硬件改变，末位数值和指纹可能变化，应保留新输出另行对照。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONUTF8='1'
python -m unittest discover -s tests -p "test_lc_evidence*.py"
$entries = (Get-Content -Raw -Encoding UTF8 project.json | ConvertFrom-Json).research_evidence_20261216
foreach ($name in $entries.PSObject.Properties.Name) {
    python -m "scripts.lc_evidence.$name"
    if ($LASTEXITCODE) { throw "Evidence check failed $name" }
}
```

每个登记项的无参数模式核对已发布的摘要、适用恒等式与源码指纹。它不访问授权原始资料，也不会重新求解所有路径。公开表可单独核对 [69 期配对结果](../../docs/validation/lc_evidence_response_20261216.csv)、[四期分支均值](../../docs/validation/lc_evidence_branch_20261216.csv)、[方程分项](../../docs/validation/lc_evidence_account_20261216.csv) 和 [合成方向判断](../../docs/validation/lc_evidence_signs_20261216.csv)。文本指纹按 LF 规范化，本地原件使用实际字节。

## 重建依赖顺序

每步完整命令的参数名在 [项目登记](../../project.json) 的 `research_evidence_20261216` 下。每个 NEW 代表不同的新目录。HOME 指已有第一阶段数据及审计目录，不能用新空目录代替。仅在有相应授权和匹配指纹的本地副本中做原始资料复算。不要把交易和企业原表、完整模拟路径、政策系数等放进 Git。

| 工作 | 输入和先后依赖 |
| --- | --- |
| 成本、价格、产能 | `cost` 和 `capacity` 读取 HOME。`carry` 另需中债日表和已核对的期权 CSV，只读标的字段。 |
| 产业证据 | `project_case`、`anju` 的来源文件标识分别在 references 对应登记内。`investment`、`joint_input` 和 `rates` 依次核对投资、五项投入、利率。BRIDGE 为 joint_input 的输出，CHINABOND 为原始曲线目录。 |
| 库存与耗用 | `material` 用同一口径产量重构表观耗用。`joint_market` 另配对同日现货和两侧期限。只增加核验限制，不把净进口加入封闭模型。 |
| 载荷与恢复 | `python -m scripts.lc_evidence.finite_kernels --out BANK` 生成一阶载荷，再执行 `recovery` 和 `sensitivity`。成本代理映射参数是条件情景。 |
| 系统尺度 | `support` 和 `span` 需要 HOME、cost 输出和 BANK。逐观察可达范围与联合线性限制分开报告。 |
| S7 与 R7C | S7 为先前冻结系数目录。先运行 `stress` 和 `sample`。按下方命令生成四个诊断展开、一个候选规则，再运行 `projection`。 |
| 路径与分支 | `domains` 对应 HISTORIES，`branch` 和 `account` 直接读 S7 与 CANDIDATE。`response` 读 HISTORIES，`recover_pair` 再需 BANK。 |
| 方向与发布日 | `sign_history` 生成 CONTRASTS。`signs` 读取 CONTRASTS 和 BANK。`clock` 再需 HOME、cost、carry 输出。 |

```powershell
python -m scripts.lc_evidence.chart_build --id 0 -0.16 0 --out local/CHARTS/I_m160
python -m scripts.lc_evidence.chart_build --id 0 -0.08 0 --out local/CHARTS/I_m080
python -m scripts.lc_evidence.chart_build --id 0 0.08 0 --out local/CHARTS/I_p080
python -m scripts.lc_evidence.chart_build --id 0 0.16 0 --out local/CHARTS/I_p160
python -m scripts.lc_evidence.collocate --frozen S7 --out local/CANDIDATE
python -m scripts.lc_evidence.projection --frozen S7 --stress STRESS --charts local/CHARTS --policy local/CANDIDATE --out local/NEW
```

## 读数边界

- R7C 沿用原七阶系数，调整数值近似的表示，在固定锚点只求一次共用的截距校正。四个财富中心仅用于诊断。当前和未来使用同一个冻结映射。原方程容差为 10⁻⁸，结算容差为 10⁻¹²。观测方向、配对响应、同号压力三组记录分别保留。持续同号样本仍有 E35 超差。财富的三个中性根未经全局处理。
- 四个等概率正负创新分别对应需求权重、单位非工资投入、开工资源系数和抵押要求。第 0 期为创新当期。对照路径保持其它符号一致，后续四项恢复随机。主响应取当期正创新条件均值与等权随机基准之差。0–3 期在该数值政策上按全部分支求和。条件相同的抵押分支只在验证后压缩。
- 方程分项中，令 θ = α_c/(α_s + α_c)，Z = E[MᴰP′]，D′ 为下期实际耗用。将 E04、E05 代入 E23，得到 C = θ E[D′] + θ Cov(MᴰP′, D′)/Z + (1−θ) κ_C C {E[Mᴰ(C′−C)] − (C−C₋₁)}/Z。E22 另行验证 Z = F E[Mᴰ]。这里库存均为零，D′ = Q′。响应之比接近 40% 先看 α_c 和 α_s 的设定。供给与需求两个恒等式均核对 P，禁止相加。分项用于核算，机制反事实仍须重新求解。
- 日期检验将实际的公布限制施加于合成观测，仅用于判断方向信息。成本代理的最早可用日含乐观假设。全期结果含事后信息。真实观测的逐项量级与联合限制按一阶系统检查。不能据此声称识别了历史冲击或拒绝全部模型。
- 物量测试让期初库存可在调查上限内任取。表观耗用本身由产量、贸易和库存构造。联合价格筛查假定可比一期报价不超过相邻期限收盘及结算中的最大值，并另给对称报价误差。若价格下限仍高于最有利的折现期货上限，相应月份可自由选择的持有量只能为零。两个日期口径、不同损耗与时间窗口逐一保留。实际贸易的预算和资产对手方没有进入当前封闭模型。

无参数检查通过仅说明该项登记内容可以核对，包括完整保留的失败记录。上层项目根字段中的历史计算范围、该目录的合成条件实验、真实样本估计是三件不同的事。
