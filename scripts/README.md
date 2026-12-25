# 复算与验证

[项目首页](../README.md) · [研究目录](../docs/README.md) · [检查清单](../project.json) · [数据来源](../data/README.md)

下列命令在仓库根目录运行，使用 Python 3.11。建议在独立虚拟环境安装依赖。先按研究问题找到编号文档，核对样本、政策版本和检查范围，再选择相应命令。

## 只使用仓库内的文件

### 查目录、证据和归档

```bash
python -m pip install -r requirements.txt
python scripts/research_index.py
python scripts/check_repository.py
```

第一项检查比对[研究目录](../docs/README.md)与 `project.json` 中的编号文档。第二项核对方程登记、已有数值证据、汇报指纹、文档链接和冻结归档。它会检查早期投影被拒绝的记录是否保留。

### 复算基准模型

```bash
python scripts/validate_equation_chain.py
python scripts/validate_shocks.py
python scripts/validate_baseline.py
python scripts/solve_stochastic.py
```

依次检查确定性锚、冲击定义、稳态与主体核算，最后求选定约束分支的局部一阶解。对照[原始条件与计算范围](../docs/09_stochastic_computation.md)、[模型实现](../model/dsge/README.md)和[局部解文件](../results/local_stochastic/)。以上命令不带写入报告或重训参数。

### 验证市场与机制实验

```bash
python -m pip install -r requirements.txt -r requirements-data.txt -r requirements-report.txt
python -B -X utf8 -m unittest tests.test_lc_market_overlap tests.test_lc_candidate_paths -v
python -B -X utf8 -m unittest tests.test_lc_sc_denominator tests.test_lc_sc_growth -v
python -B -X utf8 -m unittest discover -s tests -q
```

前两组可按问题单独运行。最后一行运行整个 `tests/` 目录，包含前面各组。部分实验会反复核对上游文件指纹，运行时间较长。

| 研究问题 | 计算 | 已存结果 | 独立检查 |
| --- | --- | --- | --- |
| [四项相关能否共同匹配](../docs/271_lc_market_overlap.md) | [市场窗口](lc_evidence/market_overlap.py) | [联合检验](../docs/validation/lc_evidence_market_overlap_20261225.json) | [分离条件](../tests/test_lc_market_overlap.py) |
| [扩大训练范围后能否持续运行](../docs/287_lc_candidate_paths.md) | [模拟路径](lc_evidence/candidate_paths.py) | [九次运行](../docs/validation/lc_evidence_candidate_paths_20261225.json) | [长期路径](../tests/test_lc_candidate_paths.py) |
| [能否从总产能推断锂辉石规模](../docs/292_lc_sc_denominator.md) | [区间推算](lc_evidence/sc_denominator.py) | [产能区间](../docs/validation/lc_evidence_sc_denominator_20261225.json) | [约束与误差](../tests/test_lc_sc_denominator.py) |
| [改用日均产量后结论是否变化](../docs/295_lc_sc_growth.md) | [月度分解](lc_evidence/sc_growth.py) | [价量关系](../docs/validation/lc_evidence_sc_growth_20261225.json) | [日历效应](../tests/test_lc_sc_growth.py) |

## 需要授权原件的复算

公开测试能检验计算逻辑、已发布汇总和版本对应关系。重建供应商工作簿、重放逐月政策及核对图表原件，需要相应章节指定的本地文件。各节的 `--local` 参数不同，输入按原版本配对，输出使用新目录。

- [月度面板与成本](../docs/23_data_integration_progress_20261210.md)使用[数据依赖](../requirements-data.txt)。[第一阶段脚本](lc_phase1/)另有[依赖说明](lc_phase1/requirements.txt)。
- [后期实验](lc_evidence/)的本地 PDF 与表格核对可用 `python -m pip install -r requirements-evidence.txt` 安装[扩展依赖](../requirements-evidence.txt)。部分章节还调用系统程序 `pdftotext`。例如[第 292 节](../docs/292_lc_sc_denominator.md)需要原始报告、上游材料及图形坐标复核。
- [机制与观测核验页](lc_evidence/README.md)记录了较早批次的展示和复算方法。按各节列出的版本读取后续验证记录。

## 维护研究目录

新增编号文档时，先将准备纳入仓库的原文单独加入 Git 暂存区，再运行下面两条命令。同步脚本只更新研究目录的自动生成部分与 `current_documents` 数组。在 Git 工作区中，它只收录已跟踪的编号文档。

```bash
python scripts/research_index.py --write
python scripts/check_repository.py
```

[项目登记](../project.json)中，`current_progress_document` 指向最近一次模型取舍，`latest_research_document` 指向后续研究记录。两者由研究者按实际内容更新，新增编号不会自动更改模型结论。相应更新首页和变更日志，提交前用 `python scripts/research_index.py` 检查是否同步。
