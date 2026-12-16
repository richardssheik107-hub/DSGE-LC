"""Audit a local Phase 1 XLSX. The public check never infers a private Excel run."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = Path(os.environ.get('LC_PHASE1_HOME', ROOT / 'local/lc_phase1')).resolve()
SRC = Path(os.environ.get('LC_ARCHIVE', HOME / '来源原件')).resolve()
TABS = ('研究台账 单耗试算 安居物耗 投入月价 产量版本 产量负荷 毛利排产 报价关系 '
        '企业口径 联合样本 成本方程 信号分离 精度检验 核验结果 数据入口').split()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_inputs():
    from verify_release import validate, load
    from august_check import augmented, verify, ARCHIVE_SHA
    audit = validate(HOME)
    expected = load('measurement')['local_output_sha256']
    pairs = rows(HOME / '独立复算核验.csv')
    keys = {(x['目录'], x['文件']) for x in pairs}
    require(len(keys) == len(pairs) == audit['private_outputs_checked'] == 178, 'Replay keys')
    for x in pairs:
        require(x['工作副本SHA256'] == x['独立复算SHA256'] == expected[x['目录']][x['文件']]
                and x['结论'] == '一致', x['文件'])
    archive = rows(HOME / '经营成本核对/来源索引.csv')
    files = [x for x in archive if x['sha256']]
    require(len(files) == 244, 'Archive size')
    for x in files:
        short = Path(x['path']).relative_to('来源原件')
        path = (SRC / short).resolve()
        require(path.is_relative_to(SRC) and digest(path) == x['sha256'], x['key'])
    folder = HOME / '补充核验'
    brief = folder / 'SMM_202408_brief.html'
    require(digest(brief) == ARCHIVE_SHA and verify(brief)['same_as_frozen_html'], 'August HTML')
    intended = augmented().to_csv(index=False, float_format='%.15g', lineterminator='\n')
    require((folder / '35月发布核对.csv').read_text(encoding='utf-8-sig') == intended, 'August table')
    return dict(result_files=len(keys), source_files=len(files), supplemental_files=2)


def difference(a, b, label):
    if a in (None, '') or b in (None, ''):
        require(a in (None, '') and b in (None, ''), label)
        return 0.
    try:
        diff = abs(float(a) - float(b))
    except (TypeError, ValueError):
        require(a == b, label)
        return 0.
    require(math.isfinite(diff) and diff <= 1.e-7, label)
    return diff


def scenario(x):
    # Joint one-off test, separate from the USD-only example in the saved file.
    delta = 7.7299 * (100 * float(x['mean_fx']) + .1 * float(x['sc6_usd']) + 100 * .1)
    delta += 2.68 * 10 + .48 * 20
    full = delta + 2.35 * 30 + 2900 * .01 + 1414.5 * .1
    level = float(x['basket']) if x['basket'] else None
    require((level is not None) == (int(x['n_dekads']) == 3), 'Completeness mask')
    return dict(quote_count=x['quote_days'], days=x['n_dekads'], base=level,
                delta3=delta, new3=None if level is None else level + delta,
                delta_all=full, proxy=x['sc_cost'])


def verify_excel(csv_path, sha, formulas, data):
    report = json.loads(Path(str(csv_path) + '.calculated.json').read_text(encoding='utf-8-sig'))
    require(report['sha256'] == sha, 'Excel opened a different file')
    cells = {(x['sheet'], x['row'], x['column']): x['value'] for x in report['cells']}
    require(len(cells) == len(report['cells']) and cells.keys() == formulas.keys(), 'Formula inventory')
    gap = max(difference(formulas[k], v, k) for k, v in cells.items())
    trials = rows(csv_path)
    require(len(trials) == len(data) == 35, 'Scenario coverage')
    gaps = []
    for trial, x in zip(trials, data):
        require(trial['month'] == x['month'], 'Scenario date')
        for k, ref in scenario(x).items():
            gaps.append(difference(trial[k], ref, (x['month'], k)))
        require(('缺一旬' in trial['note']) == (not x['basket']), 'Missing price warning')
    return dict(excel_version=report['version'], formulas_recalculated=len(cells),
                max_abs_cache_error=gap, months_exercised=len(trials),
                max_abs_scenario_error=max(gaps), simultaneous_input_changes=7)


def check_links(book, path):
    counts = Counter()
    hits = []
    for sheet in book:
        for row in sheet:
            for cell in row:
                link = cell.hyperlink
                if not link:
                    continue
                target = link.target
                if target is None:
                    require(link.location in {"'%s'!A1" % t for t in TABS}, 'Navigation')
                    if sheet.title == TABS[0]:
                        hits.append(link.location)
                    counts['internal'] += 1
                elif target.startswith('https://'):
                    parsed = urlsplit(target)
                    require(parsed.hostname and not parsed.username, 'Web address')
                    counts['https'] += 1
                else:
                    rel = unquote(target.replace('\\', '/'))
                    require(not rel.startswith('/') and ':' not in rel, 'Non-portable local link')
                    file = (path.parent / rel).resolve()
                    require(any(file.is_relative_to(root) for root in (HOME, SRC, HERE)), 'Unexpected file')
                    require(file.is_file(), file.name)
                    counts['local'] += 1
    require(len(set(hits)) == 14, 'Dashboard links')
    require(counts == dict(internal=38, https=111, local=52), 'Link count')
    return dict(counts)


def check_charts(book):
    ranges = [('投入月价', 'JF', 6), ('产量负荷', 'EG', 8)]
    charts = book[TABS[0]]._charts
    require(len(charts) == 2, 'Dashboard chart count')
    for chart, (name, cols, start) in zip(charts, ranges):
        require(len(chart.series) == len(cols), 'Chart series')
        for series, col in zip(chart.series, cols):
            ref = series.val.numRef
            cats = series.cat.strRef
            require(ref.f == f'{name}!$' + col + '$' + str(start) + ':$' + col + '$40', 'Chart range')
            require(cats.f == f'{name}!$A$' + str(start) + ':$A$40', 'Chart categories')
            require(len(ref.numCache.pt) == len(cats.strCache.pt) == 41 - start, 'Chart length')
            for i, (point, date) in enumerate(zip(ref.numCache.pt, cats.strCache.pt), start):
                difference(point.v, book[name][col + str(i)].value, 'Chart data')
                require(date.v == book[name]['A' + str(i)].value, 'Chart date')
    return len(charts)


def verify_book(path, excel_log=None):
    from openpyxl import load_workbook
    inputs = verify_inputs()
    with ZipFile(path) as archive:
        require(archive.testzip() is None, 'Damaged XLSX package')
        require(not any('vbaProject' in f or 'externalLinks/' in f for f in archive.namelist()),
                'External workbook or macro found')
    raw = load_workbook(path, data_only=False)
    book = load_workbook(path, data_only=True)
    require(raw.sheetnames == book.sheetnames == TABS, 'Unexpected worksheet names')
    require(raw.defined_names['LC_Months'].attr_text == "'投入月价'!$A$6:$A$40", 'Month selector')
    require(len(raw['单耗试算'].data_validations.dataValidation) == 8, 'Input validations')
    formulas = {}
    for sheet in raw:
        require(sheet.print_area and sheet.sheet_state == 'visible', sheet.title)
        for row in sheet:
            for cell in row:
                data = book[sheet.title][cell.coordinate]
                require(data.data_type != 'e', (sheet.title, cell.coordinate))
                if cell.data_type == 'f':
                    require('#REF!' not in cell.value, cell.coordinate)
                    formulas[sheet.title, cell.row, cell.column] = data.value
    require(len(formulas) == 515, 'Formula cells')
    links = check_links(raw, path)
    charts = check_charts(book)
    data = rows(HOME / '经营成本核对/联合观察月表.csv')
    require(len(data) == 35, 'Monthly data')
    missing = []
    for i, x in enumerate(data, 6):
        m = x['month']
        for name, columns in [
                ('投入月价', 'month quote_days sc6_usd mean_fx sc6_cny ore_dry acid naoh basket sc_cost unmatched P n_dekads last_aux_date'),
                ('产量版本', 'month - - - - - Q_book Q_case - Q_book_diff Q_case_diff'),
                ('联合样本', 'month dlog_P dlog_Q_same dlog_U_same dlog_basket - N dI D_case contract basis_date days_to_expiry basis_yuan')]:
            for j, k in enumerate(columns.split(), 1):
                if k != '-':
                    difference(book[name].cell(i, j).value, x[k], (name, m, k))
        for col, field in [(6, 'PQUM'), (14, 'PQUMB')]:
            flag = '是' if x[field] == 'True' else '缺项'
            require(book['联合样本'].cell(i, col).value == flag, (m, field))
        if not x['basket']:
            missing.append(m)
    require(missing == ['2023-01', '2024-02', '2025-01'], 'Unexpected imputations')
    for key, value in [('H25', 66243), ('J26', 92), ('K26', -1283), ('C27', None), ('D27', -.06)]:
        difference(book['产量版本'][key].value, value, key)
    require(all(book['核验结果']['F' + str(i)].value == '未满足' for i in [37, 38, 39]), 'Missing failures')
    sha = digest(path)
    summary = dict(workbook_sha256=sha, inputs=inputs, tabs=len(TABS), formula_count=len(formulas),
                   links=links, external_web_content_rechecked=False, charts=charts,
                   dates_checked=len(data), incomplete_months=missing,
                   native_excel=verify_excel(excel_log, sha, formulas, data) if excel_log else None)
    raw.close()
    book.close()
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('--excel-log', type=Path, help='CSV generated locally by review_book.ps1 with its adjacent JSON.')
    args = p.parse_args()
    print(json.dumps(verify_book(args.path.resolve(), args.excel_log), indent=2, ensure_ascii=False))
