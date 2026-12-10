#!/usr/bin/env python3
"""Replay the current 69-month core against the supplied workbooks, read-only.

The workbook paths are explicit local inputs; raw vendor data is not published.
The replay reads daily price observations, not the workbook's monthly summaries.
It never modifies a workbook or the existing core panel.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import openpyxl


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASHES = {
    'smm': 'bba3670d63e55cc89c5980f47d8ffcfcffc61c01d487b6165debf9ad86b37dad',
    'battery_new': 'e00614c96c88d3426ffe89fe75de60124d3efcec8430de06ed8d011a62c7aff9',
    'battery_old': 'e5a5f9770721e2ac32c3fbbc1ed0e7847323dbc9d7f8ef2469db8e960785c325',
}
PRICE_SHEET = 'SMM钴锂新能源价格'
OUTPUT_SHEET = 'SMM月度新能源金属材料产量'
BATTERY_SHEET = '全球&中国动力电池行业装机规模-月度'
OUTPUT_COLUMNS = {
    'lc_output_industrial_grade_t': ('C', '工业级碳酸锂（吨）'),
    'lc_output_battery_grade_t': ('D', '电池级碳酸锂'),
    'lc_output_brine_t': ('E', '盐湖碳酸锂'),
    'lc_output_lepidolite_t': ('F', '锂云母碳酸锂'),
    'lc_output_spodumene_t': ('G', '锂辉石碳酸锂'),
    'lc_output_total_t': ('H', '碳酸锂 （吨）'),
}
BATTERY_BLOCKS = {
    'battery_install_gwh': (14, 15, 25, '中国（GWh）'),
    'battery_install_ncm_gwh': (27, 28, 38, '其中：三元（GWh）'),
    'battery_install_lfp_gwh': (40, 41, 51, '其中：铁锂（GWh）'),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observation_date(value):
    if isinstance(value, (date, datetime)):
        return value
    # Two valid historical quote dates are text. Summary captions are not dates.
    if isinstance(value, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        return date.fromisoformat(value)
    return None


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def compare(core, field, replay, *, integer=False):
    missing = sorted(set(core) - set(replay))
    differences = {m: float(core[m][field]) - replay[m] for m in core if m in replay}
    mismatches = []
    for month, difference in differences.items():
        original = float(core[month][field])
        equal = original == replay[month] if integer else f'{original:.6f}' == f'{replay[month]:.6f}'
        if not equal:
            mismatches.append({'month': month, 'difference': difference})
    return {
        'field': field, 'compared_months': len(differences),
        'missing_months': missing, 'mismatches': mismatches,
        'maximum_absolute_difference_before_csv_rounding': max(map(abs, differences.values()), default=None),
        'comparison': 'Exact numeric equality' if integer else 'Equality after the existing CSV six-decimal presentation',
        'passed': not missing and not mismatches,
    }


def load_source(path, role):
    actual = digest(path)
    if actual != EXPECTED_HASHES[role]:
        raise ValueError(f'{role} workbook hash differs from the reviewed source version')
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=False)
    return workbook, {'file_name': path.name, 'sha256': actual, 'source_role': role}


def read_prices(workbook, core):
    sheet = workbook[PRICE_SHEET]
    labels = {'C3': '碳酸锂（99.5%电池级/国产,元/吨）',
              'F3': '锂辉石精矿（6%,CIF中国,美元/吨）'}
    for cell, label in labels.items():
        if sheet[cell].value != label:
            raise ValueError(f'Price definition changed at {cell}')
    observations = {'lc_spot_cny_t': defaultdict(list), 'sc6_cif_usd_t': defaultdict(list)}
    seen_dates = set()
    text_dates = []
    for row in sheet.iter_rows(min_row=4):
        day = observation_date(row[1].value)
        if day is None or day.strftime('%Y-%m') not in core:
            continue
        key = day.strftime('%Y-%m-%d')
        if key in seen_dates:
            raise ValueError(f'Duplicate price date: {key}')
        seen_dates.add(key)
        if isinstance(row[1].value, str):
            text_dates.append({'cell': row[1].coordinate, 'value': row[1].value})
        month = day.strftime('%Y-%m')
        for field, index in (('lc_spot_cny_t', 2), ('sc6_cif_usd_t', 5)):
            value = row[index].value
            if not number(value) or value <= 0:
                raise ValueError(f'Invalid daily quote at {row[index].coordinate}')
            observations[field][month].append(float(value))
    checks = []
    for field, count_field in (('lc_spot_cny_t', 'lc_spot_quote_days'),
                               ('sc6_cif_usd_t', 'sc6_quote_days')):
        values = observations[field]
        means = {m: math.fsum(v) / len(v) for m, v in values.items()}
        counts = {m: len(v) for m, v in values.items()}
        result = compare(core, field, means)
        result['source_daily_observations_in_target_period'] = sum(counts.values())
        checks.extend([result, compare(core, count_field, counts, integer=True)])
    return checks, {
        'sheet': PRICE_SHEET, 'source_label_cell': 'D1', 'source_label': sheet['D1'].value,
        'date_column': 'B', 'header_row_excel': 3, 'daily_data_first_row_excel': 4,
        'columns': labels, 'iso_text_dates_in_target_sample': text_dates,
        'aggregation': 'Natural-month simple arithmetic mean of every valid original daily quote; count separately per series; no interpolation or carry-forward',
        'summary_rows_used': False, 'target_daily_dates': len(seen_dates),
        'formula_cells_used': 0,
    }


def read_output(workbook, core):
    sheet = workbook[OUTPUT_SHEET]
    for _, (column, label) in OUTPUT_COLUMNS.items():
        if sheet[f'{column}4'].value != label or sheet[f'{column}3'].value != '实物吨':
            raise ValueError(f'Production label or physical-tonne unit changed at {column}')
    series = {field: {} for field in OUTPUT_COLUMNS}
    for row in sheet.iter_rows(min_row=8):
        day = observation_date(row[1].value)
        if day is None:
            continue
        month = day.strftime('%Y-%m')
        for field, (column, _) in OUTPUT_COLUMNS.items():
            value = row[openpyxl.utils.column_index_from_string(column) - 1].value
            if not number(value):
                if month in core:
                    raise ValueError(f'Missing/non-numeric production: {field}, {month}')
                continue
            if month in series[field]:
                raise ValueError(f'Duplicate production month: {month}')
            series[field][month] = float(value)
    checks = [compare(core, field, values, integer=True) for field, values in series.items()]
    grade_gaps = []
    route_gaps = []
    for month in core:
        total = series['lc_output_total_t'][month]
        grade_gap = total - series['lc_output_battery_grade_t'][month] - series['lc_output_industrial_grade_t'][month]
        if grade_gap:
            grade_gaps.append({'month': month, 'total_minus_grade_sum_t': grade_gap})
        route_gaps.append(total - sum(series[field][month] for field in
                         ('lc_output_brine_t', 'lc_output_lepidolite_t', 'lc_output_spodumene_t')))
    return checks, {
        'sheet': OUTPUT_SHEET, 'source_label_cell': 'D1', 'source_label': sheet['D1'].value,
        'unit_row_excel': 3, 'header_row_excel': 4, 'data_first_row_excel': 8,
        'date_column': 'B', 'columns': {field: {'column': col, 'label': label} for field, (col, label) in OUTPUT_COLUMNS.items()},
        'source_period': [min(series['lc_output_total_t']), max(series['lc_output_total_t'])],
        'source_months': len(series['lc_output_total_t']), 'aggregation': 'Original monthly physical flow; no monthly averaging and no YTD differencing',
        'formula_cells_used': 0,
        'grade_sum_differences_retained': grade_gaps,
        'route_sum_difference': {'positive_months': sum(x > 0 for x in route_gaps),
                                 'zero_months': sum(x == 0 for x in route_gaps),
                                 'negative_months': sum(x < 0 for x in route_gaps),
                                 'minimum_t': min(route_gaps), 'maximum_t': max(route_gaps)},
        'interpretation': 'Grade and process route are different classifications. The three route columns do not exhaust the published total in every month. The residual is not automatically assigned to recycling or any other route. Four one-tonne grade/total differences already exist in the source and were retained.',
    }


def read_battery(workbook, core, role):
    sheet = workbook[BATTERY_SHEET]
    if sheet['B53'].value != '数据来源：动力电池联盟':
        raise ValueError('Battery source label changed')
    series = {}
    checks = []
    for field, (header, lo, hi, label) in BATTERY_BLOCKS.items():
        if sheet[f'B{header}'].value != label:
            raise ValueError(f'Battery section changed: {field}')
        for month in range(1, 13):
            if sheet.cell(header, month + 2).value != f'{month}月':
                raise ValueError('Battery month labels changed')
        values = {}
        for row in sheet.iter_rows(min_row=lo, max_row=hi):
            year = row[1].value
            if not number(year) or not 2000 <= year <= 2100 or year != int(year):
                continue
            for month, cell in enumerate(row[2:14], 1):
                key = f'{int(year):04d}-{month:02d}'
                if cell.value is None:
                    continue
                if not number(cell.value):
                    raise ValueError(f'Non-numeric battery observation: {cell.coordinate}')
                if key in values:
                    raise ValueError(f'Duplicate battery period: {key}')
                values[key] = float(cell.value)
        result = compare(core, field, values)
        result['workbook_role'] = role
        checks.append(result)
        series[field] = values
    coverage = {field: {'start': min(values), 'end': max(values), 'months': len(values)}
                for field, values in series.items()}
    return checks, {
        'sheet': BATTERY_SHEET, 'source_label_cell': 'B53', 'source_label': sheet['B53'].value,
        'section_header_cells': {field: f'B{block[0]}' for field, block in BATTERY_BLOCKS.items()},
        'year_column': 'B', 'month_columns': 'C:N', 'annual_total_column_excluded': 'O',
        'coverage': coverage, 'formula_cells_used_in_core_sample': 0,
        'interpretation': 'Chinese domestic monthly power-battery installation, GWh; distinct from battery production, lithium consumption and the SNE global section in the same sheet.',
    }, series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smm', type=Path, required=True)
    parser.add_argument('--battery-new', type=Path, required=True)
    parser.add_argument('--battery-old', type=Path, required=True)
    parser.add_argument('--core', type=Path, default=ROOT / 'data/recovered/core_monthly_panel_2020-01_2025-09.csv')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.core.open(encoding='utf-8-sig')))
    core = {r['month']: r for r in rows}
    expected_months = [f'{2020 + i // 12:04d}-{i % 12 + 1:02d}' for i in range(69)]
    if list(core) != expected_months or len(rows) != 69:
        raise ValueError('The target is not the reviewed unique 69-month chronological panel')
    source_records, workbooks = {}, {}
    for role in EXPECTED_HASHES:
        workbooks[role], source_records[role] = load_source(getattr(args, role), role)
    checks, price_meta = read_prices(workbooks['smm'], core)
    output_checks, output_meta = read_output(workbooks['smm'], core)
    checks.extend(output_checks)
    batteries = {}
    battery_meta = {}
    for role in ('battery_new', 'battery_old'):
        battery_checks, battery_meta[role], batteries[role] = read_battery(workbooks[role], core, role)
        checks.extend(battery_checks)
    vintage = {}
    for field in BATTERY_BLOCKS:
        common = sorted(set(batteries['battery_new'][field]) & set(batteries['battery_old'][field]))
        maximum = max(abs(batteries['battery_new'][field][m] - batteries['battery_old'][field][m]) for m in common)
        vintage[field] = {'common_start': common[0], 'common_end': common[-1], 'common_months': len(common),
                          'maximum_absolute_difference': maximum, 'equal_within_1e_12_GWh': maximum < 1e-12}
    all_passed = all(c['passed'] for c in checks) and all(c['equal_within_1e_12_GWh'] for c in vintage.values())
    report = {
        'model_id': 'LC_DSGE_EQCHAIN_20261126', 'checked_on': '2026-12-10',
        'status': 'VERIFIED_AGAINST_ALL_THREE_ORIGINAL_WORKBOOKS' if all_passed else 'DISCREPANCY_REQUIRES_REVIEW',
        'passed': all_passed, 'core_file': 'data/recovered/core_monthly_panel_2020-01_2025-09.csv',
        'core_sha256': digest(args.core), 'core_months': 69, 'core_column_count_including_month': len(rows[0]),
        'verified_non_fx_columns': sorted({c['field'] for c in checks}),
        'verified_distinct_core_cells': 69 * len({c['field'] for c in checks}),
        'sources': source_records, 'daily_prices': price_meta, 'production': output_meta,
        'battery_workbooks': battery_meta, 'battery_common_vintage_comparison': vintage,
        'column_checks': checks,
        'replay_script': 'scripts/verify_core_workbooks.py', 'replay_script_sha256': digest(__file__),
        'limits': [
            'This verifies extraction from the user-supplied workbooks, not the vendors original collection process or historical revisions.',
            'Original workbooks were opened read-only; no source values, formulas, core values or archive files were modified.',
            'The current panel has 15 columns including month, not the 14 stated in an earlier recovery note.',
            'Nominal battery-grade spot and all-grade LC production have different product scopes; a structural price/quantity observation map must retain this distinction.',
            'The full supplied battery workbooks have later months, but the shared core ends in September 2025 because the SMM monthly production source ends there.',
            'The source grade-sum discrepancies are retained, not forcibly reconciled. Route totals are not a second sum to add to grade totals.',
            'The FRED column is verified separately in references/fred_verification_20261210.json. This audit does not equate FRED exchange rates to CFETS central parity.',
            'Workbook extraction validation does not identify DSGE parameters, structural shocks or the household/financial observation equations.',
        ],
    }
    for workbook in workbooks.values():
        workbook.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'passed': all_passed,
                      'verified_distinct_core_cells': report['verified_distinct_core_cells'],
                      'output': str(args.out)}, ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
