"""Build dated monthly observations, without altering DSGE equations or calibration.

NBS-derived data are publishable. Joined vendor/optional-source observations stay
in ignored data/processed/. Missing inputs never become zero observations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / 'data/recovered/core_monthly_panel_2020-01_2025-09.csv'
NBS = ROOT / 'data/public_downloads/nbs_monthly_price_indices.csv'
PUBLIC = ROOT / 'data/derived/nbs_monthly_chain_2020-01_2026-11.csv'
EVIDENCE = ROOT / 'docs/validation/monthly_observations_20261210.json'
PORTABILITY = ROOT / 'docs/validation/lc_phase1_monthly_portability_20261216.json'
SERIES = ('CPI', 'PPI', 'PPIRM', 'PPIRM_CHEM', 'PPIRM_CONSTRUCTION',
          'PPIRM_FARM', 'PPIRM_FERROUS', 'PPIRM_FUEL', 'PPIRM_NONFERROUS',
          'PPIRM_OTHER_INDUSTRIAL', 'PPIRM_TEXTILE', 'PPIRM_WOOD_PULP')
CORE_VALUES = ('lc_spot_cny_t', 'sc6_cif_usd_t', 'lc_output_total_t',
               'battery_install_gwh')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkout_bytes(path):
    """Reconstruct the LF blob of a tracked text file without changing the checkout."""
    raw = Path(path).read_bytes()
    if b'\r' not in raw:
        return raw
    # Only an all-CRLF checkout is equivalent. Never trim whitespace, rewrite
    # fields, strip a BOM, or normalize an optional private input.
    if raw.count(b'\r\n') != raw.count(b'\r') or raw.count(b'\n') != raw.count(b'\r'):
        raise ValueError(f'Mixed or invalid checkout line endings: {Path(path).name}')
    return raw.replace(b'\r\n', b'\n')


def tracked_sha(path):
    return hashlib.sha256(checkout_bytes(path)).hexdigest()


def check_public_evidence(base, derived):
    """Keep the Dec 10 release and the portable checker separately fingerprinted."""
    seal = json.loads(PORTABILITY.read_text(encoding='utf-8'))
    current = tracked_sha(Path(__file__))
    if current != seal['checker_sha256_lf']:
        raise ValueError('Monthly checker source fingerprint differs')
    original = checkout_bytes(EVIDENCE)
    report = json.loads(original)
    archived = (report['pipeline_source_sha256'] == seal['original_pipeline_sha256']
                and hashlib.sha256(original).hexdigest() == seal['original_report_sha256'])
    # Explicit --write-evidence runs identify the actual current writer.
    if not archived and report['pipeline_source_sha256'] != current:
        raise ValueError('Historical monthly evidence fingerprint differs')
    tracked = seal['tracked_blobs_sha256_lf']
    if report['base'] != base or any(tracked.get(k) != v for k, v in base['source_hashes'].items()):
        raise ValueError('Public monthly input fingerprints or calendar differ')
    if (checkout_bytes(PUBLIC) != derived
            or hashlib.sha256(derived).hexdigest() != tracked[PUBLIC.relative_to(ROOT).as_posix()]):
        raise ValueError('Public monthly price chain differs')


def numeric(value, label='value', *, optional=False):
    if value in ('', None) and optional:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'{label}: non-finite value')
    return number


def month_number(month):
    if not re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])', month):
        raise ValueError(f'Invalid month: {month}')
    return int(month[:4]) * 12 + int(month[5:]) - 1


def month_range(start, end):
    return [f'{n // 12:04}-{n % 12 + 1:02}'
            for n in range(month_number(start), month_number(end) + 1)]


def read_csv(path, keys):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f'{path}: empty or duplicate headers')
        if any(k not in reader.fieldnames for k in keys):
            raise ValueError(f'{path}: missing key columns {keys}')
        rows = list(reader)
    seen = set()
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'{path}: malformed CSV row')
        key = tuple(row[k] for k in keys)
        if key in seen:
            raise ValueError(f'{path}: duplicate key {key}')
        seen.add(key)
        if 'month' in row:
            month_number(row['month'])
    return rows


def csv_bytes(rows):
    if not rows:
        raise ValueError('Cannot serialize an empty panel')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: (format(value, '.12g') if isinstance(value, float)
                               else value) for key, value in row.items()})
    return stream.getvalue().encode('utf-8')


def nbs_panel(rows, as_of, *, series=SERIES, anchor='2020-01'):
    """Chain *reported MoM* rates. Anchor is normalized, not an official level.

    A missing MoM breaks the chain thereafter; it is never filled or restarted.
    Each vintage's basket identifier and the change date remain visible.
    """
    lookup = {}
    for row in rows:
        month = row['month']
        month_number(month)
        key = month, row['series'], row['measure']
        if key in lookup:
            raise ValueError(f'Duplicate NBS observation: {key}')
        if row['measure'] not in ('mom', 'yoy') or row['series'] not in series:
            raise ValueError(f'Unknown NBS observation: {key}')
        rate = numeric(row['rate_pct'], str(key))
        if rate <= -100 or abs(numeric(row['comparison_index']) - (100 + rate)) > 1e-7:
            raise ValueError(f'Invalid NBS comparison index: {key}')
        release = date.fromisoformat(row['release_date'])
        if release.isoformat()[:7] <= month:
            raise ValueError(f'NBS release precedes the end of reference month: {key}')
        if release <= as_of:
            lookup[key] = row
    months = sorted({key[0] for key in lookup})
    if not months or months[0] != anchor:
        raise ValueError('The stated chain anchor must be the first available month')
    chain = {name: 1.0 for name in series}
    previous_basket = None
    panel, missing = [], []
    for month in month_range(anchor, months[-1]):
        values = [r for (m, _, _), r in lookup.items() if m == month]
        baskets = {r['basket_base_year'] for r in values}
        if len(baskets) > 1:
            raise ValueError(f'Conflicting basket years: {month}')
        basket = next(iter(baskets), '')
        output = {'month': month, 'basket_base_year': basket,
                  'basket_changed': int(previous_basket is not None and basket != previous_basket),
                  'latest_release_date': max((r['release_date'] for r in values), default='')}
        for name in series:
            for measure in ('mom', 'yoy'):
                row = lookup.get((month, name, measure))
                output[f'{name.lower()}_{measure}_pct'] = numeric(row['rate_pct']) if row else None
                if row is None:
                    missing.append([month, name, measure])
            mom = output[f'{name.lower()}_mom_pct']
            if mom is None or chain[name] is None:
                chain[name] = None
            elif month != anchor:
                chain[name] *= 1 + mom / 100
            output[f'{name.lower()}_chain_2020_01'] = chain[name]
        panel.append(output)
        previous_basket = basket
    return panel, missing


def optional_monthly(path, kind, as_of):
    if path is None:
        return {}, {'status': 'NOT_PRESENT_IN_THIS_RUN'}
    if not Path(path).exists():
        raise FileNotFoundError(path)
    keys = ('month', 'tenor') if kind == 'bond' else ('month',)
    rows = read_csv(path, keys)
    result, excluded = {}, []
    for row in rows:
        month = row['month']
        if row.get('month_in_progress', '').lower() == 'true' or month >= as_of.isoformat()[:7]:
            excluded.append(list(row[k] for k in keys))
            continue
        last = date.fromisoformat(row['last_source_date'])
        if last.isoformat()[:7] != month or last > as_of:
            raise ValueError(f'{path}: last source date conflicts with month/as-of')
        n, available = int(row['n_source_dates']), int(row['n_numeric'])
        if n < 1 or available < 1 or available > n:
            raise ValueError(f'{path}: inconsistent date counts')
        term = row['tenor'].lower() + '_' if kind == 'bond' else ''
        if kind == 'bond' and row['tenor'] not in ('3M', '6M', '1Y'):
            raise ValueError(f'{path}: unsupported bond tenor')
        prefix = 'govt_yield_' + term if kind == 'bond' else 'cfets_cny_usd_'
        unit = '_pct_pa' if kind == 'bond' else ''
        out = result.setdefault(month, {})
        for column in ('mean', 'last_observation'):
            value = numeric(row[column], column, optional=True)
            if kind == 'fx' and value is not None and value <= 0:
                raise ValueError('FX quotes must be positive')
            out[prefix + column + unit] = value
        out[prefix + 'last_source_date'] = row['last_source_date']
        out[prefix + 'n_source_dates'] = n
    return result, {'status': 'VALIDATED_AND_JOINED', 'input_sha256': sha(path),
                    'rows_read': len(rows), 'complete_months': len(result),
                    'excluded_partial_month_keys': excluded,
                    'start': min(result, default=None), 'end': max(result, default=None)}


def assemble(core, nbs, fx=None, bond=None, costs=None, context=None, *, fred_verified=False):
    indexed = {row['month']: row for row in nbs}
    result = []
    seen = set()
    for source in sorted(core, key=lambda row: row['month']):
        month = source['month']
        if month in seen:
            raise ValueError(f'Duplicate core month: {month}')
        seen.add(month)
        if month not in indexed:
            raise ValueError(f'NBS month missing for core: {month}')
        row = dict(source)
        row.update(indexed[month])
        for column in CORE_VALUES:
            value = numeric(row[column], column)
            if value <= 0:
                raise ValueError(f'Nonpositive core value: {month}/{column}')
            row[column] = value
        if fx:
            row.update(fx.get(month, {}))
        if bond:
            row.update(bond.get(month, {}))
        if costs:
            row.update(costs.get(month, {}))
        if context:
            row.update(context.get(month, {}))
        # Do not treat the inherited provenance label as independent verification.
        row['fred_verification'] = 'MATCHED_OFFICIAL_TABLE' if fred_verified else 'NOT_VERIFIED_IN_THIS_RUN'
        cpi = row.get('cpi_chain_2020_01')
        ppi = row.get('ppi_chain_2020_01')
        row['lc_spot_cpi_deflated_cny202001_t'] = row['lc_spot_cny_t'] / cpi if cpi else None
        row['lc_spot_ppi_deflated_cny202001_t'] = row['lc_spot_cny_t'] / ppi if ppi else None
        fx_value = row.get('cfets_cny_usd_mean')
        ore_cny = row['sc6_cif_usd_t'] * fx_value if fx_value else None
        row['sc6_cif_cny_t_monthly_product_approx'] = ore_cny
        row['sc6_cif_cpi_deflated_cny202001_t_approx'] = ore_cny / cpi if ore_cny and cpi else None
        fred = numeric(row.get('usd_cny_fred_exchus_monthly_avg'), optional=True) if fred_verified else None
        row['sc6_cif_cny_t_fred_monthly_product_approx'] = row['sc6_cif_usd_t'] * fred if fred else None
        # These are observations in physical/original units, not normalized states.
        row['closed_economy_resource_identity_imposed'] = 0
        result.append(row)
    if sorted(seen) != month_range(min(seen), max(seen)):
        raise ValueError('Core months are not continuous; do not silently fill gaps')
    return result


def load_costs(path):
    if path is None:
        return {}, {'status': 'NOT_PRESENT_IN_THIS_RUN'}
    if not path.exists():
        raise FileNotFoundError(path)
    rows = read_csv(path, ('route', 'month'))
    result, excluded = {}, []
    for row in rows:
        route = row['route']
        if route not in ('lepidolite', 'spodumene'):
            raise ValueError('Unsafe or unknown cost route label')
        if row.get('main_sample', '').lower() not in ('true', 'false'):
            raise ValueError('Cost proxy needs an explicit main_sample flag')
        if row['main_sample'].lower() == 'false':
            excluded.append([row['month'], route])
            continue
        out = result.setdefault(row['month'], {})
        for key in ('nominal_cost_mean_cny_t', 'nominal_cost_last_cny_t',
                    'cpi_deflated_cost_mean_cny202001_t', 'n_cost_quotes'):
            if key not in row:
                raise ValueError(f'Missing cost proxy column: {key}')
            out['cost_proxy_' + route + '_' + key] = numeric(row[key], optional=True)
    return result, {'status': 'VALIDATED_AND_JOINED_AS_PROXY', 'input_sha256': sha(path),
                    'route_months_read': len(rows), 'months': len(result),
                    'excluded_boundary_route_months': excluded,
                    'structural_m_observed': False}


def fred_verification():
    path = ROOT / 'references/fred_verification_20261210.json'
    if not path.exists():
        return False
    report = json.loads(path.read_text(encoding='utf-8'))
    check = report['verification']
    return (check['mismatches'] == 0 and check['missing_months'] == 0
            and check['core_panel_sha256'] == tracked_sha(CORE)
            and check['core_panel_matched_months'] == check['expected_months'] == 69)


def load_context(path):
    if path is None:
        return {}, {'status': 'NOT_PRESENT_IN_THIS_RUN'}
    rows = read_csv(path, ('month',))
    if any(key != 'month' and not re.fullmatch(r'smm_[a-z0-9_]+', key)
           for row in rows for key in row):
        raise ValueError('Trade/inventory context must use its explicit smm_ namespace')
    return {row['month']: row for row in rows}, {
        'status': 'JOINED_AS_PHYSICAL_CONTEXT', 'input_sha256': sha(path),
        'months_read': len(rows), 'structural_resource_identity_fitted': False}


def base_report(core, nbs, missing):
    return {'core_months': len(core), 'core_columns': len(core[0]),
            'core_start': min(r['month'] for r in core), 'core_end': max(r['month'] for r in core),
            'core_four_series_missing_cells': sum(r[k] in ('', None) for r in core for k in CORE_VALUES),
            'nbs_months': len(nbs), 'nbs_series': len(SERIES), 'nbs_missing_cells': missing,
            'basket_changes': [r['month'] for r in nbs if r['basket_changed']],
            'nbs_chain_anchor': '2020-01=1; first month MoM not compounded into its own anchor',
            'source_hashes': {p.relative_to(ROOT).as_posix(): tracked_sha(p) for p in (CORE, NBS)},
            'public_derived_sha256': hashlib.sha256(csv_bytes(nbs)).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', default='2026-12-10')
    parser.add_argument('--fx-monthly', type=Path)
    parser.add_argument('--bond-monthly', type=Path)
    parser.add_argument('--cost-monthly', type=Path)
    parser.add_argument('--trade-inventory-monthly', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'data/processed/monthly_observations_20261210.csv')
    parser.add_argument('--write-evidence', action='store_true')
    parser.add_argument('--check', action='store_true', help='Read-only check of tracked public inputs/derived data')
    args = parser.parse_args()
    as_of = date.fromisoformat(args.as_of)
    core = read_csv(CORE, ('month',))
    nbs, missing = nbs_panel(read_csv(NBS, ('month', 'series', 'measure')), as_of)
    base = base_report(core, nbs, missing)
    if missing:
        raise ValueError(f'Missing NBS observations: {missing[:10]}')
    if args.check:
        check_public_evidence(base, csv_bytes(nbs))
        assemble(core, nbs)  # also validate signs, calendar and the price bridge
        print(json.dumps({'public_input_and_chain_check': 'PASSED', 'base': base,
                          'optional_private_inputs_replayed': False}, ensure_ascii=False))
        return
    fx, fx_meta = optional_monthly(args.fx_monthly, 'fx', as_of)
    bond, bond_meta = optional_monthly(args.bond_monthly, 'bond', as_of)
    costs, cost_meta = load_costs(args.cost_monthly)
    context, context_meta = load_context(args.trade_inventory_monthly)
    panel = assemble(core, nbs, fx, bond, costs, context, fred_verified=fred_verification())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(csv_bytes(panel))
    report = {'as_of': args.as_of, 'model_id': 'LC_DSGE_EQCHAIN_20261126', 'base': base,
              'optional_inputs': {'cfets': fx_meta, 'chinabond': bond_meta, 'cost_proxy': cost_meta,
                                  'trade_inventory_context': context_meta},
              'pipeline_source_sha256': tracked_sha(Path(__file__)),
              'joined_panel': {'rows': len(panel), 'columns': len(list(csv.DictReader(io.StringIO(csv_bytes(panel).decode())))[0]),
                               'sha256': sha(args.out),
                               'months_with_cfets': sum(r.get('cfets_cny_usd_mean') is not None for r in panel),
                               'months_with_3m_yield': sum(r.get('govt_yield_3m_mean_pct_pa') is not None for r in panel),
                               'months_with_two_route_cost_proxies': sum(
                                   all(r.get('cost_proxy_' + route + '_nominal_cost_mean_cny_t') is not None
                                       for route in ('lepidolite', 'spodumene')) for r in panel),
                               'fred_values_independently_verified': fred_verification(),
                               'months_with_trade': sum(r.get('smm_lc_imports_t') not in ('', None) for r in panel),
                               'months_with_lc_inventory': sum(r.get('smm_lc_inventory_smelters_t') not in ('', None) for r in panel),
                               'months_with_material_inventory': sum(r.get('smm_lfp_material_inventory_t') not in ('', None) for r in panel),
                               'vendor_values_committed': False},
              'interpretation': {
                  'chain_index': 'research chain of rounded released MoM rates across recorded basket vintages; not official fixed-base levels',
                  'cpi_deflation': 'final-good purchasing-power proxy; PPI sensitivity kept separately',
                  'ore_conversion': 'product of monthly mean CIF USD/t and central-parity CNY/USD; not mean of paired daily conversion, not CNY/t LC',
                  'battery_installation': 'downstream activity proxy, not physical LC use or structural omega',
                  'yields': 'annual nominal YTM, not one-month real returns or estimated beta',
                  'sample': 'core availability controls 2020-01 to 2025-09; no upsampling/filling to 2026',
                  'release_dates': 'NBS publication dates retained; this is an ex-post observation panel, not real-time firm information',
                  'trade': 'external trade not inserted as zero and domestic resource identity not imposed'},
              'model_equations_changed': False, 'structural_parameters_estimated': False}
    if args.write_evidence:
        PUBLIC.parent.mkdir(parents=True, exist_ok=True)
        PUBLIC.write_bytes(csv_bytes(nbs))
        EVIDENCE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
