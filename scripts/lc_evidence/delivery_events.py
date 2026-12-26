"""Section 512 portable receipt and authorized offline evidence replay."""
import argparse
from pathlib import Path, PureWindowsPath
import re
import subprocess
from urllib.parse import urlsplit

from .record import ROOT, VERIFY, check_hashes, digest, fingerprints, read, require, rows, write_json

NAME = 'lc_evidence_delivery_events_20261226.json'
DESIGN = ROOT / 'references' / NAME
OUT = VERIFY / NAME
TEST = ROOT / 'tests/test_lc_delivery_events.py'
FILES = [Path(__file__), TEST, DESIGN]
PLAN = read(DESIGN)

SCOPE = '交付与存量_20261226/产线事件512'
COVERAGE = '十个月窗口覆盖512.csv'
EVENTS = '证据分级512.csv'
REUSED = '复用原件及范围512.json'
RECEIPT = '复核收据512.json'
DOWNLOAD_RECEIPTS = ('来源收据512A.json', '来源收据512B.json')
EVIDENCE_FILES = {'筛查登记512.md', COVERAGE, EVENTS, REUSED, *DOWNLOAD_RECEIPTS}

NO_PLANT_RECEIPT = '未核到与产线可衔接的日期、吨数、矿源记录'
MILESTONES = ('kiln_ignited', 'conforming_carbonate_produced', 'formal_start')


def local_path(root, relative):
    rel = Path(relative.replace('\\', '/'))
    require(not rel.is_absolute() and not PureWindowsPath(relative).drive,
            'Signed evidence paths must be relative')
    path = (root / rel).resolve()
    require(path.is_relative_to(root.resolve()), 'Signed evidence path escapes its archive')
    require(path.is_file(), 'Missing signed evidence file: ' + rel.name)
    return path


def verify_manifest(root, records):
    for file, checksum in records.items():
        require(digest(local_path(root, file)) == checksum, 'Evidence byte mismatch: ' + Path(file).name)


def verify_rows(coverage, events, admissible_sources):
    months = [r['观察月'] for r in coverage]
    require(months == PLAN['target_months'] and PLAN['missing_month_in_window'] not in months,
            'Window changed or excluded month substituted')
    require(all(r['中国矿到达指定盐厂并有日期'] == NO_PLANT_RECEIPT for r in coverage),
            'Domestic mine-to-plant receipt coverage changed')
    for event in events:
        require(event['观察月'] in months and event['事件族'] and event['证据状态'],
                'Missing working classification or event outside the registered screen')
        require(set(event['来源键'].split(',')) <= admissible_sources,
                'Missing or failed source in evidence table')
    require(len(events) == PLAN['counts']['evidence_entries'], 'Private evidence row count changed')
    return len(months)


def normalize(text):
    return ''.join(text.split())


def pdf_page(path, number):
    result = subprocess.run(['pdftotext', '-f', str(number), '-l', str(number), '-raw', str(path), '-'],
                            capture_output=True, check=True)
    return normalize(result.stdout.decode('utf8'))


def anchors(records, study, archive):
    from lxml import html

    raw = local_path(archive, records['scol_ganfeng202412']['path'])
    text = normalize(html.fromstring(raw.read_bytes()).text_content())
    require(all(marker in text for marker in ('10月30日回转窑点火', '11月26日生产出合格',
                                               '锂辉石矿石提锂', '12月6日')),
            'Named line dates or route not found on the archived primary feature')
    annual = local_path(archive, records['ganfeng_annual']['path'])
    require('2024年年底建成并投产' in pdf_page(annual, 8), 'Issuer year-end milestone differs')
    ir = local_path(archive, records['ganfeng_ir']['path'])
    require('已于上半年完成生产线调试' in pdf_page(ir, 1), 'Issuer commissioning wording differs')
    process = local_path(archive, records['lopal_process']['path'])
    plant = normalize(html.fromstring(process.read_bytes()).text_content())
    require('采用低品位锂云母矿' in plant and '电池级碳酸锂' in plant,
            'Named Jiangxi product and ore route differ')
    trial = local_path(archive, records['steel_20250707']['path'])
    reviewed = normalize(html.fromstring(trial.read_bytes()).text_content())
    require('2025年3月是春节后的生产恢复期' in reviewed and
            '龙蟠时代、奉新时代、万载时代逐渐爬产' in reviewed, 'March retrospective differs')
    feb = local_path(study, records['old_202501b']['path'])
    outlook = normalize(html.fromstring(feb.read_bytes()).text_content())
    require('龙蟠时代、万载时代等锂盐厂预计将逐步开工复产' in outlook,
            'February expectation must not be treated as realized output')
    dec = local_path(study, records['old_202412']['path'])
    production = normalize(html.fromstring(dec.read_bytes()).text_content())
    require('龙蟠时代使用库存原料和外采云母原料小幅开工' in production,
            'Named December operating material basis differs')
    may = local_path(study, records['old_202505b']['path'])
    review = normalize(html.fromstring(may.read_bytes()).text_content())
    require(re.search(r'2025年5月国内碳酸锂产量为.{0,65}本月前期检修的辉石产线及北方、四川部分厂家按计划恢复生产',
                      review) is not None, 'May realization must not be assigned to the June release month')


def replay(study):
    study = study.resolve()
    require(study.is_dir(), 'Authorized study directory is unavailable')
    archive = (study / SCOPE).resolve()
    require(archive.is_relative_to(study) and archive.is_dir(), 'Private evidence directory unavailable')
    root_receipt = local_path(archive, RECEIPT)
    require(digest(root_receipt) == PLAN['private_receipt_sha256'], 'Private root receipt version changed')
    summary = read(root_receipt)
    require(set(summary['sha256']) == EVIDENCE_FILES, 'Private evidence set differs')
    verify_manifest(archive, summary['sha256'])
    copied = {}
    for name in DOWNLOAD_RECEIPTS:
        source = read(local_path(archive, name))
        require(not set(copied) & set(source), 'Duplicate source key in acquisition receipts')
        copied.update(source)
    public_sources = {key: rec for key, rec in copied.items() if rec['archived']}
    for source in public_sources.values():
        require(source['http'] == 200 and urlsplit(source['requested_url']).scheme == 'https',
                'Archived original was not an HTTPS public retrieval')
    verify_manifest(archive, {rec['path']: rec['sha256'] for rec in public_sources.values()})
    failed = {key for key, rec in copied.items() if not rec['archived']}
    require(failed == set(summary['excluded_requests']), 'Failed fetch scope changed')
    reused = read(local_path(archive, REUSED))['read_only_reused_source_records']
    verify_manifest(study, {r['path']: r['sha256'] for r in reused.values()})
    require(len(public_sources) == PLAN['counts']['public_snapshots_archived']
            and len(reused) == PLAN['counts']['existing_snapshots_reused'],
            'Archived or reused source count differs')
    joined = public_sources | reused
    require(len(joined) == len(public_sources) + len(reused), 'Duplicate source key after reuse')
    verified_months = verify_rows(rows(local_path(archive, COVERAGE)), rows(local_path(archive, EVENTS)), set(joined))
    require(verified_months == PLAN['counts']['target_months'], 'Monthly test count changed')
    anchors(joined, study, archive)


def public_record():
    return dict(id=PLAN['id'], version=PLAN['version'], sha256_lf=fingerprints(FILES),
                target_months=PLAN['target_months'], public_verification_scope='public design and code fingerprints',
                authorized_archive_required_for_source_replay=True, archived_screen_counts=PLAN['counts'],
                named_examples=len(PLAN['named_cases']),
                production_milestones=next(r['milestones'] for r in PLAN['named_cases'] if 'milestones' in r),
                unavailable='No matched dated domestic ore receipt and no paired line-level route panel',
                causality='not identified')


def verify_public():
    actual = read(OUT)
    check_hashes(actual, FILES)
    require(actual == public_record(), 'Public verification receipt contents differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, help='Authorized location containing the private study')
    parser.add_argument('--write-public', action='store_true', help='Create the checked public receipt once')
    args = parser.parse_args()
    require(not args.write_public or args.study is not None, 'Writing public receipt requires licensed replay')
    if args.study is not None:
        replay(args.study)
    if args.write_public:
        write_json(OUT, public_record())
    verify_public()
    if args.study is None:
        print('Public receipt and design verified. Licensed evidence replay not run.')
    else:
        print('Authorized offline evidence replay passed. No network access used.')


if __name__ == '__main__':
    main()

