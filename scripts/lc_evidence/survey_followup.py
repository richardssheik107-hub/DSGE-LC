"""Stock article extension. Keep monthly observations and chart diagnostics separate."""
import argparse
from pathlib import Path
import re
from urllib.parse import urljoin

import numpy as np

from . import survey_extension as se
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, months, private_directory,
                     read, require, rows, write_json)


PLAN = ROOT/'references/lc_evidence_extension_plan_20261225.json'
ORIGINAL = 'e7c64cc7096499856d8b58cff43bfe27eeda245cf1ef1da3e6eaa03fefb63f02'
NORMALIZED = '02db4ca7a3a84221ec0c2e1e159f14c2f9622906a127cc33f6f8dead8cfee78d'
REG = ROOT/'references/lc_evidence_survey_followup_20261225.json'
OUT = VERIFY/REG.name
FILES = [PLAN, REG, se.OUT, *se.FILES, Path(se.__file__), Path(__file__).resolve()]
WINDOW = months('2026-02', '2026-06')
SCHEMA = 'month stock_mysteel published source_url sha256'.split()


def amount(body, month):
    # #article-content also contains a generated summary for May and June.
    text = ''.join(p.get_text('', strip=True) for p in body.find_all('p', recursive=False))
    text = re.sub(r'\s+', '', text)
    y, m = month.split('-')
    match = re.fullmatch(rf'【Mystee[l]?碳酸锂-库存】{y}年{m}月，中国冶炼厂家碳酸锂月度库存量为(\d+)吨。', text)
    require(match is not None and int(match[1]) > 0, 'Expected one monthly inventory paragraph')
    return int(match[1])


def build(prior, raw, dest):
    from bs4 import BeautifulSoup
    from PIL import Image

    private_directory(dest)
    reg = read(REG)
    cert = se.validate(read(se.OUT))
    table = rows(prior/'月度/articles.csv', cert['local_sha256']['articles.csv'])
    previous = rows(prior/'月度/late.csv', cert['local_sha256']['late.csv'])
    require(table[-6:] == previous and previous[-1]['month'] == WINDOW[0], 'Section 246')
    known = {u['month']:int(u['stock_mysteel']) for u in table}
    history = read(se.REG)
    feb = history['monthly'][WINDOW[0]]
    old = BeautifulSoup(se.source(prior/'原件', feb).read_bytes(), 'html.parser')
    index = se.source(prior/'原件', history['discovery'][0])
    require(digest(index) == reg['index_sha256'], 'Survey index')
    urls = {a.get('href') for a in BeautifulSoup(index.read_bytes(), 'html.parser').select('a')}
    records, skipped, checks, carried = [], [], [], []
    for t in WINDOW:
        ref = reg['monthly'][t]
        page = BeautifulSoup(se.source(raw, ref).read_bytes(), 'html.parser')
        body = page.select_one('#article-content')
        when = ref['seen_label']
        require(ref['url'] in urls and ref['title'] == page.title.get_text(strip=True) and
                t.replace('-', '.') in ref['title'] and when in page.get_text(' ', strip=True) and
                when[:7] == se.shift(t, 1), 'Inventory article date')
        if body.select_one('.ai-summary'):
            skipped.append(t)
        q = amount(body, t)
        if t == WINDOW[0]:
            require(body == old.select_one('#article-content') and q == known[t] and
                    ref['url'] == previous[-1]['source_url'] and when == previous[-1]['published'] and
                    feb['sha256'] == previous[-1]['sha256'] and ref['chart']['sha256'] == feb['chart']['sha256'],
                    'February revision')
        known[t] = q
        records.append(dict(month=t, stock_mysteel=q, published=when, source_url=ref['url'], sha256=ref['sha256']))

        chart = ref['chart']
        require(chart['first_month'] == se.shift(t, -13) and
                chart['url'] == urljoin(ref['url'], body.select_one('p img')['src']), 'Monthly chart')
        with Image.open(se.source(raw, chart)) as im:
            require(im.size == (1600,1200), 'Axis scale')
            heights = se.pc.bars(np.asarray(im.convert('RGB')))
        if carried:
            require(carried[1:] == heights[:-1], 'Check overlapping bars for revisions')
        carried = heights
        floor, top, span = reg['axis']
        for m, h in zip(months(chart['first_month'], t), heights, strict=True):
            lo = floor+(h-3)*(top-floor)/(span+3)
            hi = floor+(h+3)*(top-floor)/(span-3)
            checks.append(dict(edition=t, month=m, text=known[m], chart_lo=lo, chart_hi=hi,
                               compatible=lo <= known[m] <= hi))

    v = dict(sha256_lf=fingerprints(FILES), registered_plan_sha256=ORIGINAL, window=WINDOW,
             schema=SCHEMA, articles=len(records), published=[u['published'] for u in records],
             previous_sha256=feb['sha256'], anchor_html_changed=feb['sha256'] != records[0]['sha256'],
             anchor_body_equal=True, excluded_summaries=skipped, adjacent_bar_checks=4*13,
             text_chart_checks=len(checks), conflicts=sum(not u['compatible'] for u in checks))
    return finish(dest, v, {'late.csv':records, 'overlap.csv':checks})


def validate(v):
    check_hashes(v, FILES)
    refs = read(REG)
    require(v['registered_plan_sha256'] == ORIGINAL and digest(PLAN, True) == NORMALIZED and
            v['window'] == read(PLAN)['window'] == WINDOW == list(refs['monthly']) and
            refs['axis'] == [15000,45000,918] and v['schema'] == SCHEMA and v['articles'] == 5,
            'Registered vintage and coverage')
    require(v['published'] == [u['seen_label'] for u in refs['monthly'].values()] and
            v['previous_sha256'] == read(se.REG)['monthly'][WINDOW[0]]['sha256'] and
            v['anchor_html_changed'] and v['anchor_body_equal'] and
            v['excluded_summaries'] == WINDOW[-2:] and v['adjacent_bar_checks'] == 52 and
            v['text_chart_checks'] == 70 and v['conflicts'] == 0 and
            set(v['local_sha256']) == {'late.csv','overlap.csv'} and
            all(re.fullmatch('[a-f0-9]{64}', h) for h in v['local_sha256'].values()), 'Overlap and provenance')
    return v


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('prior', 'raw', 'out'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    report = validate(build(args.prior, args.raw, args.out))
    if args.publish:
        write_json(OUT, report)
    print(report['articles'], report['local_sha256']['late.csv'])
