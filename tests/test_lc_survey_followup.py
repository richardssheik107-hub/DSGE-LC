"""Publication checks and independent private reread of five stock surveys."""
from copy import deepcopy
from pathlib import Path
import re
import sys
import unittest

import numpy as np

from scripts.lc_evidence import survey_followup as sf
from scripts.lc_evidence.record import digest, months, read, require, rows


class Followup(unittest.TestCase):
    def test_public(self):
        v = sf.validate(read(sf.OUT))
        self.assertEqual(v['window'], months('2026-02', '2026-06'))
        self.assertEqual(v['published'][0], read(sf.se.REG)['monthly']['2026-02']['seen_label'])
        for change in [dict(articles=4), dict(conflicts=1), dict(excluded_summaries=[]),
                       dict(anchor_body_equal=False), dict(schema=['month','value'])]:
            self.assertRaises(ValueError, sf.validate, dict(deepcopy(v), **change))

    def test_article_only(self):
        class Paragraph:
            def get_text(self, *args, **kwargs):
                return '【Mysteel碳酸锂-库存】2026年06月，中国冶炼厂家碳酸锂月度库存量为123吨。'
        class Body:
            def find_all(self, tag, recursive=True):
                return [Paragraph()] if tag == 'p' and not recursive else [Paragraph(),Paragraph()]
        self.assertEqual(sf.amount(Body(), '2026-06'), 123)
        self.assertRaises(ValueError, sf.amount, Body(), '2026-05')


def local(prior, raw, dest):
    from bs4 import BeautifulSoup
    from PIL import Image

    v = sf.validate(read(sf.OUT))
    require(read(dest/'audit.json') == v, 'Public report')
    before = read(sf.se.OUT)['local_sha256']
    past = rows(prior/'月度/articles.csv', before['articles.csv'])
    values = {r['month']:int(r['stock_mysteel']) for r in past}
    new = rows(dest/'late.csv', v['local_sha256']['late.csv'])
    ledger = rows(dest/'overlap.csv', v['local_sha256']['overlap.csv'])
    require(len(ledger)==70 and [r['month'] for r in new] == v['window'], 'Coverage')
    require(all(new[0][k] == past[-1][k] for k in v['schema'][:-1]) and
            new[0]['sha256'] != past[-1]['sha256'], 'February witness')
    lag = None
    for j, record in enumerate(new):
        t = record['month']
        ref = read(sf.REG)['monthly'][t]
        page = raw/ref['file']
        require(record['source_url'] == ref['url'] and record['sha256'] == digest(page) == ref['sha256'],
                'Article signature')
        h = BeautifulSoup(page.read_bytes(), 'html.parser')
        block = h.select_one('#article-content')
        if j == 0:
            prev = prior/'原件'/read(sf.se.REG)['monthly'][t]['file']
            anchor = BeautifulSoup(prev.read_bytes(), 'html.parser').select_one('#article-content')
            require(digest(prev) == past[-1]['sha256'] and str(anchor) == str(block), 'Article content')
        for node in block.select('.ai-summary,.editor'):
            node.decompose()
        source = re.sub(r'\s+', '', block.get_text())
        hits = re.findall(r'(\d{4})年(\d+)月，中国冶炼厂家碳酸锂月度库存量为(\d+)吨', source)
        require(hits == [('2026', t[-2:], record['stock_mysteel'])] and
                record['published'] in h.get_text(' ', strip=True), 'Month and tonnes')
        values[t] = int(record['stock_mysteel'])

        # Count red pixels on the fourteen bar centerlines inside the plot, excluding legend and labels.
        chart = raw/ref['chart']['file']
        require(digest(chart) == ref['chart']['sha256'], 'Image signature')
        with Image.open(chart) as image:
            a = np.asarray(image.convert('RGB'))[181:1099, 210+97*np.arange(14)]
        heights = ((a[:, :, 0]>135) & (a[:, :, 1]<65) & (a[:, :, 2]<65)).sum(0)
        if lag is not None:
            np.testing.assert_array_equal(heights[:-1], lag[1:])
        lag = heights
        for i, hgt in enumerate(heights):
            rec = ledger[j*14+i]
            month = str(np.datetime64(t)+i-13)
            require((rec['month'], rec['edition']) == (month, t) and int(rec['text']) == values[month],
                    'Chart month')
            lo, hi = 15000+(hgt-3)*30000/921, 15000+(hgt+3)*30000/915
            require(float(rec['chart_lo']) == lo <= values[month] <= hi == float(rec['chart_hi']) and
                    rec['compatible'] == 'True', 'Chart check')
    print('Five articles, one repeated anchor, 52 adjoining bars and 70 interval checks')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
