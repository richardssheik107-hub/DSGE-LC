"""Section 330. Portable invariants and a separate local PDF / LC / survey replay."""
import argparse
from copy import deepcopy
import json
from math import log
from pathlib import Path
import re
import unittest

from scripts.lc_evidence import emp_validation as m
from scripts.lc_evidence.record import close, digest, mapped, read, require, rows


class TestValidation(unittest.TestCase):
    def test_registry(self):
        result = m.validate(read(m.OUT))
        self.assertFalse(result['joint_extended'])
        self.assertEqual(result['diagnostic'], {
            'future_stock': {'n':2, 'same':0, 'opposite':2, 'zero':0},
            'alternative_dp_db': {'n':4, 'same':2, 'opposite':2, 'zero':0},
            'alternative_dp_same_future': {'n':4, 'same':3, 'opposite':1, 'zero':0}})
        for key in ('joint_change', 'stock', 'original_q'):
            copy = deepcopy(result)
            copy['coverage'][key] += 1
            with self.assertRaises(ValueError):
                m.validate(copy)

    def test_explicit_level_only(self):
        line = ('国产电池级碳酸锂(Li2CO3≥99.5%)上涨5元至105元/吨。'
                '期货主力合约LC2605收于100元/吨。'
                'SMM电池级碳酸锂均价-LC2603的基差为8元/吨。'
                'SMM电池级碳酸锂均价-LC2605的基差为5元/吨。')
        self.assertTrue(m.spot_line(line, lambda _: 100)['usable'])
        self.assertFalse(m.spot_line(line, lambda _: 98)['usable'])
        self.assertFalse(m.spot_line(line.replace('为5元','为4元'), lambda _:100)['usable'])
        self.assertIsNone(m.spot_line(line.split('。',1)[1], lambda _:100)['level'])

    def test_publication_and_gaps(self):
        example = {t:dict(stock=i+1, published=t+'-16 09:00') for i,t in enumerate(m.T[:4])}
        self.assertIsNone(m.latest(example,'2026-02-16')[0])
        self.assertEqual(m.latest(example,'2026-02-17'), ('2026-02',log(2),'2026-02'))
        example['2026-03']['stock'] = None
        self.assertEqual(m.latest(example,'2026-05-01'), ('2026-02',log(2),'2026-04'))
        example['2026-01']['published'] = '2026-05-01 07:00'
        self.assertEqual(m.latest(example,'2026-05-01'), (None,None,'2026-04'))


def local(base, run, out):
    import pdfplumber
    from lxml import html

    certificate = m.validate(read(m.OUT))
    require(certificate == read(out/'audit.json'), 'Local certificate')
    tables = {f:mapped(rows(out/f,h), 'month') for f,h in certificate['local_sha256'].items()}
    source = run/'后段核对来源A'
    for key, value in read(m.REG)['sources'].items():
        require(digest(source/value['file']) == value['sha256'] and
                digest(source/(key+'.json')) == value['receipt_sha256'], 'Raw receipt')
    old = base/'第一阶段_产业依据与方程检验/研究复核/补采_期货'
    def data(path):
        s = path.read_text(encoding='utf8')
        return mapped(json.loads(s[s.index('['):s.rindex(']')+1]), 'd')
    for k in ('2607', '2608', '2609'):
        require((old/f'sina_lc{k}.txt').read_bytes() == (source/f'sina{k}.txt').read_bytes(),
                'Identical LC refresh')
    quotes = {f'LC26{i:02}':data(old/f'sina_lc26{i:02}.txt') for i in range(1,10)}
    quotes.update({f'LC{i}':data(source/f'sina{i}.txt') for i in (2610,2611,2612,2701)})
    prior = mapped(rows(run/'市场A/monthly.csv',read(m.PRIOR)['local_sha256']['monthly.csv']),'month')
    ref = mapped(rows(run/'工艺延后A/th_targets.csv',read(m.ROUTES)['local_sha256']['th_targets.csv']), 'month')
    cal, notes, inv = [tables[k] for k in ('calendar.csv','hc_check.csv','inventory.csv')]
    for j, t in enumerate(m.T,1):
        bar, r = cal[t], notes[t]
        series = quotes[f'LC26{j+1:02}']
        d = sorted(k for k in series if k.startswith(t))[9]
        require(bar['day'] == d == r['day'] and float(bar['close']) == float(series[d]['c'])
                and float(bar['settle']) == float(series[d]['s']), 'Direct next-month ranking')
        stamp = r['label']
        require(stamp == min(k for k in series if k > d), 'Report date')
        path = source/('morning'+stamp[5:].replace('-','')+'.pdf')
        with pdfplumber.open(path) as doc:
            if not r['level']:
                require(t == '2026-06' and all('国产电池级碳酸锂' not in ''.join(p.extract_text().split())
                        for p in doc.pages), 'Omission retained')
                continue
            txt = ''.join(doc.pages[int(r['page'])-1].extract_text().split())
        section = txt[txt.index('国产电池级碳酸锂'):].split('目前仓单')[0]
        p = int(section.split('国产工业级')[0].split('至')[1].split('元')[0])
        front = r['front']
        b = int(section.split(front+'的基差为')[1].split('元')[0])
        c = int(float(quotes[front][d]['c']))
        require(str(p) == r['level'] and str(c) == r['front_close'] and str(c)+'元/吨' in section and
                str(b) == r['quoted_basis'] and (p == c+b) == (r['usable'] == 'True'), 'Alternate check')
        if t in prior:
            require((abs(p-float(prior[t]['spot'])) < 1.e-6) == (r['book_equal'] == 'True'), 'Book control')

    for t,r in inv.items():
        page = html.fromstring((source/('steel'+t[-2:]+'.html')).read_text(encoding='utf8'))
        text = ''.join(''.join(p.itertext()) for p in page.xpath('//*[@id="article-content"]/p'))
        require(r['published'] in page.text_content(), 'Displayed timestamp')
        expected = re.findall(r'库存量为(\d+)吨',text)
        require(expected == ([r['stock']] if r['stock'] else []) and bool(text) == bool(r['stock']),
                'Direct Chinese article text')

    n = 0
    for a,t in zip(m.T[5:],m.TARGETS):
        ledger, stats = tables['timing.csv'][t], tables['diagnostics.csv'][t]
        require(not ledger['book_p'] and ledger['joint_level'] == ledger['joint_change'] == 'False',
                'No booked spot substitution')
        if t == '2026-07':
            require(int(ledger['original_q']) == sum(int(ref[t][k]) for k in ('sc','mica','salt')),
                    'Three-route Q')
        else:
            require(not ledger['original_q'], 'No grade-to-route substitution')
        current, before = cal[t], cal[a]
        p, f = int(notes[t]['level']), int(current['close'])
        bridge = float(quotes[current['contract']][before['day']]['c'])
        close(float(stats['same_return']), log(f)-log(bridge))
        close(float(stats['hc_basis']), log(f)-log(p))
        if t <= '2026-08':
            close(float(stats['stock_change']),log(float(inv[t]['stock']))-log(float(inv[a]['stock'])))
        else:
            require(not stats['stock_change'], 'Unverified inventory remains missing')
        if a == '2026-06':
            require(not stats['hc_db'] and not stats['hc_real_dp'], 'Missing June alternate')
            continue
        c0, c1 = [float(tables['timing.csv'][k]['cpi']) for k in (a,t)]
        p0 = int(notes[a]['level'])
        close(float(stats['hc_db']),log(f*p0/(p*int(before['close']))))
        close(float(stats['hc_real_dp']),log((p/c1)/(p0/c0)))
        n += 1
    require(n == 4, 'Adjacent price checks')
    print('Rechecked 11 calendars and notes, 6 survey pages and 5 diagnostic rows.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local', nargs=3, type=Path, required=True)
    local(*p.parse_args().local)
