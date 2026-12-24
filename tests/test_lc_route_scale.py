"""Independent year-on-year output decomposition and survey-rate sensitivity.

python -B -X utf8 -W error -m tests.test_lc_route_scale --local BASE NIGHT OUT
"""
from fractions import Fraction as F
from itertools import product
import re
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import route_scale as rs
from scripts.lc_evidence.record import digest, mapped, read, require, rows
from tests.test_lc_output_scope import reconstruct
from tests.test_lc_quote_split import period


ROUTES = ['sc','mica','salt']
BEFORE = period('2024-08','2025-05')
AFTER = period('2025-08','2026-05')


def near(x,y):
    np.testing.assert_allclose(np.asarray(x,dtype=float),np.asarray(y,dtype=float),
                               atol=1.e-12,rtol=1.e-12,equal_nan=False)


def paths(q0,q1,u0,u1):
    """Average the two sequences of replacing one factor at a time, exactly in tonnes."""
    d0,d1 = q0/u0,q1/u1
    first = u1*d0
    second = u0*d1
    use = ((first-q0)+(q1-second))/2
    den = ((q1-first)+(second-q0))/2
    require(use+den==q1-q0,'Accounting identity')
    return use,den


def corners(q0,q1,u0,u1):
    radius = F(1,2)
    values = [paths(q0,q1,u0+i,u1+j) for i,j in product((-radius,radius),repeat=2)]
    u,d = paths(q0,q1,u0,u1)
    return [[min(v[k] for v in values),center,max(v[k] for v in values)]
            for k,center in enumerate((u,d))]


NAMES = ['change','rate','denominator','rate_low','rate_high','den_low','den_high']


def public():
    require(rs.OUT.is_file(),'Final published record required')
    v = rs.validate(read(rs.OUT))
    p = v['plan']
    require(p['early']==BEFORE and p['late']==AFTER and p['routes']==ROUTES and p['rate_half_pp']==.5
            and v['names']==NAMES and set(v['local_sha256'])=={'changes.csv'}
            and len(bytes.fromhex(v['local_sha256']['changes.csv']))==32,'Survey and input convention')
    require(len(v['up'])==len(v['rate_up'])==3 and
            all(type(k) is int and 0<=k<=10 for k in [v['months_up'],*v['up'],*v['rate_up']]),
            'Direction counts')
    for row in [v['total'],*v['components']]:
        g,u,d,ul,uh,dl,dh = row
        near([u+d,ul+dh,uh+dl],[g]*3)
        require(ul<=u<=uh and dl<=d<=dh,'Rate and denominator envelopes')
    for k,row in enumerate(v['components']):
        for value,count in [(row[0],v['up'][k]),(row[1],v['rate_up'][k])]:
            require((count>0 or value<=0.) and (count<10 or value>0.),'Direction consistency')
    return v


def source_rates(base,night,levels):
    """Use word coordinates in the original rate table, separately from the layout parser."""
    import pdfplumber
    em = rs.os.costs.em
    name = '联合观察.csv'
    folder = base/'第一阶段_产业依据与方程检验/研究复核'
    first = mapped(rows(folder/'第一阶段交付_20261217'/name,read(em.PRIOR)['local_sha256'][name]),'month')
    old = {m:[F(first[m][r+'_pct']) for r in ROUTES] for m in period('2024-06','2025-09')}
    file = folder/'来源原件/TH2603.pdf'
    require(digest(file)==rs.sf.obs.source_index()[1]['TH2603']['sha256'],'Original source hash')
    middle = {}
    with pdfplumber.open(file) as pdf:
        words = pdf.pages[14].extract_words()
        for token in words:
            stamp = re.fullmatch(r'(20\d\d)/(\d{1,2})/(\d{1,2})',token['text'])
            if not stamp:
                continue
            m = f'{stamp[1]}-{int(stamp[2]):02d}'
            if '2025-06'<=m<='2026-02':
                line = sorted((w['x0'],w['text']) for w in words if w['x0']>token['x0']
                              and abs(w['top']-token['top'])<1.2)
                require(len(line)==5 and m not in middle,'Printed utilization row')
                middle[m] = [F(t) for _,t in line[-3:]]
    name = 'rates.csv'
    table = rows(night/'产量延续A/核验'/name,read(rs.os.rf.prod.OUT)['local_sha256'][name])
    tail = {t:[F(r[k+'_rate']) for k in ROUTES] for t,r in mapped(table,'month').items()}
    require(sorted(middle)==period('2025-06','2026-02') and sorted(tail)==period('2026-02','2026-06'),
            'Rate table coverage')
    for a,b,dates in [(old,middle,period('2025-06','2025-09')),(middle,tail,['2026-02'])]:
        require(sorted(set(a)&set(b))==dates and all(a[t]==b[t] for t in dates),
                'Duplicate rate sources')
    rates = {**old,**middle,**tail}
    for m in BEFORE+AFTER:
        require(all(F(1,2)<v<=F(199,2) for v in rates[m]),'Rates in percentage points')
        require(min(levels[m][1:4])>0,'Positive primary flows')
    return rates


def component(q0,q1,u0,u1,base):
    (ul,u,uh),(dl,d,dh) = corners(q0,q1,u0,u1)
    require(ul+dh==uh+dl==u+d==q1-q0,'Matched extreme corners')
    return tuple(x/base for x in (q1-q0,u,d,ul,uh,dl,dh))


def local(base,night,out):
    v = public()
    require(read(out/'audit.json')==v,'Local/public identity')
    levels,_ = reconstruct(base,night)
    rates = source_rates(base,night,levels)
    changes = rows(out/'changes.csv',v['local_sha256']['changes.csv'])
    lookup = {(r['early'],r['late'],r['route']):r for r in changes}
    require(len(lookup)==len(changes)==30,'Ten unique month pairs and three routes')
    def primary(t):
        return sum(levels[t][1:4])
    total = sum(map(primary,BEFORE))
    flow = sum(map(primary,AFTER))/total-1
    near(flow,v['total'][0])
    require(v['months_up']==sum(primary(b)>primary(a) for a,b in zip(BEFORE,AFTER,strict=True)),
            'Total monthly increases')
    components = []
    for j,route in enumerate(ROUTES):
        collected = []
        output_up = rate_up = 0
        for a,b in zip(BEFORE,AFTER,strict=True):
            require(a[5:]==b[5:] and int(b[:4])==int(a[:4])+1,'Year-on-year')
            x,y = levels[a][j+1],levels[b][j+1]
            u,w = rates[a][j],rates[b][j]
            result = component(x,y,u,w,total)
            record = lookup.pop((a,b,route))
            near([float(record[k]) for k in NAMES],result)
            collected.append(result)
            output_up += x<y
            rate_up += u<w
        require(output_up==v['up'][j] and rate_up==v['rate_up'][j],'Route signs')
        components.append(list(map(sum,zip(*collected))))
    near(components,v['components'])
    near(list(map(sum,zip(*components))),v['total'])
    require(not lookup,'Unused rows')
    print('30 matched rows, all 120 rate corners, three route totals, shared base, '
          'three sets of direction counts and aggregate recomputed')


class RouteScale(unittest.TestCase):
    def test_public(self):
        public()

    def test_different_weights_and_equal_rates(self):
        q0 = np.array([[3,5,17],[1,77,200]])
        q1 = np.array([[3,8,13],[2,83,120]])
        a = np.array([[30,50,85],[25,55,50]])
        b = np.array([[40,80,65],[25,55,50]])
        out = rs.terms(q0,q1,a/100.,b/100.)
        for i,j in product(range(2),range(3)):
            args = [F(int(k[i,j])) for k in (q0,q1,a,b)]
            near(out[i,j],component(*args,F(int(q0.sum()))))
        near(out[1,:,1],0.)
        near(out[0,1:,2],0.)
        near(out[0,0,0],0.)
        self.assertGreater(out[0,0,1],0.)
        self.assertLess(out[0,0,2],0.)
        near(out[:,:,0].sum(),q1.sum()/q0.sum()-1)

    def test_invalid(self):
        q = np.ones((10,3))
        for rate in (0.,.005,1.):
            self.assertRaises(ValueError,rs.terms,q,q,q*.5,q*rate)
        self.assertRaises(ValueError,rs.terms,q*0,q,q*.5,q*.6)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
