"""Independent reconstruction from three previously certified private tables and exact fractions."""
import argparse
from calendar import monthrange
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import unittest

from scripts.lc_evidence import emp_routes as er
from scripts.lc_evidence.record import (VERIFY, close, mapped, measurement, months, read,
                                         require, rows)


def exact(panel, mode, vol=0, pp=0):
    totals = []
    for k in ('sc','mica','salt'):
        parts = [(F(r[k+'_t'])+vol,
                  F(r[k+'_pct'])-pp if mode=='denominator' else 1) for r in panel]
        totals.append(sum(q/u for q,u in parts))
    return totals


def independent_profile(panel, mode, checks):
    def weights(rows):
        a = exact(rows,mode)
        return [x/sum(a) for x in a]

    w = weights(panel)
    means = [weights([r]) for r in panel]
    leave = [weights(panel[:i]+panel[i+1:]) for i in range(len(panel))]
    for j,z in enumerate(checks):
        close(z['weight'],float(w[j]),1e-13)
        close(z['mean_month'],float(sum(x[j] for x in means)/len(panel)),1e-13)
        close(z['omit_lo'],float(min(x[j] for x in leave)),1e-13)
        close(z['omit_hi'],float(max(x[j] for x in leave)),1e-13)
    for name,eps in [('printed',F(1,2)),('wide',5)]:
        corners = [exact(panel,mode,s*eps,u*F(1,2)) for s,u in product((-1,1),repeat=2)]
        triples = list(product(*zip(*corners)))
        for j,z in enumerate(checks):
            q = [tr[j]/sum(tr) for tr in triples]
            close(z[name+'_lo'],float(min(q)),1e-13)
            close(z[name+'_hi'],float(max(q)),1e-13)


def local(base,out):
    v = er.validate(read(er.OUT))
    require(read(out/'audit.json')==v,'Local certificate')
    tables = {k:rows(out/k,h) for k,h in v['local_sha256'].items()}
    actual = mapped(tables['routes.csv'],'month')
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    joint = rows(home/'第一阶段交付_20261217/联合观察.csv',
                 read(er.JOINT)['summary']['private_panels']['联合观察.csv'])
    second = rows(base/'高库存持续降载_20261223/产线边界_对照B/survey.csv',
                  read(VERIFY/'lc_evidence_supply_frontier_20261223.json')['local_sha256']['survey.csv'])
    end = base/'改期与市场_20261225/产量延续A/核验'
    late = read(VERIFY/'lc_evidence_production_followup_20261225.json')['local_sha256']
    third = [{**r,**s} for r,s in zip(rows(end/'levels.csv',late['levels.csv']),
                                       rows(end/'rates.csv',late['rates.csv']),strict=True)
             if r['month']==s['month']]
    expected = {}
    seen = 0
    for block in (joint[2:],second,third):
        for row in block:
            t = row['month']
            if 'report' in row:
                line = [row['paired_t'] if k=='total_t' else row[k] for k in er.LABELS]
            else:
                line = [row[k] for k in ('sc','mica','salt','recycle','total',
                                             'sc_rate','mica_rate','salt_rate')]
            val = [F(x) for x in line]
            require(expected.setdefault(t,val)==val,'Cross-source overlap '+t)
            seen += 1
    require(seen==47 and list(expected)==list(actual)==months('2023-01','2026-06'),'Calendar')
    for t,row in actual.items():
        require(expected[t]==[F(row[k]) for k in er.LABELS] and row['recycle_pct']=='',
                'Route and rate '+t)
        require(sum(expected[t][:3])==F(row['primary_t']) and
                F(row['primary_t'])+F(row['recycle_t'])-F(row['total_t'])==F(row['sum_gap_t']),
                'Mass balance '+t)
        require(int(row['days'])==monthrange(*map(int,t.split('-')))[1], 'Calendar days')
        require(all(row[k]==str(value) for k,value in v['sources'][row['report']].items()),
                'Selected provenance')
    reference = measurement(home,'months_local.csv','计算结果')
    for a,r in zip(tables['core_check.csv'],reference,strict=True):
        t = r['month']
        require(t==a['month'] and a['comparison']==actual.get(t,{}).get('report',''),'Core calendar')
        for k,b in zip(('total_t','sc_t','mica_t','salt_t'),
                       ('total','spodumene','lepidolite','brine'),strict=True):
            x = F(r['lc_output_'+b+'_t'])
            require(x==F(a[k]) and (F(a['d_'+k])==F(actual[t][k])-x if t in actual else
                    a['d_'+k]==''), 'Core level and differences')
        require(F(a['residual_t'])==F(a['total_t'])-sum(F(a[k+'_t']) for k in er.ROUTES),
                'Unassigned residual')
    compare = tables['editions.csv']
    require(len({(r['month'],r['report']) for r in compare})==len(compare)==210,'Every vintage')
    for rec in compare:
        row = actual[rec['month']]
        neq = 0
        for k in er.LABELS:
            if rec[k]:
                expected_gap = F(rec[k])-F(row[k])
                require(expected_gap==F(rec['d_'+k]),'Version difference')
                neq += bool(expected_gap)
            else:
                require(not rec['d_'+k], 'No imputation')
        require(neq==int(rec['different']),'Mismatch count')
    summary = {(a['period'],a['basis'],a['route']):a for a in tables['weights.csv']}
    require(len(summary)==len(tables['weights.csv'])==36, 'All declared weights')
    for label,(s,e) in v['config']['contrasts'].items():
        sample = [r for t,r in actual.items() if s<=t<=e]
        options = v['profiles'][label]
        ns = 0
        for a,b in zip(sample,sample[1:]):
            ds = int(b['sc_t'])-int(a['sc_t'])
            dr = sum(int(b[k])-int(a[k]) for k in ('mica_t','salt_t'))
            ns += ds*dr<0
        require(ns==options['opposite'],'Opposing signs')
        for field in ('output','denominator'):
            independent_profile(sample,field,options[field])
            for z in options[field]:
                entry = summary[label,field,z['route']]
                require((entry['start'],entry['end'])==(s,e) and
                        all(entry[k]==str(x) for k,x in z.items()), 'Weight table')
    print('Local cross-check: 47 rows -> 42 months, 210 version rows, 69 core months, '
          '36 share profiles with exact rational bounds')


class TestEmpiricalRoutes(unittest.TestCase):
    def test_certificate(self):
        v = er.validate(read(er.OUT))
        self.assertEqual(v['profiles']['all']['changes'],41)
        self.assertEqual(v['profiles']['joint']['opposite'],9)
        self.assertEqual(v['reconciliation']['missing']['recycle_pct'],42)

    def test_dropped_mismatch(self):
        v = read(er.OUT)
        v['reconciliation']['core_mismatch']['sc_t'] = []
        with self.assertRaises(ValueError):
            er.validate(v)

    def test_rational_corners(self):
        sample = [dict(sc_t=20+3*i,mica_t=38-2*i,salt_t=17+i,
                       sc_pct=25+i,mica_pct=30+i,salt_pct=53-i) for i in range(6)]
        for basis in ('output','denominator'):
            independent_profile(sample,basis,er.profile(sample,basis))

    def test_period_selection(self):
        plan = er.schedule()
        self.assertEqual(plan['2023-01'],'TH2310')
        self.assertEqual(plan['2023-09'],'TH2310B')
        self.assertEqual(plan['2026-02'],'TH2603')
        self.assertEqual(plan['2026-03'],'th0723')
        self.assertNotIn('2026-07',plan)

    def test_invalid_operating_rate(self):
        line = dict(sc_t=15,mica_t=21,salt_t=12,sc_pct=0,mica_pct=70,salt_pct=51)
        with self.assertRaises(ValueError):
            er.profile([line]*3,'denominator')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',nargs=2,type=Path,required=True)
    local(*parser.parse_args().local)
