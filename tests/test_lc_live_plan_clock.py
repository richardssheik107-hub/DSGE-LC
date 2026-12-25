"""Independent daily archive reconstruction for #433 plus portable interval tests."""
import argparse
from copy import deepcopy
from datetime import date,timedelta
from math import log
from pathlib import Path
from statistics import correlation,covariance,stdev
import unittest

from scripts.lc_evidence import live_plan_clock as src
from scripts.lc_evidence.record import digest,mapped,months,read,require,rows


class PlanClock(unittest.TestCase):
    def test_strict_and_weekend(self):
        dates = ['2025-03-'+s for s in ('06','07','10','11','12','13')]
        for time in ('00:00','14:00','23:59'):
            self.assertEqual(src.segment(dates,'2025-03-10 '+time,dates[0],dates[-1]),
                             [dates[0],dates[1],dates[3],dates[-1]])
        self.assertEqual(src.segment(dates,'2025-03-09',dates[0],dates[2]),
                         [dates[0],dates[1],dates[2],dates[2]])
        self.assertEqual(src.split([10,11,12,12])['after'],0)

    def test_cutoff(self):
        d = ['2025-03-'+s for s in ('10','11','12','13')]
        self.assertEqual(src.segment(d,d[2],d[0],d[2]),[d[0],d[1],None,d[2]])
        x = src.split([100,103,None,105])
        self.assertIsNone(x['after'])
        self.assertIsNone(x['across'])
        self.assertAlmostEqual(x['total'],x['before']+x['unresolved'])
        with self.assertRaises(ValueError):
            src.decompose([x]*3,'plan')
        with self.assertRaises(ValueError):
            src.segment(d,d[3],d[0],d[2])

    def test_normalization(self):
        # Even a contribution larger than one is valid if other legs offset it.
        ledger = [dict(plan=v,before=2*v,across=-v,after=0,total=v,unresolved=None) for v in range(4)]
        self.assertEqual(src.decompose(ledger,'plan'),dict(before=2.,across=-1.,after=0.,total=1.))
        with self.assertRaises(ValueError):
            src.decompose(ledger,'after')

    def test_missing_settlement(self):
        one = dict(o=10,h=12,l=9,c=11,p=10,v=50,s=0)
        raw = {'LC':{'d':one}}
        self.assertIsNone(src.inspect_bar(raw,'d','LC',False)['settle'])
        with self.assertRaises(ValueError):
            src.inspect_bar(raw,'d','LC',True)
        self.assertEqual(one['s'],0)
        one['s'] = 14
        self.assertFalse(src.inspect_bar(raw,'d','LC',True)['in_range'])

    def test_release(self):
        cert = src.validate(read(src.OUT))
        self.assertEqual(len(cert['comparisons']),36)
        self.assertEqual(sum(r['n'] for r in cert['comparisons']),504)
        bad = deepcopy(cert)
        bad['comparisons'][0]['estimate']['after']+=.01
        with self.assertRaises(ValueError):
            src.validate(bad)


def same(a,b):
    require(abs(float(a)-float(b))<2e-12,'Independent number failed')


def rebuild(study,v,folder):
    from tests.test_lc_emp_steel_timing import reconstruct
    from tests.test_lc_live_plan import source_levels
    markets = study/'真实校准_20261225'
    contracts,dates = reconstruct(markets)
    issues = mapped(rows(folder.parent/('排产'+v)/'issues.csv'),'target')
    raw = source_levels(study,issues)
    data = mapped(rows(markets/('工艺'+v)/'routes.csv'),'month')
    q = {t:sum(float(z[k+'_t']) for k in ('sc','mica','salt')) for t,z in data.items()}
    tape = rows(folder/'segments.csv')
    private = {(r['month'],r['quote']):r for r in tape}
    require(len(tape)==len(private)==46,'All monthly observations')
    flags,records = set(),[]
    for t in months('2024-08','2026-06'):
        start = date.fromisoformat(t+'-01')
        prev = (start-timedelta(days=1)).isoformat()[:7]
        code = 'LC'+(start+timedelta(days=32)).strftime('%y%m')
        dt = raw[t]['f'][:10]
        i,j = [[d for d in dates if d.startswith(m)][9] for m in (prev,t)]
        span = [d for d in dates if i<=d<=j]
        b = max(d for d in span if d<dt)
        a = min((d for d in span if d>dt),default='')
        require(bool(a)==(dt<j) and dt<=j,'Usability')
        bars = contracts[code]
        for d in span:
            require(float(bars[d]['v'])>0 and float(bars[d]['p'])>0,'Active contract')
        bad = {d for d in span if not float(bars[d]['l'])<=float(bars[d]['s'])<=float(bars[d]['h'])}
        flags.update((t,code,d) for d in bad)
        ends = bool(bad & {i,b,a,j})
        for mark in ('close','settle'):
            z = private[t,mark]
            require([z[k] for k in ('d0','b','a','d','contract','forecast')]==[i,b,a,j,code,raw[t]['f']] and
                    int(z['bad_end'])==ends and int(z['outside'])==len(bad),'Independent days or exclusion')
            value = {d:log(float(bars[d][mark[0]])) for d in (i,b,a,j) if d}
            plan = log(raw[t]['p'])-log(raw[t]['prior'])
            primary = log(q[t])-log(q[prev])
            vals = dict(plan=plan,primary_after=primary,before=value[b]-value[i],total=value[j]-value[i])
            if not a:
                require(z['across']==z['after']==z['a_price']=='','No look-ahead')
                vals['unresolved']=value[j]-value[b]
            else:
                vals.update(across=value[a]-value[b],after=value[j]-value[a])
                records.append(dict(month=t,quote=mark,initial=t<'2025-10',all=True,
                                    clean_endpoints=not ends,clean_daily=not bad,**vals))
            for field,x in vals.items():
                same(x,z[field])
    require(flags=={(z['month'],z['contract'],z['day']) for z in rows(folder/'exceptions.csv')},
            'Independent exceptions')
    return records


def independent(data,signal):
    x = [r[signal] for r in data]
    y = [r['total'] for r in data]
    c = {'total':correlation(x,y)}
    for k in ('before','across','after'):
        c[k] = covariance(x,[r[k] for r in data])/(stdev(x)*stdev(y))
    return c


def local(study):
    cert = src.validate(read(src.OUT))
    for v in ('A','B'):
        folder = study/'实据校核_20261225'/('公告同约'+v)
        detail = dict(**read(folder/'audit.json'),replicas=['A','B'])
        projected = src.redact('plan_clock',detail)
        if projected['sha256_lf']!=cert['sha256_lf']:
            from scripts.lc_evidence.live_release_lineage import audit, key
            old = audit()['numerical']
            import hashlib, json
            whole = json.dumps(detail,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
            require(hashlib.sha256(whole.encode('utf8')).hexdigest()==old[key('plan_clock')],
                    'Historical source ledger')
            projected['sha256_lf'] = cert['sha256_lf']
        require(projected==cert,'Ledger identity')
        for f,h in cert['local_sha256'].items():
            require(digest(folder/f)==h,'Local file digest')
        data = rebuild(study,v,folder)
        fields = ('group','sample','quote','signal')
        omitted = rows(folder/'deletions.csv')
        drops = {tuple(r[k] for k in fields)+ (r['omitted'],):r for r in omitted}
        require(len(omitted)==len(drops)==504,'All replicates')
        for item in detail['comparisons']:
            key = tuple(item[k] for k in fields)
            group,sample,quote,signal = key
            obs = [r for r in data if r[sample] and r['quote']==quote and
                   (group=='early' or r['initial']==(group=='initial'))]
            require(len(obs)==item['n'],'Full sample')
            values = independent(obs,signal)
            checks = []
            for r in obs:
                subset = [s for s in obs if s['month']!=r['month']]
                ans = independent(subset,signal)
                row = drops.pop(key+(r['month'],))
                for k,num in ans.items():
                    same(num,row[k])
                checks.append(ans)
            for k,value in values.items():
                same(value,item['estimate'][k])
                same(min(z[k] for z in checks),item['leave_one'][k][0])
                same(max(z[k] for z in checks),item['leave_one'][k][1])
        require(not drops,'No unchecked deletion')
        print(v,'independent raw quotes, dates, signals, 36 decompositions and 504 omissions verified')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    local(cli.parse_args().study)
