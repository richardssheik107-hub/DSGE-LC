"""#477. Amount of time variation that the residual inventory balance needs.

The historical lot component and the model-supported component are accounted for
separately. This is a retrospective feasibility calculation, not a policy.
"""
import argparse
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import live_route_split as route
from .record import (ROOT, VERIFY, read, rows, digest, require, fingerprints, check_hashes,
                     private_directory, write_json, finish)

split = route.split
src = split.src
DOC = ROOT / 'references/lc_evidence_delivery_balance_20261226.json'
OUT = VERIFY / DOC.name
require(digest(DOC, True) == '86a93b7469cf3b109a13befdea5effdbf3edc8ba17d19c98af86b38b69d43752',
        'Frozen #477 design')
P = read(DOC)
FILES = [*route.FILES, route.OUT, DOC, Path(__file__).resolve(),
         Path(__file__).with_name('delivery_balance_check.py')]
T, EPS = P['tonnes_tolerance'], P['positive_lower_months']
require((T, EPS) == (split.T, split.EPS), 'Unchanged numerical gates')
DOMAINS = (*P['support'], 'dated')
RULES = [*product(route.ROUTES, route.DIR), ('joint', 'free')]
LABELS = ('source', 'group', 'scope', 'route', 'direction', 'domain', 'test')


@dataclass(frozen=True)
class Sample:
    # lo and hi are inventory amounts, qlo and qhi are monthly production denominators.
    lo: np.ndarray
    hi: np.ndarray
    qlo: np.ndarray
    qhi: np.ndarray
    low_flow: np.ndarray
    high_flow: np.ndarray
    pos: np.ndarray
    split_at: int = split.POS

    def validate(self):
        require(self.low_flow.shape == self.high_flow.shape == (len(self.low_flow), 4)
                and (self.high_flow >= self.low_flow).all() and (self.low_flow >= 0).all(),
                'Two production envelopes for four routes')
        require(all(x.shape == self.pos.shape for x in (self.lo, self.hi, self.qlo, self.qhi))
                and 0 < self.pos[0] < self.pos[-1] < len(self.low_flow)
                and np.all(np.diff(self.pos) > 0) and np.all(self.hi >= self.lo)
                and np.all(self.qhi >= self.qlo) and self.lo.min() >= 0 and self.qlo.min() > 0,
                'Observed months, positive denominators, complete production')
        return self

    def matrix(self, flow):
        out = np.zeros((len(self.pos), 16))
        for age in (0, 1):
            birth = self.pos - age
            for after in (False, True):
                selected = (birth >= self.split_at) == after
                start = 8 * int(after) + age
                out[selected, start:start+8:2] = flow[birth[selected]]
        return out

    def replay(self, x, flow):
        rates = x.reshape(2, 4, 2)
        retained = np.zeros(len(flow)+1)
        for month, batch in enumerate(flow):
            retained[month:month+2] += batch @ rates[int(month >= self.split_at)]
        return retained[self.pos]


def limits(study, version):
    """No reweighting. Keep both series of measured ratios and ratios of means."""
    root = study/'实据校核_20261225'/('库存月数'+version)
    hashes = read(src.OUT)['local_sha256']

    def table(name):
        return rows(root/name, hashes[name])

    steel = [z for z in table('levels.csv') if z['survey']=='steel']
    require([x['month'] for x in steel] == src.DATES, 'Common calendar')
    qlo = np.array([min(float(z['output'])-float(z['half']), float(z['original'])-1.5) for z in steel])
    dates = np.array([i for i in range(1,24) if i != 9])
    forecasts = {(z['name'], z['method'], z['month']): z for z in table('forecasts.csv')}
    supports = table('support.csv')
    require(len(supports)==14 and len(forecasts)==616, 'Frozen forecast book')
    by_group = {}
    for g in src.GROUPS:
        chosen = [z for z in supports if g=='all' or int(z['dynamic'])]
        count = sum(int(z['branches']) for z in chosen)
        require((len(chosen), count)==((14,172032) if g=='all' else (4,16384)), 'All designs')
        own_low, full_low = (min(float(z[k]) for z in chosen) for k in ('lower','floor'))
        own_high, full_high = (max(float(z[k]) for z in chosen) for k in ('own_max','upper'))
        series = {}
        for kind, columns, lo, hi in [('own', ('own','own_means'),own_low,own_high),
                                       ('physical', ('physical','means'),full_low,full_high)]:
            values = np.array([[float(forecasts[z['name'],method,t][col]) for t in src.DATES]
                                for z,method,col in product(chosen, src.METHOD, columns)])
            require(values.min() >= lo-1.e-10 and values.max() <= hi+1.e-10,
                    'Ratio aggregation stays in its branch bounds')
            series[kind] = values
        require(np.all(series['own'] <= series['physical']+1.e-10), 'Nonnegative client stocks')
        combined = np.vstack(list(series.values()))
        bands = dict(legacy=(0.,full_high), custody=(own_low,full_high),
                     physical=(full_low,full_high), own=(own_low,own_high),
                     dated=(combined.min(0),combined.max(0)))
        # For a fixed client fraction every time difference is affine.
        # Maximal absolute variation is bounded by the larger endpoint variation.
        speeds = {k:float(np.max(np.abs(np.diff(a,axis=1))/np.diff(dates)))
                  for k,a in series.items()}
        speeds.update(legacy=max(speeds.values()),custody=max(speeds.values()))
        by_group[g] = bands, speeds
    return qlo, by_group


def cases(study, v):
    qlo, supports = limits(study,v)
    root = study/'实据校核_20261225'
    old = {}
    for name, endpoint in [('分线时变', route.OUT), ('分期留存核', split.OUT)]:
        expected = read(endpoint)['local_sha256']['bounds.csv']
        for z in rows(root/(name+v)/'bounds.csv', expected):
            if name=='分期留存核' and (z['h']!='2' or z['step']!='joint' or z['mode']!='routes'):
                continue
            k = z['source'],z['group'],z['scope'],z.get('route','joint'),z.get('direction','free')
            require(k not in old,'Unique historical key')
            old[k] = z
    for source,g,scope,mode,data,cap,_ in split.scenarios(study,v):
        if mode!='routes':
            continue
        low,high,q,lo,hi,pos = data
        require(np.array_equal(pos,[i for i in range(1,24) if i!=9]),'April level skipped only')
        sample = Sample(low,high,q if scope=='matched' else qlo,q,lo,hi,pos).validate()
        bands,speeds = supports[g]
        require(abs(bands['legacy'][1]-cap)<1.e-12, 'Unchanged upper limit')
        for line,direction in RULES:
            key = (source,g,scope,line,direction)
            yield key, sample, bands, speeds, old.pop(key)
    require(not old,'Every former case included')


def system(a, line, direction, band, test):
    """Free/common minimize allowed deviation d. Speed uses *no* such deviation."""
    n = len(a.pos)
    L,U = (np.broadcast_to(x,n) for x in band)
    require(test in ('free','common','speed') and np.all((0<=L)&(L<=U)),
            'Known balance test')
    Z = np.ones((n,1)) if test=='common' else np.eye(n)
    p = Z.shape[1]
    X = a.matrix(a.low_flow)/a.qlo[:,None]
    Y = a.matrix(a.high_flow)/a.qhi[:,None]
    zero = np.zeros(n)
    widen = zero if test=='speed' else -np.ones(n)
    bounds = [np.c_[X,Z,widen], np.c_[-Y,-Z,widen], np.c_[X,0*Z,zero],
              np.c_[np.zeros((n,16)),Z,zero],np.c_[np.zeros((n,16)),-Z,zero]]
    rhs = [a.hi/a.qlo,-a.lo/a.qhi,a.hi/a.qlo,U,-L]
    if test=='speed':
        D = np.diff(Z,axis=0)
        for sign in (-1.,1.):
            bounds.append(np.c_[np.zeros((n-1,16)),sign*D,-np.diff(a.pos)])
            rhs.append(np.zeros(n-1))
    # Each age-one rate is no larger than the same vintage's age-zero rate.
    stock = np.kron(np.eye(8),[[1.,0.],[-1.,1.]])
    bounds.append(np.c_[stock,np.zeros((16,p+1))])
    rhs.append(np.tile([1.,0.],8))
    if line!='joint':
        fixed = route.restrict(line,direction)[:,:16]
        bounds.append(np.c_[fixed,np.zeros((len(fixed),p+1))])
        rhs.append(np.zeros(len(fixed)))
    else:
        require(direction=='free','All four routes unrestricted')
    # With no lots and a choice satisfying the balance range, d <= max(U, I_lo/q_hi).
    # For speed, any feasible coverage is in [0,max(U)] and gaps are >= 1.
    box = np.r_[np.ones(16),np.full(p,max(U)),max(max(U),max(a.lo/a.qhi))]
    return np.vstack(bounds), np.concatenate(rhs), box


def run_lp(A, rhs, box, method='highs-ds'):
    cost = np.zeros(A.shape[1])
    cost[-1] = 1.
    tol = P['solver_tolerance']
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',
                                category=OptimizeWarning)
        opt = linprog(cost,A_ub=A,b_ub=rhs,bounds=(0,None),method=method,
                      options={'threads':1,'dual_feasibility_tolerance':tol,
                               'primal_feasibility_tolerance':tol,'ipm_optimality_tolerance':1.e-11})
    require(opt.success,'LP failure: '+str(opt.message))
    x = np.maximum(0.,opt.x)
    y = np.minimum(0.,opt.ineqlin.marginals)
    correction = np.maximum(0., A.T@y-cost)@box
    lower = max(0.,float(rhs@y-correction)-P['dual_buffer'])
    require(-1.e-9 <= x[-1]-lower < P['solver_gap'] and max(A@x-rhs)<1.e-9
            and max(x-box)<1.e-8,'Bounded primal and corrected dual')
    return x, y, lower


def solve(a, line, direction, band, test):
    L,U = band
    A,rhs,box = system(a,line,direction,band,test)
    x,y,floor = run_lp(A,rhs,box)
    along = x[16:-1]
    low,high = (a.replay(x[:16],z) for z in (a.low_flow,a.high_flow))
    require(max(low-a.hi) <= T, 'Lots cannot be negative or consume negative model inventory')
    deviation = max(0.,float(np.max((a.lo-high)/a.qhi-along)),
                    float(np.max(along-(a.hi-low)/a.qlo)))
    zero_error = max(0.,float(np.max(low+a.qlo*along-a.hi)),float(np.max(a.lo-high-a.qhi*along)))
    if test=='speed':
        require(zero_error<=T,'No extra stock in speed calculation')
        value = float(np.max(np.abs(np.diff(along))/np.diff(a.pos)))
        zero = value<=1.e-10
    else:
        value,zero = deviation,zero_error<=T
    require(-1.e-9 <= value-floor < EPS and abs(x[-1]-value)<EPS,
            'Direct optimum and lower bound')
    x[-1] = value
    require(max(A@x-rhs) <= 1.e-9 and np.all(along >= np.asarray(L)-1.e-10)
            and np.all(along <= np.asarray(U)+1.e-10),'Replayed coverage and balances')
    if test!='speed':
        require(np.max(low+a.qlo*np.maximum(0.,along-value)-a.hi)<=T and
                np.max(a.lo-high-a.qhi*(along+value))<=T,'Widened balance in tonnes')
    status = 'positive' if floor>EPS else 'zero' if zero else 'open'
    return dict(status=status,upper=value,lower=floor,primal=json.dumps(x.tolist()),
                dual=json.dumps(y.tolist()))


def run_tests(k, a, bands, speeds, old):
    line,direction = k[-2:]
    tests = {}
    for domain in DOMAINS:
        sub = {}
        fixed = bands[domain]
        for name in ('free','common','speed'):
            if name!='free' and domain=='dated':
                continue
            if name=='speed' and sub['free']['status']!='zero':
                continue
            answer = solve(a,line,direction,fixed,name)
            if domain=='legacy' and name=='free':
                require(answer['status']==dict(possible='zero',excluded='positive',open='open')[old['status']]
                        and abs(answer['upper']-float(old['upper']))<EPS,'Original #476/#476b minimum')
            if name=='common':
                require(answer['upper']+EPS>=sub['free']['lower'],'Constant balance nested')
            if name=='speed':
                require(answer['status']!='zero' or sub['common']['status']!='positive','Speed zero')
                require(answer['status']!='positive' or sub['common']['status']!='zero','Constant case')
            sub[name]=answer
            yield dict(zip(LABELS,(*k,domain,name)),**answer,
                       benchmark=speeds[domain] if name=='speed' else '')
        tests[domain]=sub
    for less,more in [('legacy','custody'),('custody','own'),('custody','physical'),('custody','dated')]:
        for name,ans in tests[more].items():
            require(name in tests[less] and ans['upper']+EPS>=tests[less][name]['lower'],
                    'Subset of former coverage choices')

def interval(z):
    """Small rounded groups only, in days of 30-day production."""
    if not z:
        return []
    return [math.floor(300*min(float(r['lower']) for r in z))/10,
            math.ceil(300*max(float(r['upper']) for r in z))/10]


def aggregate(ledger):
    result = []
    for domain,(line,direction) in product(DOMAINS,RULES):
        selection = [z for z in ledger if (z['domain'],z['route'],z['direction'])==(domain,line,direction)]
        def subset(test):
            return [z for z in selection if z['test']==test]
        common,free,speed = map(subset,('common','free','speed'))
        def counts(data):
            return [sum(z['status']==k for z in data) for k in ('zero','positive','open')]
        above = sum(float(z['lower'])>float(z['benchmark'])+EPS for z in speed)
        result.append(dict(domain=domain,route=line,direction=direction,free=counts(free),
                           common=counts(common),speed=counts(speed),above=above))
    return result


def ranges(ledger):
    # Do not report month-specific minima or small-cell speed estimates.
    result = []
    for d in DOMAINS:
        pool = [z for z in ledger if z['domain']==d]
        free,common,speed = [[z for z in pool if z['test']==k] for k in ('free','common','speed')]
        ok = [z for z in free if z['status']=='zero']
        benchmarks = [{'lower':z['benchmark'],'upper':z['benchmark']} for z in speed]
        rate = lambda rows0: interval(rows0) if len(rows0)>=8 else []
        result.append(dict(domain=d,free_days=rate(free),common_days=rate(common),
                           speed_days=rate(speed),benchmark_days=rate(benchmarks),
                           zero_by_layer=[sum(z['group']==g for z in ok) for g in src.GROUPS],
                           zero_by_scope=[sum(z['scope']==s for z in ok) for s in split.prior.SCOPES]))
    return result


def validate(r):
    check_hashes(r,FILES)
    route.validate(read(route.OUT))
    require(set(r)=={'id','sha256_lf','cases','checks','local_sha256','audit','ranges'}
            and r['id']==477 and len(r['cases'])==65
            and set(r['local_sha256'])=={'balances.csv','lifetime.csv'}
            and all(len(bytes.fromhex(h))==32 for h in r['local_sha256'].values()),
            'Portable receipt, no dated arrays')
    require(set(r['audit'])=={'replicated','agreement','tonnes'}
            and r['audit']==dict(replicated=104,agreement=True,tonnes=True),'Independent checks')
    total,by_key = 0,{}
    for z,(d,(line,direction)) in zip(r['cases'],product(DOMAINS,RULES),strict=True):
        require(set(z)=={'domain','route','direction','free','common','speed','above'} and
                (z['domain'],z['route'],z['direction'])==(d,line,direction),'Grouped cases')
        for k in ('free','common','speed'):
            n = 8 if k=='free' else (0 if d=='dated' else 8 if k=='common' else z['free'][0])
            require(len(z[k])==3 and sum(z[k])==n and all(type(i) is int and 0<=i<=n for i in z[k]),
                    'Case counts')
            total += n
        require(type(z['above']) is int and 0<=z['above']<=z['speed'][1]
                and z['common'][0]<=z['free'][0]+z['free'][2] and
                (d=='dated' or z['speed'][0]<=z['common'][0]+z['common'][2]),
                'Flexibility and fixed series')
        by_key[d,line,direction] = z
    for line,direction in RULES:
        for a,b in [('legacy','custody'),('custody','own'),('custody','physical'),('custody','dated')]:
            for k in ('free','common'):
                wide,narrow = by_key[a,line,direction][k],by_key[b,line,direction][k]
                require(narrow[0]<=wide[0]+wide[2],'Coverage subset')
    for group,domain in zip(r['ranges'],DOMAINS,strict=True):
        require(set(group)=={'domain','free_days','common_days','speed_days','benchmark_days',
                             'zero_by_layer','zero_by_scope'} and group['domain']==domain,
                'Coverage summary keys')
        n = sum(by_key[domain,l,d]['free'][0] for l,d in RULES)
        for k in ('zero_by_layer','zero_by_scope'):
            require(len(group[k])==2 and sum(group[k])==n and
                    all(type(x) is int and 0<=x<=52 for x in group[k]),'Paired partitions')
        for k in ('free','common','speed','benchmark'):
            z = group[k+'_days']
            expected = (k=='free' or (domain!='dated' and (k=='common' or n>=8)))
            require((not expected and z==[]) or (expected and len(z)==2 and 0<=z[0]<=z[1]
                    and all(math.isfinite(x) and round(x,1)==x for x in z)),'Coarse group range')
    require(total==r['checks'],'All primal and dual pairs')
    return r


def compute(study,version):
    import sys
    from . import delivery_balance_check as check
    route.validate(read(route.OUT))
    ledger,proofs = [],[]
    for k,a,bands,speeds,old in cases(study,version):
        for z in run_tests(k,a,bands,speeds,old):
            ref = check.check(a,*k[-2:],bands[z['domain']],z['test'],z,sys.modules[__name__])
            ledger.append(z)
            proofs.append({**{key:z[key] for key in LABELS},**ref})
    require(len({tuple(z[k] for k in LABELS) for z in ledger})==len(ledger)==len(proofs),
            'Unique registered comparisons')
    record = dict(id=477,sha256_lf=fingerprints(FILES),checks=len(ledger),cases=aggregate(ledger),
                  ranges=ranges(ledger),
                  audit=dict(replicated=104,agreement=True,tonnes=True))
    return record, {'balances.csv':ledger,'lifetime.csv':proofs}


def audit(study=None, a=None, b=None):
    r = validate(read(OUT))
    if study is not None:
        route.audit(study)
        require(a.resolve()!=b.resolve(),'Two distinct balance archives')
        for v,folder in zip(('A','B'),(a,b),strict=True):
            require(not folder.resolve().is_relative_to(ROOT) and read(folder/'audit.json')==r,
                    'Private certificate')
            tables = [rows(folder/k,r['local_sha256'][k]) for k in ('balances.csv','lifetime.csv')]
            require(aggregate(tables[0])==r['cases'] and ranges(tables[0])==r['ranges']
                    and len(tables[0])==len(tables[1])==r['checks'],
                    'Agreement with published aggregates')
            for i,j in zip(*tables,strict=True):
                require(all(i[k]==j[k] for k in LABELS) and float(j['max_gap'])<EPS
                        and float(j['tonnes'])<=T and abs(float(j['optimum'])-float(i['upper']))<EPS,
                        'Corresponding independent checks')
    return dict(checks=r['checks'],private=study is not None)


def run(study,v,dest,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and (match is not None)==(v=='B')
            and (not publish or match is not None),'Fresh private A and B before publication')
    result,tables = compute(study,v)
    final = validate(finish(private_directory(dest),result,tables))
    if match:
        require(not match.resolve().is_relative_to(ROOT) and match.resolve()!=dest.resolve()
                and read(match/'audit.json')==final and all(digest(match/k)==h
                for k,h in final['local_sha256'].items()),'Both archives must agree')
        if publish:
            if OUT.exists():
                require(read(OUT)==final,'Do not replace existing evidence')
            else:
                write_json(OUT,final)
    print('Verified',v,final['checks'],'paired LPs')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    run(args.study,args.version,args.dest,args.match,args.public)
