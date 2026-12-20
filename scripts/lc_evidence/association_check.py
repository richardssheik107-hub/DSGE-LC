"""Match the association's production reports to unchanged prices without mixing vintages."""
import argparse
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np

from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     mapped, months, private_directory, read, require, rows, write_json)

NAME = 'lc_evidence_association_check_20261220.json'
OUT = VERIFY / NAME
SCOPE = HERE / 'association_check_scope.json'
CLOCK = VERIFY / 'lc_evidence_outlook_20261220.json'
REF = ROOT / 'references' / NAME
FILES = [Path(__file__).resolve(), SCOPE, REF, CLOCK]


def records(folder=None):
    plan = read(SCOPE)
    data = read(REF)['rows']
    require([r['month'] for r in data] == months(plan['start'],plan['end']), 'Release coverage')
    for r in data:
        m = r['month']
        require(date.fromisoformat(r['page']).isoformat()[:7]>m and r['url'].startswith('https://'), 'Dating')
        require(r['total']>0 and r['pct']>-100, 'Output domain')
        z = [r[k] for k in ('jiangxi','sichuan','qinghai')]
        require(all(v is None for v in z) if m=='2025-01' else min(z)>0 and sum(z)<=r['total'], 'Region')
        require(bool(r['archive'])==bool(r['html_sha256']), 'Archive status')
        if folder and r['archive']:
            p = folder/r['archive']
            require(digest(p)==r['html_sha256'] and read(p.with_suffix('.json'))['url']==r['url'], 'Original')
    return data


def centered(v):
    a = np.asarray(v,dtype=float)
    require(a.ndim==1 and np.isfinite(a).all(), 'Series')
    return a-a.mean()


def coef(x,y):
    a,b = centered(x),centered(y)
    s = np.linalg.norm(a)*np.linalg.norm(b)
    require(s>0, 'Undefined correlation')
    return float(a@b/s)


def bounds(x,a,b):
    p = centered(x)
    scale = np.linalg.norm(p)*np.linalg.norm(centered(a))
    require(scale>0, 'Undefined reference')
    ends = p*np.stack([a,b])/scale
    return [float(ends.min(axis=0).sum()),float(ends.max(axis=0).sum())]


def checked(panel,levels=False):
    def col(k):
        return np.array([r[k] for r in panel])
    x = col('real')
    a,y,b = col('adjacent' if levels else 'association'),col('first'),col('book')
    n = len(x)
    stats = {}
    influence = []
    for k,v in (('other',a),('first',y),('book',b)):
        t = dict(r=coef(x,v))
        for num in (1,2):
            tests = []
            for left in combinations(range(n),num):
                keep = np.ones(n,dtype=bool)
                keep[list(left)] = False
                z = coef(x[keep],v[keep])
                tests.append(z)
                influence.append(dict(version=k,omit='|'.join(panel[j]['month'] for j in left),r=z))
            t['omit'+str(num)] = [min(tests),max(tests)]
        stats[k] = t
    out = dict(n=n,results=stats,corr_reports=coef(a,y),opposite=int(np.sum(a*y<0)),
               bounds=bounds(x,a,y))
    if all(r['forecast'] is not None for r in panel):
        f = col('forecast')
        p = centered(x)
        tests = {}
        for k,z in (('first',y),('other',a),('book',b)):
            s = np.linalg.norm(p)*np.linalg.norm(centered(z))
            pred = float(p@centered(f)/s)
            err = float(p@centered(z-f)/s)
            close(pred+err,stats[k]['r'])
            tests[k] = dict(r=coef(f,z),forecast=pred,deviation=err,
                mae_pp=float(abs(np.expm1(z)-np.expm1(f)).mean()*100),
                flat_pp=float(abs(np.expm1(z)).mean()*100))
        out['comparison'] = tests
    return out,influence


def validate(v):
    check_hashes(v,FILES)
    src = records()
    require(v['html']==sum(bool(r['archive']) for r in src)==6, 'Disclosure')
    require(list(v['panels'])==read(SCOPE)['panels'], 'Subsets')
    for (k,t),n in zip(v['panels'].items(),[17,11,10,16,15],strict=True):
        require(t['n']==n and 0<=t['opposite']<=n, 'Coverage')
        for ver,r in t['results'].items():
            require(-1<=r['r']<=1 and all(-1<=r[a][0]<=r[a][1]<=1 for a in ['omit1','omit2']), 'Ranges')
            if ver=='other':
                require(t['bounds'][0]-1e-10<=r['r']<=t['bounds'][1]+1e-10, 'Common scale')
            if k=='outlook_overlap':
                w = t['comparison'][ver]
                close(w['forecast']+w['deviation'],r['r'])
    return v


def run(lab,folder,out):
    data = records(lab)
    src = mapped(rows(folder/'clock.csv',read(CLOCK)['local_sha256']['clock.csv']),'month')
    panel = []
    for i,d in enumerate(data):
        r = src[d['month']]
        pred = np.log1p((float(r['low'])+float(r['high']))/200) if r['low'] else None
        panel.append(dict(month=d['month'],direct='www.cnmn.com.cn/' in d['url'],real=float(r['real']),
            first=np.log1p(float(r['actual_pct'])/100),book=float(r['book']),forecast=pred,
            association=np.log1p(d['pct']/100),adjacent=np.log(d['total']/data[i-1]['total']) if i else None,
            article=d['url'],smm=r['actual_url']))
    require([r['month'] for r in panel if r['forecast'] is not None]==months('2024-05','2025-03'),'Outlook')
    panels = {}
    details = []
    for k,p in zip(read(SCOPE)['panels'],[panel,panel[:11],[r for r in panel if r['direct']],panel[1:],panel[:-2]],strict=True):
        panels[k],detail = checked(p,k=='levels')
        details.extend(dict(panel=k,**a) for a in detail)
    rec = validate(dict(sha256_lf=fingerprints(FILES),html=sum(bool(r['archive']) for r in data),
        reversals=[r['month'] for r in panel[1:] if r['adjacent']*r['association']<0],panels=panels))
    return finish(private_directory(out),rec,{'monthly.csv':panel,'deletions.csv':details})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('lab','folder','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--publish',action='store_true')
    opt = vars(p.parse_args())
    publish = opt.pop('publish')
    if any(opt.values()):
        require(all(opt.values()), 'Original inputs')
        v = run(**opt)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Full run required')
        v = validate(read(OUT))
    print(v['reversals'])
    for k,t in v['panels'].items():
        print(k,t['n'],t['opposite'],*[round(r['r'],4) for r in t['results'].values()],t['bounds'])
