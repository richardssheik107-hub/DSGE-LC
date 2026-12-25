"""#437. Use the lagged basis and published plan without substituting a state."""
import argparse
from pathlib import Path

import numpy as np

from . import live_internal_plan as inner, live_scale_decision as h
from .live_paired_public import redact
from .record import (ROOT, VERIFY, read, require, rows, check_hashes, fingerprints,
                     private_directory, finish, write_json, months)

DOC = ROOT/'references/lc_evidence_live_dated_signals_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*inner.FILES,inner.OUT,*h.FILES,h.OUT,DOC,Path(__file__).resolve()]))
market = h.ref.plan.news
QUOTES = h.ref.panel.SPOTS
DATES = months('2024-07','2026-06')
same = inner.same


def inputs(study,version):
    plan,targets,windows,*_ = h.inputs(study,version)
    root = study/'实据校核_20261225'
    def load(tag,mod,file):
        r = read(mod.OUT)
        check_hashes(r,mod.FILES)
        return rows(root/(tag+version)/file,r['local_sha256'][file])
    past = [z for z in load('曲线',market.curve,'strip.csv') if z['month'] in DATES and z['rank']=='10']
    notice = [z for z in load('排产',market.plan,'issues.csv') if z['target'] in DATES[1:]]
    require([z['month'] for z in past]==DATES and [z['target'] for z in notice]==DATES[1:],
            'Exact monthly joins')
    for i,p in enumerate(notice):
        prev,now = past[i:i+2]
        require(prev['day']<p['forecast'][:10]<=now['day']<p['release'][:10] and
                (p['forecast'][:10]<now['day'])==windows['early'][i] and
                prev['code1']==now['code0'] and prev['code2']==now['code1'],'Announcement clock')
        same(plan[i],np.log(float(p['planned'])/float(p['prior'])))
    lag = {}
    for q in QUOTES:
        base = np.array([np.log(float(x[q[1]+'1'])/float(x[q[0]])) for x in past])
        same(base[1:],targets[q][:,3])
        lag[q] = base[:-1].copy()
    return plan,lag,windows,targets


def infer(z,plan,lag,method,widths):
    """Only predetermined parent observations enter the history weights."""
    a,b = widths
    require(method in P['conditions'] and len(plan)==len(lag) and min(a,b)>0.,'Signal setup')
    kernel = np.zeros((len(lag),len(z)))
    if method in ('survey','both','physical_both'):
        x = z[:,int(method=='physical_both')]
        kernel += ((plan[:,None]-x)/a)**2
    if method in ('basis','both','physical_both'):
        kernel += ((lag[:,None]-z[:,2])/b)**2
    w = np.exp(-.5*(kernel-kernel.min(1,keepdims=True)))
    w /= w.sum(1,keepdims=True)
    require(w.min()>0. and np.isfinite(w).all(),'No truncated parents')
    same(w.sum(1),1.)
    values = w@z
    same(values[:,3],values[:,2]+values[:,7]-values[:,8])
    ess = 1./(w*w).sum(1)
    return values,ess


def scores(targets,y,n):
    require(len(y)==len(targets)>=3 and y.shape[1]==4,'Complete comparison')
    v = h.compare(targets,y)
    if n==3:
        return dict(n=n,agree=v['agree'])
    v['without_q'] = float(np.linalg.norm(np.asarray(v['relative'])[[0,2,3]])/np.sqrt(3.))
    return v


def compare(y,x,ess):
    ans = scores(y,x[:,3:7],len(y))
    if len(y)>3:
        ans.update(ess_min=float(ess.min()),ess_avg=float(ess.mean()))
    return ans


def summarize(plan,lag,windows,targets,z,tag,table):
    primary = QUOTES[0]
    mask = windows['early']
    r = dict(parents=len(z),scores={},sensitivity=[],alternatives={})
    for method in P['conditions']:
        x,ess = infer(z,plan,lag[primary],method,P['sensitivity'][0])
        scores_by_date = {}
        for label in P['windows']:
            m = windows[label]
            scores_by_date[label] = compare(targets[primary][m],x[m],ess[m])
        r['scores'][method] = scores_by_date
        for i,date in enumerate(DATES[1:]):
            table.append(dict(case=tag,month=date,method=method,early=int(mask[i]),ess=ess[i],
                         **dict(zip(inner.FIELDS[:10],x[i,:10],strict=True))))
        other = []
        for q in QUOTES[1:]:
            new,n = infer(z,plan,lag[q],method,P['sensitivity'][0])
            if method in ('none','survey'):
                same(x,new)
            other.append(compare(targets[q][mask],new[mask],n[mask]))
        r['alternatives'][method] = other
    for width in P['sensitivity']:
        sub = {}
        for method in P['conditions']:
            x,ess = infer(z,plan,lag[primary],method,width)
            sub[method] = compare(targets[primary][mask],x[mask],ess[mask])
        r['sensitivity'].append(sub)
    return r


def run(study,version):
    r = inner.validate(read(inner.OUT))
    directory = study/'实据校核_20261225'/('内生排产'+version)
    require(read(directory/'audit.json')==r,'Source receipt')
    g,b,w,y = inputs(study,version)
    cases,table = {},[]
    for mode in inner.P['modes']:
        for d,j in inner.P['layers']:
            tag = inner.table_key(mode,d,j)
            z = inner.load(directory,r,mode,d,j)
            cases[tag] = summarize(g,b,w,y,z,tag,table)
    reference = read(h.OUT)['cases'][0]['scores']
    notice = {}
    for label in P['windows']:
        if label=='before_month':
            continue
        x = y[QUOTES[0]][w[label],1]
        notice[label] = float(np.linalg.norm(g[w[label]]-x)/np.linalg.norm(x))
        same(notice[label],reference[label]['bench']['notice'])
    return dict(sha256_lf=fingerprints(FILES),cases=cases,direct=notice),table

def validate(d):
    check_hashes(d,FILES)
    r = inner.validate(read(inner.OUT))
    require(list(d['cases'])==list(r['layers']),'All horizons')
    for name,q in d['cases'].items():
        n = r['layers'][name]['statistics']['n']
        require(q['parents']==n and len(q['sensitivity'])==5 and
                list(q['scores'])==P['conditions'],'All methods')
        for m,groups in q['scores'].items():
            require(list(groups)==P['windows'] and groups['early']==q['sensitivity'][0][m]
                    and len(q['alternatives'][m])==3,'Accounting')
            require(set(groups['before_month'])=={'n','agree'} and groups['before_month']['n']==3,
                    'Only pre-month counts')
            for s in [v for k,v in groups.items() if k!='before_month']+q['alternatives'][m]+[
                            u[m] for u in q['sensitivity']]:
                if m=='none' and set(s)=={'n','coarse'}:
                    require(s['n'] in (13,9,15) and s['coarse']==round(s['coarse'],2),
                            'Rounded constant benchmark')
                    continue
                same(np.linalg.norm(s['relative'])/2.,s['joint'])
                same(np.linalg.norm(np.array(s['relative'])[[0,2,3]])/np.sqrt(3.),s['without_q'])
                require(1.-1.e-9<=s['ess_min']<=s['ess_avg']+1.e-9<=n+1.e-8,
                        'Effective parent count')
            if m=='none':
                same(groups['early']['ess_min'],n)
    return d


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT),'Private output')
    result,table = run(a.study,a.version)
    validate(result)
    finish(private_directory(a.dest),result,{'diagnostics.csv':table})
    if a.public:
        write_json(OUT,redact('dated_signals',result))
