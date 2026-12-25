"""#435. Matched active-line and utilization comparisons."""
import argparse
from pathlib import Path

import numpy as np

from . import live_running_lines as s
from .live_paired_public import redact
from .record import (ROOT, read, rows, require, check_hashes, fingerprints,
                     write_json)

h,P = s.h,s.P
FILES = [*s.FILES,Path(__file__).resolve()]
ARMS = [*s.OLD,*P['arms']]
DETAIL = ['operating','utilization','spodumene','mica','salt','sc_mix']
COLS = [s.FIELDS.index(k) for k in DETAIL]


def account(y,d,x):
    """Separable accounting errors, with signs preserved."""
    s.same(y[:,1],d[:,0]+d[:,1])
    s.same(x[:,1],x[:,4]+x[:,5])
    gap = x[:,COLS]-d
    norm = np.sum(d*d,axis=0)
    qq = y[:,1]@y[:,1]
    require(min(qq,norm.min())>0.,'Nonvanishing measured scales')
    a,b = gap[:,0],gap[:,1]
    parts = np.asarray([a@a,b@b,2.*(a@b)])/qq
    hit = (x[:,COLS]*d>0.).sum(0)
    score = np.sqrt(np.sum(gap**2,axis=0)/norm)
    s.same(parts.sum(),np.linalg.norm(x[:,1]-y[:,1])**2/qq)
    return dict(split=parts.tolist(),detail=score.tolist(),agree=hit.tolist())


def summarize(targets,windows,g,detail,model,hit):
    result = {}
    for label in P['windows']:
        mask = windows[label]
        y = targets['spot','close'][mask]
        group = dict(n=len(y),methods={},contrasts={},failed={})
        for arm,x in model.items():
            samples = x[mask]
            missing = ~np.isfinite(samples).all(1)
            group['failed'][arm] = int(missing.sum())
            if missing.any():
                continue
            main = h.compare(y,samples)
            data = account(y,detail[mask],samples)
            s.same(main['relative'][1]**2,sum(data['split']))
            alts = [h.compare(targets[c][mask],samples)['joint'] for c in h.ref.panel.SPOTS[1:]]
            group['methods'][arm] = dict(quote=main,other=alts,**data,
                    binding=int(hit[arm][mask].sum()),dates=int((hit[arm][mask]>0).sum()))
        for before,after in [('plan_only','capital_plan'),('capital_plan','common'),
                             ('common','routes'),('plan_only','routes')]:
            if {before,after}<=group['methods'].keys():
                delta = model[after][mask]-model[before][mask]
                s.same(delta[:,1],delta[:,4]+delta[:,5])
                diff = (model[after][mask][:,COLS]-detail[mask])**2
                old = (model[before][mask][:,COLS]-detail[mask])**2
                group['contrasts'][before+'_'+after] = dict(
                    rms=np.sqrt((delta**2).mean(0)).tolist(),
                    aligned=((delta*g[mask,None])>0.).sum(0).tolist(),
                    closer=(diff<old).sum(0).tolist(),
                    delete_wins=((old-diff).sum(0)>old-diff).sum(0).tolist())
        result[label] = group
    return result


def run(study,version,folder):
    (plan,targets,windows,_,g,_),_,detail = s.series(study,version)
    cases = []
    for key in P['cases']:
        home = folder/f'c{key}'
        r = read(home/'audit.json')
        check_hashes(r,s.FILES)
        require(r['index']==key,'Same case')
        table = rows(home/'decisions.csv',r['local_sha256']['decisions.csv'])
        require([(a['arm'],a['month']) for a in table]==[(k,m) for k in ARMS for m in s.DATES],
                'Panel order')
        models,hits = {},{}
        for arm in ARMS:
            yz = [u for u in table if u['arm']==arm]
            s.same([float(y['signal']) for y in yz],plan)
            s.same([float(y['capital']) for y in yz],0. if arm=='plan_only' else g)
            x = np.array([[float(y[k]) if y['passed']=='1' else np.nan for k in s.FIELDS] for y in yz])
            require(int(np.isfinite(x).all(1).sum())==r['tests'][arm]['targets'],'Complete dates')
            models[arm] = x
            hits[arm] = np.array([int(y['hits']) if y['passed']=='1' else -1 for y in yz])
        result = summarize(targets,windows,g,detail,models,hits)
        cases.append(dict(index=key,panels=result,checks=r['tests'],local_sha256=r['local_sha256']))
    return dict(sha256_lf=fingerprints(FILES),cases=cases,detail=DETAIL,fields=s.FIELDS)


def validate(r):
    check_hashes(r,FILES)
    reference = h.validate(read(h.OUT))
    require(r['detail']==DETAIL and r['fields']==s.FIELDS and [c['index'] for c in r['cases']]==P['cases'],
            'Coverage')
    for c in r['cases']:
        old = reference['cases'][c['index']]
        require(list(c['checks'])==ARMS and list(c['panels'])==P['windows'],'Precommitted design')
        for arm,a in c['checks'].items():
            require(a['checked']==1168*(a['tries']-a['exceptions']) and
                    a['tries']>=23>=a['targets']>=0 and a['solved']>=a['targets'],'All paths')
            if arm in s.OLD:
                require(a==old['tests'][arm],'Matched control')
        for key,w in c['panels'].items():
            n = w['n']
            require(n==old['scores'][key]['n'] and list(w['failed'])==ARMS,'Same months')
            for arm,num in w['failed'].items():
                require(0<=num<=n and (num==0)==(arm in w['methods']),'Whole-window rule')
                if num:
                    continue
                f = w['methods'][arm]
                if n==3 and set(f)=={'agree'}:
                    require(set(w)=={'n','methods','failed'} and len(f['agree'])==6 and
                            min(f['agree'])>=0 and max(f['agree'])<=3,'Short production calendar')
                    continue
                q = f['quote']
                require(max(f['agree'])<=n and len(f['detail'])==6 and 0<=f['dates']<=n and
                        f['dates']<=f['binding']<=6*f['dates'],'Physical counts')
                s.same(sum(f['split']),q['relative'][1]**2)
                s.same(np.linalg.norm(q['relative'])/2.,q['joint'])
                if arm in s.OLD:
                    expected = old['scores'][key]['methods'][arm]
                    if n==3 and set(expected)=={'agree'}:
                        s.same(expected['agree'],q['agree'])
                        continue
                    s.same(expected['relative'],q['relative'])
                    s.same(expected['alternatives'],f['other'])
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Private decisions')
    result = validate(run(args.study,args.version,args.dest))
    write_json(args.dest/'audit.json',result)
    if args.public:
        write_json(s.OUT,redact('running_lines',result))
