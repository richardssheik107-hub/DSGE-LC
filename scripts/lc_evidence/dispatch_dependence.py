"""#811. Does the dependence implied by the same D tree improve its joint score?"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import (dispatch_sequence_release as seq, dispatch_forecast_release as origin,
               dispatch_dependence_scores as law, dispatch_dependence_check as check)
from .record import ROOT, require, read, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_dependence_20261229.json'
PUBLIC = ROOT/'docs/validation'/REG.name
FILES = list(dict.fromkeys([*seq.FILES,seq.PUBLIC,*origin.FILES,origin.PUBLIC,
                            Path(law.__file__).resolve(),Path(check.__file__).resolve(),
                            REG,Path(__file__).resolve()]))
DAYS = seq.DAYS
EPS = law.EPS
canonical = origin.canonical


def signature():
    return canonical(fingerprints(FILES))


def previous(d):
    return seq.obs.quarter.previous(d)


def verified(base,root,edition):
    """Generate #708 without reading another mechanism's archives."""
    data = origin.src.load(root.parent,edition)
    actual = seq.obs.targets(base,root)
    require(tuple(data['dates'])==DAYS and tuple(seq.rows.MARKET)==origin.src.MARKET,
            'Same units, quote dates and order')
    truth = np.stack([actual[k] for k in seq.rows.MARKET],axis=1)
    require(np.array_equal(data['actual'],truth), 'Two independent target sources')
    starts = seq.pairs()
    solve = seq.market.solve
    stream = solve.s.inputs.generate(base,root,solve.s.RULE,edition,0,1)
    checks, pairs = [], []
    for i,day in enumerate(DAYS):
        items = []
        for k in range(8):
            d,index,j,t,(x,v),seal = next(stream)
            require((d,index,j)==(day,k,2 if d=='2026-03' else 1),'Same openings, order and depth')
            if i in starts:
                with solve.s.model.model.installed(t,'both'):
                    items.append(seq.rows.extract(t,x,v,j))
        if i not in starts:
            continue
        raw = {key:np.concatenate([z[key] for z in items]) for key in seq.rows.FIELDS}
        obs = {key:v[i:i+2] for key,v in actual.items()}
        checks.append(seq.score(raw,obs))
        path = np.stack([raw[key] for key in seq.rows.MARKET],axis=-1)
        require(path.shape==(4096 if d=='2026-03' else 512,2,4) and
                np.max(abs(path[:,0]-np.repeat(data['branches'][i],8,axis=0)))<=EPS,
                'Original four variables in authenticated branch order')
        x = law.cumulative(path).reshape(-1,8,8,2,4)
        y = law.cumulative(truth[i:i+2])
        require(np.max(abs(x[:,:,:,1,1].ravel()-np.log(raw['q'][:,1]/raw['prev_q'][:,0])))<=EPS
                and np.max(abs(x[:,:,:,1,2].ravel()-np.log(raw['physical'][:,1]/raw['prev_physical'][:,0])))<=EPS,
                'Common base verified from production and plant stocks')
        pairs.append((x,y))
    require(next(stream,None) is None and len(checks)==len(starts)==20,'Intact history')
    old = read(seq.PUBLIC)['panels']['D']
    for k in seq.TESTS:
        require(sum(a[k]>0 for a in checks)==old['support'][k] and
                abs(np.mean([a[k] for a in checks])-old['mass'][k])<=EPS,
                'Reproduce every original support and hit mass before scoring')
    return pairs


def counts(pairs):
    n = sum(len(x) for x,_ in pairs)
    return dict(windows=len(pairs),months=len(DAYS),parents=n,paths=64*n,products=512*n)


def save(path,body):
    if not path.exists():
        write_json(path,body)
    require(read(path)==body,'A different result needs its own record')


def project(lab,edition):
    require(lab.is_dir() and not lab.is_relative_to(ROOT) and edition in ('A','B'),
            'Private work area and archived edition')
    source = signature()
    seq.verify(read(seq.PUBLIC))
    origin.verify(read(origin.PUBLIC))
    study = lab.parent.parent
    data = verified(study/'交付与存量_20261226',study/'交付与货权_20261227',edition)
    require(counts(data)==read(REG)['counts'],'All parent-conditioned histories')
    starts = seq.pairs()
    panel, rows = [], []
    for i,(x,y) in zip(starts,data,strict=True):
        panel.append(hashlib.sha256(x.astype('<f8').tobytes()+y.astype('<f8').tobytes()).hexdigest())
        rows.append(law.audit(x,y,check.verify_energy))
        print('Scored',edition,len(rows),'of',len(data),flush=True)
    info = dict(months=[DAYS[i] for i in starts],panels=panel,scores=rows)
    folder = lab/'dependence811'
    save(folder/(edition+'.json'),info)
    if edition=='B':
        require(read(folder/'A.json')==info,'Identical joint distributions and scores')
    require(source==signature(),'Frozen sources')
    return dict(id=811,source=source,archive=canonical(info),counts=counts(data),
                summary=law.summary(rows,DAYS,starts,previous))


def verify(body):
    seq.verify(read(seq.PUBLIC))
    origin.verify(read(origin.PUBLIC))
    reg = read(REG)
    require(body['id']==reg['id']==811 and body['source']==signature()
            and len(bytes.fromhex(body['archive']))==32 and reg['counts']==body['counts']
            and set(body['summary'])==set(law.BLOCKS),'Complete paired calendar and registration')
    for item in body['summary'].values():
        require(0<=item['diff']<=EPS and item['zero']>=0,'Numerical cross-check')
        for k in ('tree','product'):
            a = item[k]
            require(min(a.values())>=-EPS and abs(a['distance']-a['half']-a['score'])<=EPS,
                    'Pairwise decomposition with diagonal')
        for metric in ('score','variogram'):
            q = item[metric]
            lo,hi = q['leave_month']
            require(lo<=hi and q['leave_with_base'][0]<=q['leave_with_base'][1] and
                    abs(q['difference']-item['tree'][metric]+item['product'][metric])<=EPS
                    and q['stable']==(q['difference'] < -law.TIE and hi < -law.TIE)
                    and sum(q[k] for k in ('wins','ties','losses'))==20,'Paired score and influence test')
    return canonical(body)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    require((args.lab is None)==(args.edition is None) and (not args.publish or args.edition=='B'),
            'Both replays before publishing')
    result = project(args.lab,args.edition) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        save(PUBLIC,result)
