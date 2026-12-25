"""Audit the boundary perturbation using the original and revised same-depth trees."""
import argparse
from pathlib import Path

import numpy as np

from . import live_endogenous_leaf as branch, live_leaf_verify as examiner
from . import live_deep_report as reference, live_replay as replay
from .record import (VERIFY,read,write_json,check_hashes,require,fingerprints,digest,private_directory)

OUT = VERIFY/branch.DOC.name
FILES = list(dict.fromkeys([*branch.FILES,*reference.FILES,*examiner.FILES,
                            *replay.FILES,replay.OUT,Path(__file__).resolve()]))
P = branch.P
T = branch.D


def probe(study):
    t = branch.system(branch.args(study,'free','worker'))
    base = study/'实据校核_20261225'
    out = base/'末期调整A/free_worker/d0'
    original = base/'六期A/free_worker'
    r = read(out/'audit.json')
    check_hashes(r,branch.FILES)
    check = examiner.probe(t,out,original)
    require(check['verified'] and r['error']<=T['raw'],'Fixed-state audit')
    return dict(control=check,record={k:v for k,v in r.items() if k!='sha256_lf'})


def market(study,version,t,x,v):
    case = (0,t.mode,t.closure)
    (low,_,paths),_ = replay.evidence(study,version,case)
    z,f = [t.allocation(x[j],v[j]) for j in (3,4)]
    y = np.column_stack([*[np.log(f[k]/np.repeat(z[k],8)) for k in ('spot','q','physical')],
                         np.log(f['forward']/f['spot'])])
    a = replay.data.panel(study)
    observed = replay.observed(a,'spot','close')
    sd = (replay.news.filtered()['material_622'],read(replay.tree.sc.cost.OUT)['settings']['composite']['sigma'])
    d,c = replay.deviations(paths,replay.windows(a,'material_622'),sd,2)
    w = replay.kernel(d,c,'both',1.)
    base,new = replay.metrics(observed,w@low),replay.metrics(observed,w@y)
    item = replay.validate(read(replay.OUT))['trials'][replay.TRIALS.index(case)]
    require(abs(base['joint']-item['central']['both']['joint'])<=1e-11,'Scenario clock')
    return dict(baseline=base['joint'],joint=new['joint'],rmse=new['rmse'],
                cover=float((w@(f['physical']/f['q'])).mean()),windows=14)


def check(study,mode,term,d,version):
    root = study/'实据校核_20261225'/'末期调整A'/f'{mode}_{term}'/f'd{d}'
    r = read(root/'audit.json')
    check_hashes(r,branch.FILES)
    t = branch.system(branch.args(study,mode,term))
    if version=='B':
        alt = reference.alternate(study,study/'实据校核_20261225',mode,term)
        require(t.artifact==alt.artifact and np.array_equal(t.policy,alt.policy) and
                np.array_equal(t.center,alt.center) and (mode=='free' or t.volume==alt.volume),
                'Matching alternate inputs')
    seed,old = branch.parent(study,t,d)
    require(old==r['previous'] and r['depth']==d and (mode,term)==(r['mode'],r['term']) and
            branch.separate.digest(root/'solution.npz')==r['artifact'],'Same horizon')
    old_x = t.state(seed[:min(d+1,6)])
    with np.load(root/'solution.npz',allow_pickle=False) as data:
        x,v = ([data[f'{k}{j}'] for j in range(d+1)] for k in ('x','v'))
    require(np.array_equal(x[0][0],t.center),'Unchanged inherited state')
    fresh = branch.deep.diagnostics.verify(t,x,v)
    require(all(r[k]==a for k,a in fresh.items() if k!='passed') and
            (r['termination']=='deadline' or fresh['passed']==r['passed']),'All conditions')
    change = [dict(month=j,leaf=j==d,**reference.spread(t.allocation(old_x[j],seed[j]),
              t.allocation(x[j],v[j]))) for j in range(min(d+1,6))]
    score = market(study,version,t,x,v) if d>=5 and r['passed'] else None
    del old_x,x,v,seed
    check = examiner.verify(t,root)
    require(check['agrees'] or not r['passed'],'Original and independent acceptance')
    return dict(sha256_lf=fingerprints(FILES),mode=mode,term=term,depth=d,original=old,
                source=t.artifact,audit=digest(root/'audit.json'),artifact=r['artifact'],
                trace=[a['limit'] for a in r['trace']],passed=r['passed'],reason=r['termination'],
                parity=r.get('parity'),full=r['full'],limit=r['errors']['limit'],
                accounting=max(b['acc'] for b in r['stock']),bad=[b['bad'] for b in r['stock']],
                independent=check,change=change,score=score)

def validate(info):
    check_hashes(info,FILES)
    design = [l+[d] for l in branch.deep.P['steps'] for d in P['depths']]
    require(info['probe']['control']['verified'],'Preliminary only')
    actual = [[r['mode'],r['term'],r['depth']] for r in info['results']]
    require(actual and actual==[a for a in design if a in actual] and
            info['missing']==[a for a in design if a not in actual],'Combinations')
    for r in info['results']:
        d = r['depth']
        q = r['independent']
        require(q['nodes']==(8**(d+1)-1)//7 and q['branches']==16*(8**d-1)//7 and
                r['artifact']==q['artifact'],'Audit depth')
        if r['passed']:
            require(q['verified'] and max(r['limit'],r['full'],r['accounting'])<=T['raw'] and
                    q['leaf']['net_min']>0. and not any(r['bad']),'Full validation')
        require((r['score'] is not None)==(d>=5 and r['passed']),'Admissible nonterminal market scores')
        for j,a in enumerate(r['change']):
            require(j==a['month'] and a['n']==8**j and a['after']==q['layers'][j]['zero'] and
                    a['after']==a['added']+a['both'] and a['before']==a['lost']+a['both'],'Common histories')
    return info


def group(study,dest):
    results,missing = [],[]
    for m,t in branch.deep.P['steps']:
        for d in P['depths']:
            path = dest/f'{m}_{t}_{d}.json'
            if not path.exists():
                missing.append([m,t,d])
                continue
            r = read(path)
            check_hashes(r,FILES)
            results.append({k:v for k,v in r.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),results=results,missing=missing,probe=probe(study)))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],default='A')
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--index',type=int,choices=range(4))
    p.add_argument('--depth',type=int,choices=P['depths'],nargs='+')
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(branch.ROOT),'Private archive')
    if a.index is not None:
        m,t = branch.deep.P['steps'][a.index]
        for d in a.depth:
            r = check(a.study,m,t,d,a.version)
            print(m,t,d,r['passed'],r['limit'],flush=True)
            write_json(a.dest/f'{m}_{t}_{d}.json',r)
    else:
        r = group(a.study,a.dest)
        write_json(a.dest/'audit.json',r)
        if a.public:
            write_json(OUT,r)
