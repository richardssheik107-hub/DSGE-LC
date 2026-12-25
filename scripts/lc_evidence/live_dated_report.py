"""Admissibility and market losses with actual dated stocks, including all missing cases."""
import argparse
from pathlib import Path

import numpy as np

from . import live_dated_opening as src,live_offtake as flow
from .record import (VERIFY,check_hashes,read,require,digest,fingerprints,write_json,private_directory,finish)

P = src.P
report = src.report
E = src.evaluation
FILES = list(dict.fromkeys([*src.FILES,*flow.FILES,flow.OUT,E.DOC,
                            Path(E.__file__).resolve(),Path(__file__).resolve()]))
OUT = VERIFY/src.DOC.name
CONTROLS = ('low','april','dated')


def observe(panel,initial,survival):
    U = np.array([r['U'] for r in panel])
    Q = np.array([r['q'] for r in panel])
    prev = np.array([r['smelter_t'] for r in initial])
    q = np.array([r['primary_t'] for r in initial])
    root = (prev-U[:14])/q
    shipment = Q[3:]+survival*U[2:-1]-U[3:]
    return root,shipment/Q[3:],shipment/U[2:-1]


def compute(t,v,opening,blocks,sd):
    t.opening = opening
    x = t.state(v)
    data = [t.allocation(s,u) for s,u in zip(x[:-1],v[:-1],strict=True)]
    sample = E.histories(t,x[:4],data,3)
    past,now = flow.pair(t.m,x[2],v[2],x[3],v[3])
    trade = flow.moments(past,now)
    require(sample['changes'].shape==(512,4) and
            np.max(abs(np.expm1(sample['changes'][:,1])-trade[:,0]))<=1.e-11,
            'Calendar and preceding production')
    root = float(opening-data[0]['physical'][0]/t.m.c0.q)
    pred = np.column_stack((sample['changes'],sample['cover'],trade[:,4],trade[:,7],np.full(512,root)))
    return {role:E.weights(sample['paths'],blocks,sd,role)@pred for role in P['roles']}


def recheck(study,folder,index,j,t,channels,target):
    base,initial,v = src.seed(channels,target)
    a = read(folder/'audit.json')
    check_hashes(a,src.FILES)
    require((a['index'],a['month'],a['parent'],a['target'],a['start'],a['base'])==
            (index,j,initial,target,base,t.origin),'Survey and warm start')
    replies,counts = [],[]
    witness = initial
    for k,f in enumerate(a['attempts']):
        path = folder/f'r{k:03}'
        u = read(path/'audit.json')
        expected = src.follow(base,target,replies)
        require(u['opening']==expected and u['depth']==4 and u['origin']==t.origin and
                u['tag']==('dated' if expected==target else 'intermediate') and
                digest(path/'audit.json')==f,'Fixed continuation')
        t.opening = expected
        result = report.one(t,path,u)
        replies.append((expected,result['accepted']))
        counts.append((result.get('branches',0),result.get('limit'),bool(result['accepted'])))
        if result['accepted']:
            witness = result['solution']
            with np.load(path/'solution.npz',allow_pickle=False) as ar:
                v = [ar[f'v{l}'] for l in range(5)]
    reached = target==base or (replies and replies[-1]==(target,True))
    require(src.follow(base,target,replies) is None and reached==a['passed'] and
            a['exact']==(witness if reached else None),'No substituted state')
    return dict(archive=digest(folder/'audit.json'),ok=bool(reached),attempts=len(replies),
                failures=sum(not ok for _,ok in replies),branches=sum(r[0] for r in counts),
                accepted_step_max=max((z for _,z,ok in counts if ok),default=None),
                failed_step_max=max((z for _,z,ok in counts if z is not None and not ok),default=None),
                no_witness=sum(z is None for _,z,_ in counts)),v if reached else None


def lower_bound(y,pred,mask):
    require(np.isfinite(pred[mask]).all() and len(y)==len(pred),'Matched inputs')
    return float(np.sqrt(np.mean(((y[mask]-pred[mask])**2).sum(0)/(y*y).sum(0))))


def compare(truth,columns,pred,mask):
    actual = truth['actual']
    cover = truth['cover']
    lower = lower_bound(actual,pred[:,:4],mask)
    y,b = actual[mask],pred[mask]
    rms = lambda v:float(np.sqrt(np.mean(v*v)))
    ratio = np.linalg.norm(y-b[:,:4],axis=0)/np.linalg.norm(y,axis=0)
    require(np.isfinite(ratio).all() and len(y)>0,'Identifiable standardized losses')
    scopes = {}
    for key,flag in [('all',mask),('release',mask&(actual[:,2]<0)),('build',mask&(actual[:,2]>0))]:
        if not flag.any():
            continue
        scopes[key] = dict(n=int(flag.sum()),pred=pred[flag,5:7].mean(0).tolist(),
                           observed=[float(w[flag].mean()) for w in columns[1:]])
    return dict(n=len(y),complete=bool(mask.all()),optimistic_full=lower,
                joint=float(np.sqrt(np.mean(ratio**2))),rmse=np.sqrt(((y-b[:,:4])**2).mean(0)).tolist(),
                cover=[float(cover[mask].mean()),float(b[:,4].mean()),rms(b[:,4]-cover[mask])],
                root=[float(columns[0][mask].mean()),float(b[:,7].mean()),rms(b[:,7]-columns[0][mask])],
                release=int((b[:,2]<0.).sum()),root_release=int((b[:,7]>0.).sum()),
                matched=int((b[:,2]*y[:,2]>0.).sum()),turnover=scopes)

def run(study,version,archive,index,dest):
    t,channels = src.prepare(study,index,version)
    ratios,blocks,truth,initial,panel = src.calendar(study)
    _,sd = E.inputs(study)
    o = observe(panel,initial,t.m.p.inventory_survival)
    fixed,_,v = src.seed(channels,ratios[0])
    require(fixed==ratios[0] and channels[0][0]==t.anchor,'Two controls')
    controls = dict(low=compute(t,channels[0][2],t.anchor,blocks,sd),
                    april=compute(t,v,fixed,blocks,sd),
                    dated={k:np.full((14,8),np.nan) for k in P['roles']})
    rows = []
    for j,target in enumerate(ratios):
        f = archive/f'c{index}'/f'm{j:02}'
        row,u = recheck(study,f,index,j,t,channels,target)
        rows.append(row)
        if u is not None:
            ans = compute(t,u,target,blocks,sd)
            for k,a in ans.items():
                controls['dated'][k][j] = a[j]
    mask = np.array([row['ok'] for row in rows])
    scores,diary = [],[]
    for k in P['roles']:
        np.testing.assert_allclose(controls['dated'][k][0],controls['april'][k][0],rtol=0.,atol=1.e-11)
        for name in CONTROLS:
            b = controls[name][k]
            require(np.isfinite(b).all(1).tolist()==(mask if name=='dated' else np.ones(14,bool)).tolist(),
                    'Failures retained')
            whole = None if name=='dated' and not mask.all() else lower_bound(
                truth['actual'],b[:,:4],np.ones(len(b),bool))
            scores.append(dict(role=k,grid=name,full_joint=whole,**compare(truth,o,b,mask)))
            for j,value in enumerate(b):
                diary.append(dict(role=k,grid=name,opening_month=src.INITIAL[j],
                         end=panel[j+3]['month'],paired=int(mask[j]),cover=ratios[j],
                         **{f'v{h}':float(a) if np.isfinite(a) else '' for h,a in enumerate(value)}))
    private_directory(dest)
    return finish(dest,dict(sha256_lf=fingerprints(FILES),index=index,case=P['cases'][index],
                  total=len(rows),matched=int(mask.sum()),records=rows,scores=scores),{'conditions.csv':diary})


def validate(obj):
    check_hashes(obj,FILES)
    require([a['index'] for a in obj['runs']]+obj['missing']==list(range(4)),'Design')
    for a in obj['runs']:
        n = a['matched']
        require(a['case']==P['cases'][a['index']] and a['total']==len(a['records'])==14 and
                n==sum(r['ok'] for r in a['records']) and a['records'][0]['ok'] and
                all((r['accepted_step_max'] is None)==(r['attempts']==r['failures']) and
                    (r['accepted_step_max'] is None or r['accepted_step_max']<=P['tolerance']) and
                    0<=r['no_witness']<=r['failures']<=r['attempts'] and
                    (r['failed_step_max'] is None)==(r['no_witness']==r['failures'])
                    for r in a['records']),'Feasible resets')
        require([(p['role'],p['grid']) for p in a['scores']]==
                [(k,c) for k in P['roles'] for c in CONTROLS],'Paired comparisons')
        for b in a['scores']:
            require(b['n']==n and b['complete']==(n==14) and
                    0<=b['matched']<=n and 0<=b['release']<=n and
                    (b['full_joint'] is None)==(b['grid']=='dated' and n<14) and
                    (b['full_joint'] is None or b['optimistic_full']<=b['full_joint']+1.e-11) and
                    b['optimistic_full']<=b['joint']+1.e-11 and
                    (n<14 or abs(b['joint']-b['optimistic_full'])<1.e-11),'No unqualified score')
    return obj


def join(dest):
    trials = []
    for index in range(4):
        f = dest/f'c{index}'/'audit.json'
        if not f.exists():
            continue
        data = read(f)
        check_hashes(data,FILES)
        trials.append({k:v for k,v in data.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),runs=trials,missing=list(range(len(trials),4))))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--index',type=int,nargs='+',choices=range(4))
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.index:
        for i in a.index:
            obj = run(a.study,a.version,a.archive,i,a.dest/f'c{i}')
            print(i,obj['matched'],flush=True)
    else:
        obj = join(a.dest)
        write_json(a.dest/'audit.json',obj)
        if a.public:
            write_json(OUT,obj)
