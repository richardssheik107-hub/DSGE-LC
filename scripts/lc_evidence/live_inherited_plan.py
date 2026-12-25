"""Test the published schedule on occupied monthly states, with paired balance sheets."""
import argparse
from pathlib import Path

import numpy as np

from . import live_schedule_state as plan,live_carry_signal as panel
from .record import (ROOT,VERIFY,private_directory,fingerprints,check_hashes,require,read,
                     rows,months,digest,finish,write_json)

DOC = ROOT/'references/lc_evidence_live_inherited_plan_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
src = panel.src
FILES = list(dict.fromkeys([*panel.FILES,panel.OUT,*plan.FILES,DOC,Path(__file__).resolve()]))
FIELDS = ('spot','q','inventory','basis','cover')


def prepare(study,version):
    dates = panel.ev.old.data.panel(study)
    require([r['month'] for r in dates[3:]]==months(*P['dates']),'No substitution')
    ratio,_,terms = plan.inputs(study,version)
    f = 'issues.csv'
    origins = read(plan.news.plan.OUT)['local_sha256']
    issues = rows(study/'实据校核_20261225'/('排产'+version)/f,origins[f])
    issues = [a for a in issues if P['dates'][0]<=a['target']<=P['dates'][1]]
    for j,(a,b) in enumerate(zip(issues,dates[3:],strict=True)):
        require(a['target']==b['month'] and
                (a['forecast'][:10]<b['day'])==terms['early'][j] and
                abs(ratio[j]-float(a['planned'])/float(a['prior']))<1.e-12,'Matched release')
    return dates,ratio[:14],issues


def intervene(x,r):
    require(x.shape==(27,) and min(x[17],x[4],r)>0.,'Production state')
    alt = plan.inherit(x,r)
    np.testing.assert_array_equal(np.delete(x,17),np.delete(alt,17))
    require(abs(np.log(alt[17]/x[4])-np.log(r))<1.e-12,'Observed growth')
    return alt


def changed(t,u,initial,folder,index,chain,key,run):
    log = []
    for seed,v in [('original',u),('anchor',initial)]:
        folder0 = folder/chain/seed
        meta = dict(index=index,depth=3,prefix=chain,seed=seed,parent=key,anchor=t.origin,
                    policy=t.artifact,sha256_lf=fingerprints(FILES))
        if run and not (folder0/'audit.json').exists():
            a,sol = src.solve(t,folder0,meta,v)
        else:
            a,sol = src.recover(t,folder0,meta,True)
        log.append(dict(audit=digest(folder0/'audit.json'),**{k:a[k] for k in
                    ('check','limit','error','accepted','seed') if k in a}))
        if sol is not None:
            revised = panel.actual(t.allocation(t.s[None],sol[0]))
            return revised,log
    return None,log


def replays(study,index,archive,version,run):
    dates,ratio,issues = prepare(study,version)
    t,base,groups,_ = src.build(study,index,version)
    validated = panel.archive.validate(read(panel.archive.OUT))['cases'][index]
    ref = next(z for z in validated['scenarios'] if z['role']=='both')
    require(ref['complete'] and len(groups['both'])==8 and validated['origin']==t.origin,
            'Same successful input histories')
    f = study/'实据校核_20261225'/'联合约束A'/f'c{index}'
    library,result = {},[]
    for i,draw in enumerate(groups['both']):
        chain,key,t.s,v = '',t.origin,t.center.copy(),base
        for k,j in enumerate(draw):
            if k>=2:
                now = panel.actual(t.allocation(t.s[None],v[0]))
            chain += str(j)
            v,attempts = src.step(t,v,base,int(j),f,index,chain,key,False)
            require(v is not None,'Frozen original path complete')
            key = attempts[-1]['artifact']
            if k<2:
                continue
            x = t.s.copy()
            ref_value = panel.actual(t.allocation(x[None],v[0]))
            require(abs(now[0,1]-x[4])<1.e-11,'Lagged physical output')
            z = k-2
            if chain not in library:
                try:
                    t.s = intervene(x,ratio[z])
                    library[chain] = changed(t,v,base,archive,index,chain,key,run)
                finally:
                    t.s = x
            alt,records = library[chain]
            a = panel.objective(now,ref_value)[0]
            b = panel.objective(now,alt)[0] if alt is not None else [None]*5
            result.append(dict(tape=i,month=dates[k+1]['month'],prefix=chain,
                 issue=issues[z]['forecast'],quote=dates[k+1]['day'],given=float(np.log(ratio[z])),
                 internal=float(np.log(x[17]/x[4])),success=alt is not None,
                 **{s+n:value for s,p in (('old_',a),('new_',b))
                    for n,value in zip(FIELDS,p,strict=True)}))
            if run:
                print('Inherited',index,i,k+1,len(library),alt is not None,flush=True)
    stats = panel.archive.stats.summary([r for _,items in library.values() for r in items])
    stats['unique'] = len(library)
    require(len(result)==112 and len(library)<=112,'All paired trials')
    return dates,stats,result

def compare(y,old,new,r,original,mask):
    a,b,q = old[:,mask],new[:,mask],r[mask]
    gap = q[None,:]-original[:,mask]
    delta = (b-a)[:,:,:4]
    group = dict(n=len(q),outside=int(((gap.min(0)>0.)|(gap.max(0)<0.)).sum()),
                 same=((delta*gap[:,:,None])>0.).sum(axis=(0,1)).tolist(),
                 change=np.percentile(delta,[0,50,100],axis=(0,1)).tolist(),
                 old_scale=float(np.std(original[:,mask].mean(0))),
                 published_scale=float(q.std()))
    outcomes = []
    for j,target in enumerate(y):
        t = target[mask]
        p,m = a.mean(0)[:,:4],b.mean(0)[:,:4]
        den = np.sum(t**2,axis=0)
        scores = [panel.ev.old.metrics(t,x) for x in (p,m)]
        for s,x in zip(scores,(p,m),strict=True):
            s['relative'] = np.sqrt(np.sum((x-t)**2,axis=0)/den).tolist()
        diff = (p-t)**2-(m-t)**2
        deletion = (diff.sum(0)-diff)/(den-t*t)
        if j==0:
            group.update(baseline=scores[0],revision=scores[1],
                direct=float(np.linalg.norm(q-t[:,1])/np.linalg.norm(t[:,1])),
                wins=(diff>0).sum(0).tolist(),deleted=(deletion>0.).sum(0).tolist(),
                joint_delete=int((deletion.mean(1)>0.).sum()))
        else:
            outcomes.append([s['joint'] for s in scores])
    return dict(**group,other=outcomes)


def report(dates,stats,table,index):
    def array(k):
        return np.asarray([a[k] for a in table]).reshape(8,14)
    r = array('given')[0]
    early = np.asarray([a['issue'][:10]<a['quote'] for a in table[:14]])
    prior = sum(a['issue'][:7]<a['month'] for a in table[:14])
    require(early.sum()==13 and all(np.array_equal(r,a) for a in array('given')),'Common schedule')
    y = [panel.ev.old.observed(dates,*s) for s in panel.SPOTS]
    obj = dict(index=index,stats=stats,prior=prior,
               successful=int(array('success').sum()),panels={})
    for name,mask in [('early',early),('full',np.ones(14,dtype=bool))]:
        if array('success')[:,mask].all():
            a,b = [np.stack([array(s+k).astype(float) for k in FIELDS],axis=2)
                   for s in ['old_','new_']]
            obj['panels'][name] = compare(y,a,b,r,array('internal'),mask)
    return obj


def validate(obj):
    check_hashes(obj,FILES)
    require([r['index'] for r in obj['cases']]==P['cases'],'Both portfolio rules')
    for r in obj['cases']:
        s = r['stats']
        require(0<=s['solved']<=s['unique']<=112 and s['unique']<=s['tries']<=2*s['unique'] and
                s['checked']==1168*(s['tries']-s['exceptions']) and 0<=r['prior']<=3 and
                (r['successful']==112)==('full' in r['panels'])==(s['unique']==s['solved']),
                'Retain failures')
        if r['successful']==112:
            require(set(r['panels'])=={'early','full'},'Both prespecified windows')
        for k,p in r['panels'].items():
            n = {'early':13,'full':14}[k]
            require(n==p['n'] and p['outside']<=n and max(p['same'])<=n*8 and
                    max(p['wins']+p['deleted']+[p['joint_delete']])<=n,'Date counts')
            for key in ('baseline','revision'):
                z = p[key]
                require(abs(z['joint']-np.sqrt(np.mean(np.square(z['relative']))))<1.e-11,'RMS')
    return obj


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--index',type=int,choices=P['cases'])
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--solve',action='store_true')
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT),'Private output')
    require(not a.archive.resolve().is_relative_to(ROOT),'Private archive')
    if a.index is not None:
        key = f'c{a.index}'
        private_directory(a.dest/key)
        data = replays(a.study,a.index,a.archive/key,a.version,a.solve)
        finish(a.dest/key,dict(sha256_lf=fingerprints(FILES),**report(*data,a.index)),
               {'paired.csv':data[2]})
    else:
        cases = []
        for i in P['cases']:
            row = read(a.dest/f'c{i}'/'audit.json')
            check_hashes(row,FILES)
            cases.append({k:v for k,v in row.items() if k!='sha256_lf'})
        obj = validate(dict(sha256_lf=fingerprints(FILES),cases=cases))
        write_json(a.dest/'audit.json',obj)
        if a.public:
            write_json(OUT,obj)
