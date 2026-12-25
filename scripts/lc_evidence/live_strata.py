"""Stratified and newest-symbol-first filtering with #422 conditions on every tree."""
import argparse
from pathlib import Path

import numpy as np

from . import live_worker as worker,live_revision as review
from .record import (ROOT,VERIFY,read,require,check_hashes,private_directory,fingerprints,
                     write_json,finish,months)

DOC = ROOT/'references/lc_evidence_live_strata_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*worker.FILES,*review.FILES,DOC,Path(__file__).resolve()]))
old = worker.old
agree = review.agree


def select(keys,prob,n,u,rule):
    require(rule in P['methods'] and min(prob)>0 and
            len(set(keys))==len(keys)==len(prob) and sorted(keys)==keys and
            np.all((u>=0)&(u<1)) and abs(prob.sum()-1.)<1.e-12,'Probability cells')
    order = np.arange(len(keys))
    if rule=='latest':
        require(np.ndim(u)==0,'One offset shared by strata')
        order = np.array(sorted(order,key=lambda i:(keys[i][-1],keys[i][:-1])))
    else:
        require(np.shape(u)==(n,),'Independent offsets')
    end = np.cumsum(prob[order])
    end[-1] = 1.
    points = (np.arange(n)+u)/n
    which = np.searchsorted(end,points,side='right')
    counts = np.bincount(order[which],minlength=len(keys))
    check = np.zeros_like(counts)
    # Independent ordered merge instead of binary search.
    k = 0
    for p in points:
        while end[k]<=p:
            k += 1
        check[order[k]] += 1
    np.testing.assert_array_equal(counts,check)
    return counts


def horizon(t,cloud,counts,n,offset,step,panel,sd,rule,values,stages):
    keys,w,a,b,d = old.propagate(t,cloud,counts,n)
    other = {k:(i,cloud[k][0][None],*cloud[k][1:]) for k,i in counts.items()}
    names,prior,states,one,two = review.sample(t,other,n)
    require(keys==names,'All parents and children')
    agree(prior,w)
    agree(one,a[:,:4])
    agree(two,b[:,:4])
    if step>=3:
        values['lag1',step] = w@a
        stages[step,'lag1'] = prior@one
    if 2<=step<=15:
        values['lag2',step+1] = w@b
        stages[step+1,'lag2'] = prior@two
    row = panel[step]
    y = np.asarray([row['material_622'],row['composite']])
    post = old.conditional(w,d,y,sd,step>=3)
    agree(post,review.update(keys,w,t.m.primitive[:2],sd,row))
    if step>=3:
        values['same',step] = post@a
        stages[step,'same'] = post@one
    if step==16:
        return None
    num = select(keys,post,n,offset[step-1],rule)
    if step>=2:
        stages[step+1,'signal'] = post@two
        stages[step+1,'resample'] = (num/n)@two
    return [(keys[j],int(num[j]),*states[j]) for j in np.flatnonzero(num)]


def series(t,anchor,home,index,archive,rule,trial,panel,sd,library,solve):
    n,seed = P['designs'][trial]
    offsets = np.random.default_rng(seed).random(15 if rule=='latest' else (15,n))
    values,stages,log = {},{},[]
    counts = {'':n}
    cloud = {'':(t.center.copy(),anchor,t.origin)}
    stop = None
    for k in range(1,17):
        take = horizon(t,cloud,counts,n,offsets,k,panel,sd,rule,values,stages)
        if k==16:
            break
        children = {}
        counts = {}
        for path,num,state,key in take:
            x,u,h = cloud[path[:-1]]
            j = int(path[-1])
            require(h==key,'Same ancestor')
            t.s = t.move(x[None],t.allocation(x[None],u[0]))[0,j].copy()
            agree(t.s,state[0])
            frozen = home/'劳动者末期A'/f'c{index}'
            use = (frozen/path).is_dir()
            folder = frozen if use else archive
            z,calls,bad = worker.visit(t,home,index,path,key,worker.src.base.child(u,j),
                                        anchor,folder,solve and not use)
            require(library.get(path,(calls,bad))==(calls,bad),'Same history')
            library[path] = (calls,bad)
            log.append(dict(trial=trial,step=k,path=path,particles=num,
                       tries=len(calls),failed=int(z is None),artifact=calls[-1].get('artifact')))
            if z is None:
                stop = k
            else:
                children[path] = (t.s.copy(),z,calls[-1]['artifact'])
                counts[path] = num
        print('Filter',index,rule,trial,k,len(children),len(library),stop,flush=True)
        if stop:
            break
        require(sum(counts.values())==n,'Total retained mass')
        cloud = children
    info = dict(trial=trial,size=n,seed=seed,complete=stop is None,failure=stop,prefix=len(values))
    for (s,j),v in values.items():
        agree(stages[j,s],v[:4])
    if not stop:
        scores,_ = old.summary(panel,values)
        revisions = review.evaluate(stages,old.market(panel)[2:])
        for j in (0,3,4):
            agree(scores[review.STAGES[j]]['joint'],revisions['joint'][j])
        info.update(scores=scores,revisions=revisions)
    else:
        info['lost'] = sum(z['particles'] for z in log if z['failed'])
    data = [dict(trial=trial,method=s,target=j,**dict(zip(worker.fields,a,strict=True)))
            for (j,s),a in sorted(stages.items())]
    return info,log,data

def run(study,index,version,rule,archive,dest,solve):
    private_directory(dest)
    case = worker.validate(read(worker.OUT))['cases'][index]
    panel = old.history.ev.old.data.panel(study)
    sd = old.history.ev.inputs(study)[1]
    t,v = worker.reference(study,index,version)
    require(case['origin']==t.origin and [r['month'] for r in panel[3:]]==months(*P['dates']),
            'Same reference')
    library = {}
    reports,table,paths = [],[],[]
    for j in range(len(P['designs'])):
        info,s,p = series(t,v,study/'实据校核_20261225',index,archive,rule,j,panel,sd,library,solve)
        reports.append(info)
        paths.extend(s)
        table.extend(p)
    return finish(dest,dict(index=index,rule=rule,origin=t.origin,panels=reports,
                  computations=worker.stats(library),sha256_lf=fingerprints([*FILES,worker.OUT])),
                  {'predictions.csv':table,'paths.csv':paths})


def validate(obj):
    check_hashes(obj,[*FILES,worker.OUT])
    ref = worker.validate(read(worker.OUT))
    require(P['designs'][:3]==worker.P['trials'] and
        [(x['index'],x['rule']) for x in obj['cases']]==[(i,s) for i in P['cases'] for s in P['methods']],
        'All cases')
    for c in obj['cases']:
        stat = c['computations']
        require(c['origin']==ref['cases'][c['index']]['origin'] and
                stat['tries']>=stat['unique']>=stat['solved']>=1 and
                stat['checked']==1168*(stat['tries']-stat['exceptions']) and
                stat['kkt']<=worker.T['raw'],'Complete accounting')
        for j,(v,p) in enumerate(zip(c['panels'],P['designs'],strict=True)):
            require(v['trial']==j and [v['size'],v['seed']]==p and
                    v['complete']==('scores' in v)==('revisions' in v)==(v['failure'] is None),
                    'No censored scores')
            if v['complete']:
                require(v['prefix']==42 and set(v['scores'])==set(old.LABELS) and
                        v['revisions']['max_error']<=1.e-10,'Same calendar')
                for k in (0,3,4):
                    agree(v['scores'][review.STAGES[k]]['relative'],v['revisions']['relative'][k])
            else:
                require(1<=v['failure']<=15 and 1<=v['lost']<=v['size'],'Retain failure')
    return obj


def join(dest):
    cases = []
    for i in P['cases']:
        for rule in P['methods']:
            c = read(dest/f'{rule}{i}'/'audit.json')
            check_hashes(c,[*FILES,worker.OUT])
            cases.append({k:v for k,v in c.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints([*FILES,worker.OUT]),cases=cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--index',type=int,choices=P['cases'])
    p.add_argument('--rule',choices=P['methods'])
    p.add_argument('--solve',action='store_true')
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT) and not a.dest.resolve().is_relative_to(ROOT),
            'Private histories')
    if a.index is not None:
        require(a.rule in P['methods'],'Draw method')
        d = a.rule+str(a.index)
        run(a.study,a.index,a.version,a.rule,a.archive/d,a.dest/d,a.solve)
    else:
        result = join(a.dest)
        write_json(a.dest/'audit.json',result)
        if a.public:
            write_json(OUT,result)
