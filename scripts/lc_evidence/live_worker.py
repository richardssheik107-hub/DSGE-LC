"""Checked finite terminal worker debt boundary, using the archived chronological samples."""
import argparse
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_filter as old,live_worker_verify as check
from .record import (ROOT,VERIFY,read,require,digest,rows,private_directory,check_hashes,
                     write_json,finish,months,fingerprints)

DOC = ROOT/'references/lc_evidence_live_worker_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*old.FILES,old.OUT,*check.FILES,DOC,Path(__file__).resolve()]))
src = old.src
fields = ('spot','q','inventory','basis')
T = src.base.op.T


def project(slack,delta,scale):
    u = slack/scale
    return np.where(u.real<delta.real,u,delta)


def terminal(t,x,v,child=None,scaled=True):
    r = t.prior_residual(x,v,child,scaled)
    if child is None:
        z = t.allocation(x,v)
        slack = z['next_bonds'][:,0]-t.m.p.debt_floors[0]
        r[:,10] = project(slack,r[:,10],t.m.c0.output)
    return r


def evaluate(t,v):
    x = t.state(v)
    e = t.errors(x,v)['limit']
    test = check.tree(t,x,v)
    return dict(limit=e,check=test,accepted=bool(e<=T['raw'] and not test['failed'] and not test['bad']))


def reference(study,index,version):
    t,v,_,_ = src.build(study,index,version)
    require(3+list(t.fixed).index(10)==10 and t.closure=='worker','Terminal column')
    t.prior_residual = t.residual
    t.residual = MethodType(terminal,t)
    start = evaluate(t,v)
    require(start['accepted'] and start['check']['worker_leaf_binding']==0,'Unchanged initial tree')
    return t,v


def previous(t,home,index,path,parent):
    for source in ['联合约束A','逐期过滤A']:
        folder = home/source/f'c{index}'/path
        for label in ['subtree','anchor']:
            f = folder/label
            if not (f/'audit.json').is_file():
                continue
            a = read(f/'audit.json')
            if a['parent']!=parent:
                return None
            check_hashes(a,src.FILES)
            require(a['index']==index and a['prefix']==path and a['anchor']==t.origin and
                    a['seed']==label and a['policy']==t.artifact,'Same original inputs')
            if 'artifact' not in a:
                continue
            require(a['artifact']==digest(f/'solution.npz'),'Source tree checksum')
            with np.load(f/'solution.npz',allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw['x0'][0],t.s)
                v = [raw[f'v{j}'] for j in range(4)]
                for j,s in enumerate(t.state(v)):
                    np.testing.assert_allclose(s,raw[f'x{j}'],atol=1.e-11,rtol=0.)
            current = evaluate(t,v)
            if a['accepted']:
                require(current['accepted'] and not current['check']['worker_leaf_binding'],
                        'Every accepted original prefix must remain valid')
                return v,dict(**current,audit=digest(f/'audit.json'),artifact=a['artifact'],seed='preserved')
            if label=='subtree':
                bad = current['check']['worker_leaf_error']
                require(bad>T['raw'],'Old worker limit failure must be visible')
                return v,dict(**current,audit=digest(f/'audit.json'),artifact=a['artifact'],seed='failed')
    return None


def attempt(t,folder,meta,v,solve):
    if (folder/'audit.json').is_file():
        record = read(folder/'audit.json')
        require({k:record[k] for k in meta}==meta,'Unchanged re-solve')
        if 'artifact' in record:
            require(record['artifact']==digest(folder/'solution.npz'),'Frozen resolution')
            with np.load(folder/'solution.npz',allow_pickle=False) as raw:
                v = [raw[f'v{j}'] for j in range(4)]
                for j,s in enumerate(t.state(v)):
                    np.testing.assert_allclose(s,raw[f'x{j}'],atol=1.e-11,rtol=0.)
            run = evaluate(t,v)
            require({k:record[k] for k in run}==run,'Independent continuation audit')
        else:
            require(not record['accepted'] and 'error' in record,'Saved exception')
    else:
        require(solve,'Missing continuation')
        private_directory(folder)
        record = dict(**meta,accepted=False)
        try:
            with np.errstate(all='raise',under='ignore'):
                x,v = t.correct(3,v)
                run = evaluate(t,v)
            f = folder/'solution.npz'
            with f.open('xb') as stream:
                np.savez_compressed(stream,**{k+str(i):s for k,y in [('x',x),('v',v)]
                                             for i,s in enumerate(y)})
            record.update(artifact=digest(f),**run)
        except (ArithmeticError,RuntimeWarning,ValueError,np.linalg.LinAlgError,AssertionError) as e:
            record.update(error=type(e).__name__,message=str(e)[:160])
        record['trace'] = t.trace
        write_json(folder/'audit.json',record)
    result = {k:record[k] for k in ('seed','accepted','artifact','limit','check','error') if k in record}
    return (v if record['accepted'] else None),dict(**result,audit=digest(folder/'audit.json'))


def visit(t,home,index,path,parent,subtree,anchor,dest,solve):
    warm = previous(t,home,index,path,parent)
    label,first,origin,info = 'subtree',subtree,None,None
    if warm is not None:
        first,info = warm
        if info['accepted']:
            return first,[info],None
        label,origin = 'rejected',info['artifact']
    calls = []
    for seed,v in [(label,first),('anchor',anchor)]:
        meta = dict(sha256_lf=fingerprints(FILES),index=index,prefix=path,parent=parent,
                    origin=origin,policy=t.artifact,anchor=t.origin,seed=seed)
        z,a = attempt(t,dest/path/seed,meta,v,solve)
        calls.append(a)
        if z is not None:
            return z,calls,info
    return None,calls,info

def propagate(t,v,home,index,folder,solve,design,trial,panel,sd,library):
    n,seed = design
    count = {'':n}
    cloud = {'':(t.center.copy(),v,t.origin)}
    offsets = np.random.default_rng(seed).random(15)
    forecasts = {}
    selected = []
    stop = None
    for step in range(1,17):
        keys,w,a,b,d = old.propagate(t,cloud,count,n)
        if step>=3:
            forecasts['lag1',step] = w@a
        if 2<=step<=15:
            forecasts['lag2',step+1] = w@b
        y = np.array([panel[step][s] for s in ['material_622','composite']])
        post = old.conditional(w,d,y,sd,step>=3)
        if step>=3:
            forecasts['same',step] = post@a
        if step==16:
            break
        count = old.systematic(keys,post,n,offsets[step-1])
        nextcloud = {}
        for path,m in count.items():
            t.s,u,key = cloud[path[:-1]]
            j = int(path[-1])
            t.s = t.move(t.s[None],t.allocation(t.s[None],u[0]))[0,j].copy()
            child,calls,diagnostic = visit(t,home,index,path,key,src.base.child(u,j),v,folder,solve)
            require(library.get(path,(calls,diagnostic))==(calls,diagnostic),'Exact prefix match')
            library[path] = (calls,diagnostic)
            rec = calls[-1]
            selected.append(dict(trial=trial,step=step,path=path,particles=m,
                        seed=rec['seed'],failed=int(child is None),tries=len(calls),
                        leaf=rec.get('check',{}).get('worker_leaf_binding')))
            if child is None:
                stop = step
            else:
                nextcloud[path] = (t.s.copy(),child,rec['artifact'])
        print('Debt',index,trial,step,len(count),stop,flush=True)
        if stop:
            break
        cloud = nextcloud
    obj = dict(trial=trial,size=n,seed=seed,complete=stop is None,failure=stop,prefix=len(forecasts))
    if stop is None:
        obj['scores'],_ = old.summary(panel,forecasts)
    else:
        obj['lost'] = sum(r['particles'] for r in selected if r['failed'])
    table = [dict(trial=trial,method=k,target=i,**dict(zip(fields,p[:4],strict=True)))
             for (k,i),p in sorted(forecasts.items())]
    return obj,selected,table


def match(audit,home,version,index,selections,table):
    folder = home/('信息截止复核'+version)/f'c{index}'
    files = audit['local_sha256']
    choices = {(r['trial'],r['path']):int(r['particles']) for r in rows(folder/'prefix.csv',files['prefix.csv'])}
    actual = {(str(r['trial']),r['path']):r['particles'] for r in selections}
    require(all(actual.get(k)==v for k,v in choices.items()),'Unchanged selected histories')
    predictions = {(r['trial'],r['method'],r['target']):[r[k] for k in fields] for r in table}
    count = 0
    for r in rows(folder/'forecast.csv',files['forecast.csv']):
        if r['method'] not in old.LABELS[:3]:
            continue
        x = predictions[int(r['trial']),r['method'],int(r['target'])]
        np.testing.assert_allclose(x,[float(r[k]) for k in fields],rtol=0.,atol=1.e-11)
        count += 1
    require(count==sum(a['prefix'] for a in audit['panels']),'Every prior forecast accounted')
    return dict(prior_predictions=count,prior_paths=len(choices))


def stats(library):
    calls = [a for records,_ in library.values() for a in records]
    r = old.history.archive.stats.summary(calls)
    changed = [x for _,x in library.values() if x]
    good = [a['check'] for a in calls if a['accepted']]
    r.update(unique=len(library),reused=sum(a['seed']=='preserved' for a in calls),
        repaired=sum(seq[-1]['accepted'] for seq,x in library.values() if x),
        old_rejections=len(changed),
        old_error=[x['check']['worker_leaf_error'] for x in changed],
        active=sum(a['worker_leaf_binding'] for a in good),
        affected=sum(a['worker_leaf_binding']>0 for a in good),
        kkt=max([a['worker_leaf_error'] for a in good],default=None))
    return r


def experiment(study,index,version,archive,dest,solve):
    private_directory(dest)
    audit = old.validate(read(old.OUT))['cases'][index]
    home = study/'实据校核_20261225'
    panel = old.history.ev.old.data.panel(study)
    sd = old.history.ev.inputs(study)[1]
    t,v = reference(study,index,version)
    require(audit['origin']==t.origin and [r['month'] for r in panel[3:]]==months(*P['dates']),
            'Root and panel')
    library = {}
    data,paths,table = [],[],[]
    for j,design in enumerate(P['trials']):
        info,s,p = propagate(t,v,home,index,archive,solve,design,j,panel,sd,library)
        data.append(info)
        paths.extend(s)
        table.extend(p)
    report = dict(index=index,sha256_lf=fingerprints(FILES),origin=t.origin,panels=data,
                  comparison=match(audit,home,version,index,paths,table),computations=stats(library))
    return finish(dest,report,{'prefix.csv':paths,'forecast.csv':table})


def validate(obj):
    check_hashes(obj,FILES)
    prior = old.validate(read(old.OUT))
    require(P['trials']==old.P['designs'] and P['cases']==[z['index'] for z in obj['cases']],
            'Unchanged design')
    for a,b in zip(obj['cases'],prior['cases'],strict=True):
        q = a['computations']
        require(q['reused']==b['computations']['solved'] and
                q['old_rejections']==b['computations']['unique']-q['reused'] and
                q['tries']>=q['unique']>=q['solved']>=q['reused'] and q['kkt']<=T['raw'] and
                q['checked']==1168*(q['tries']-q['exceptions']) and
                a['comparison']['prior_predictions']==sum(s['prefix'] for s in b['panels']),
                'Complete prior verification')
        for x,y in zip(a['panels'],b['panels'],strict=True):
            require([x['size'],x['seed']]==P['trials'][x['trial']] and
                    x['complete']==('scores' in x)==(x['failure'] is None) and
                    x['prefix']>=y['prefix'],'Panel integrity')
            if y['complete']:
                require(x['complete'] and x['scores']==y['scores'],'Original success preserved')
            if x['complete']:
                require(set(x['scores'])==set(old.LABELS) and x['prefix']==42,'Every date scored')
            else:
                require(1<=x['lost']<=x['size'] and y['failure']<=x['failure']<=15,'Failed mass')
    return obj


def join(dest):
    cases = []
    for i in P['cases']:
        obj = read(dest/f'c{i}'/'audit.json')
        check_hashes(obj,FILES)
        cases.append({k:v for k,v in obj.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),cases=cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--index',type=int,choices=P['cases'])
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--solve',action='store_true')
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT) and not a.dest.resolve().is_relative_to(ROOT),
            'Use independent directories')
    if a.index is not None:
        key = f'c{a.index}'
        experiment(a.study,a.index,a.version,a.archive/key,a.dest/key,a.solve)
    else:
        report = join(a.dest)
        write_json(a.dest/'audit.json',report)
        if a.public:
            write_json(OUT,report)
