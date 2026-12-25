"""Reconstruct the chronological sample and isolate the effect of replacing the continuation."""
import argparse
from pathlib import Path

import numpy as np

from . import live_filter as parent
from .record import (ROOT,VERIFY,read,require,private_directory,fingerprints,check_hashes,
                     write_json,finish,rows,digest)

DOC = ROOT/'references/lc_evidence_live_revision_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*parent.FILES,parent.OUT,DOC,Path(__file__).resolve()]
NAMES = P['fields']
STAGES = P['stages']


def agree(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=P['tol'])


def innovations(paths,scale):
    # The branch code consists of order, current cost and investment signs.
    def sign(c,k):
        return 1 if int(c)&k else -1
    return np.asarray([[sum(a*sign(c,4) for a,c in zip((1,2,1),path[::-1][:3]))/4.,
                        sign(path[-1],2)] for path in paths])*scale


def update(keys,weights,scale,sd,current):
    x = innovations(keys,scale)
    cost = ((x[:,1]-current['composite'])/sd[1])**2
    if len(keys[0])>=3:
        cost += ((x[:,0]-current['material_622'])/sd[0])**2
    mass = weights*np.exp(-.5*(cost-cost.min()))
    require(min(mass)>0.,'Positive history likelihoods')
    return mass/mass.sum()


def frequencies(post,n,u):
    # Number of equally spaced draw points strictly below each cell end.
    require(0<=u<1 and abs(sum(post)-1.)<1.e-12 and min(post)>0,'Probability vector')
    count = np.ceil(n*np.cumsum(post)-u).astype(int)
    count[-1] = n
    return np.diff(count,prepend=0)


def decision(t,x,v):
    z = t.allocation(x,v)
    y = np.column_stack([z[k] for k in ['spot','q','physical','forward']])
    require(np.min(y)>0,'Positive levels')
    return y,z


def interval(a,b):
    diff = np.log(b)-np.log(a)
    diff[:,3] = np.log(b[:,3])-np.log(b[:,0])
    return diff


def successors(t,s,v):
    y,z = decision(t,s,v[0])
    a = t.m.successors(s,z)[0]
    # The collateral state (column 3) differs. Test the *outcomes* on
    # both signs, including all four possible collateral histories.
    agree(np.delete(a[::2],3,axis=1),np.delete(a[1::2],3,axis=1))
    child,z = decision(t,a,np.repeat(v[1],2,axis=0))
    agree(child[::2],child[1::2])
    x = t.m.successors(a,z)
    controls = np.repeat(np.repeat(v[2].reshape(8,8,-1),2,axis=0),2,axis=1)
    grand,_ = decision(t,x.reshape(256,27),controls.reshape(256,-1))
    endpoint = interval(np.repeat(child,16,axis=0),grand).reshape(8,2,8,2,4)
    agree(endpoint[:,0],endpoint[:,1])
    agree(endpoint[:,:,:,0],endpoint[:,:,:,1])
    return (a[1::2],interval(y,child[1::2]),
            endpoint.mean(axis=(1,2,3)),
            a[::2,:2]-s[:,:2]*[.8,.75])


def sample(t,cloud,n):
    prefix,probs,inherit,y,z,d = [],[],[],[],[],[]
    for key,(m,x,v,source) in sorted(cloud.items()):
        xs,a,b,u = successors(t,x,v)
        for j in range(8):
            prefix.append(key+str(j))
            probs.append(m/(8*n))
            inherit.append((xs[j:j+1],source))
            y.append(a[j])
            z.append(b[j])
            d.append(u[j])
    agree(innovations(prefix,t.m.primitive[:2]),d)
    agree(sum(probs),1.)
    return prefix,np.asarray(probs),inherit,np.array(y),np.array(z)


def recover(t,key,prior,folders,index):
    x,source = prior
    home = next(d/key for d in folders if (d/key/'subtree'/'audit.json').is_file())
    for seed in ('subtree','anchor'):
        folder = home/seed
        a = read(folder/'audit.json')
        check_hashes(a,parent.src.FILES)
        require(a['index']==index and a['parent']==source and a['prefix']==key and
                a['anchor']==t.origin and a['seed']==seed and a['policy']==t.artifact,'Matched decisions')
        if a['accepted']:
            f = folder/'solution.npz'
            require(a['artifact']==digest(f),'Policy bytes')
            with np.load(f,allow_pickle=False) as raw:
                agree(x,raw['x0'])
                return [raw['v'+str(j)] for j in range(3)],a['artifact']
    return None,None


def trace(t,v,index,panel,sd,folders,plan,expected,choices):
    n,seed = plan['size'],plan['seed']
    offsets = np.random.default_rng(seed).random(15)
    cloud = {'':(n,t.center[None],v,t.origin)}
    estimates = {}
    recovered = {}
    match,stopped = 0,None
    for step in range(1,17):
        keys,w,states,a,b = sample(t,cloud,n)
        if step>=3:
            estimates[step,'lag1'] = w@a
        if 2<=step<=15:
            estimates[step+1,'lag2'] = w@b
        post = update(keys,w,t.m.primitive[:2],sd,panel[step])
        if step>=3:
            estimates[step,'same'] = post@a
        if step==16:
            break
        num = frequencies(post,n,offsets[step-1])
        if step>=2:
            estimates[step+1,'signal'] = post@b
            estimates[step+1,'resample'] = (num/n)@b
        cloud = {}
        for j in np.flatnonzero(num):
            key = keys[j]
            u,f = recover(t,key,states[j],folders,index)
            recovered[key] = (int(num[j]),int(u is None))
            if u is None:
                stopped = step
            else:
                cloud[key] = (int(num[j]),states[j][0],u,f)
        if stopped:
            break
    require(recovered==choices and stopped==plan['failure'],'Identical paths and failure times')
    for key,value in estimates.items():
        if key[1] in ('lag2','lag1','same'):
            agree(expected[key],value)
            match += 1
    require(match==plan['prefix'] and set(expected)=={k for k in estimates if k[1] in parent.LABELS[:3]},
            'Same dates including incomplete panels')
    return estimates,len(recovered),match

def evaluate(memo,actual):
    y = np.array([[memo[i,k] for i in range(3,17)] for k in STAGES])
    require(y.shape==(5,14,4) and actual.shape==(14,4),'Exact full sample')
    e = y-actual
    scale = np.sum(actual**2,axis=0)
    rel = np.sqrt((e**2).sum(axis=1)/scale)
    revisions = np.diff(y,axis=0)
    agree(revisions[:3].sum(axis=0),y[3]-y[0])
    return dict(relative=rel.tolist(),joint=np.sqrt(np.mean(rel**2,axis=1)).tolist(),
                change=np.sqrt(np.mean(revisions**2,axis=1)).tolist(),
                total_change=np.sqrt(np.mean((y[3]-y[0])**2,axis=0)).tolist(),
                max_error=float(np.max(abs(revisions[:3].sum(axis=0)-y[3]+y[0]))))


def collect(study,index,version,record):
    t,v,_,_ = parent.src.build(study,index,version)
    home = study/'实据校核_20261225'
    files = home/('信息截止复核'+version)/f'c{index}'
    obj = read(files/'audit.json')
    check_hashes(obj,parent.FILES)
    require(record=={k:v for k,v in obj.items() if k!='sha256_lf'} and
            t.origin==record['origin'],'Correct vintage')
    panel = parent.history.ev.old.data.panel(study)
    sd = parent.history.ev.inputs(study)[1]
    actual = parent.market(panel)[2:]
    folders = [home/a/f'c{index}' for a in ['联合约束A','逐期过滤A']]
    prefixes,results = [rows(files/k,record['local_sha256'][k]) for k in ['prefix.csv','forecast.csv']]
    stats,table = [],[]
    for j,r in enumerate(record['panels']):
        expected = {(int(a['target']),a['method']):[float(a[s]) for s in NAMES]
                    for a in results if int(a['trial'])==j and a['method'] in parent.LABELS[:3]}
        choices = {a['path']:(int(a['particles']),int(a['failed']))
                   for a in prefixes if int(a['trial'])==j}
        memo,count,matched = trace(t,v,index,panel,sd,folders,r,expected,choices)
        info = dict(trial=j,complete=r['complete'],paths=count,matched=matched,stop=r['failure'])
        if r['complete']:
            info['scores'] = evaluate(memo,actual)
            for k,s in enumerate(STAGES):
                if s in parent.LABELS:
                    agree(info['scores']['relative'][k],r['scores'][s]['relative'])
        stats.append(info)
        table.extend(dict(index=index,trial=j,month=panel[i]['month'],stage=s,
                          **dict(zip(NAMES,z,strict=True))) for (i,s),z in sorted(memo.items()))
    return dict(index=index,trials=stats),table


def validate(obj):
    check_hashes(obj,FILES)
    report = parent.validate(read(parent.OUT))
    require(P['cases']==parent.P['cases']==[r['index'] for r in obj['cases']]
            and P['dates']==parent.P['dates'],'Same information design')
    for case,r in zip(obj['cases'],report['cases'],strict=True):
        for a,b in zip(case['trials'],r['panels'],strict=True):
            require(a['paths']>0 and a['matched']==b['prefix'] and a['trial']==b['trial'] and
                    a['complete']==b['complete']==('scores' in a) and a['stop']==b['failure'],
                    'Same forecasts and panels')
            if a['complete']:
                z = a['scores']
                require(a['matched']==42 and z['max_error']<=P['tol'] and
                        np.asarray(z['change']).shape==(4,4) and np.min(z['change'])>=0.,
                        'Additivity of the three changes in levels')
                agree(z['joint'],np.sqrt(np.mean(np.square(z['relative']),axis=1)))
                for k in (0,3,4):
                    agree(z['relative'][k],b['scores'][STAGES[k]]['relative'])
    return obj


def run(study,version,dest):
    private_directory(dest)
    report = parent.validate(read(parent.OUT))
    parts = [collect(study,i,version,c) for i,c in enumerate(report['cases'])]
    obj = validate(dict(sha256_lf=fingerprints(FILES),cases=[s for s,_ in parts]))
    return finish(dest,obj,{'revisions.csv':[r for _,table in parts for r in table]})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    cert = run(a.study,a.version,a.dest)
    if a.public:
        write_json(OUT,cert)
