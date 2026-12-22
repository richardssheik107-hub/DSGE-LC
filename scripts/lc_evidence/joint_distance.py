"""Small-sample joint distances at fixed price dates, including relative volatility."""
import argparse
from pathlib import Path

import numpy as np

from . import plant_queue_read as pr
from .record import VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,require,write_json

pc=pr.pc
tp=pc.target
SPEC=VERIFY/'lc_evidence_joint_distance_scope_20261223.json'
OUT=VERIFY/'lc_evidence_joint_distance_20261223.json'
FILES=[*pr.FILES,SPEC,Path(__file__).resolve()]
PLAN=read(SPEC)
KEYS=dict(**pc.PLAN['cases'],j=pr.pq.SOLVE)
RIDGE=[PLAN['ridge'],*PLAN['secondary']]
FIELDS=['price','route','stock','spread','next','lag','relative']
PAIRS=[(0,1),(0,2),(0,3),(4,3),(5,1),(1,2),(0,6),(1,6)]


def features(x):
    """n histories, seven series, T increments. Order matches policy_calendar with no redundant gap."""
    require(x.ndim==3 and x.shape[1]==7 and np.isfinite(x).all(),'Shape')
    z=x-x.mean(2,keepdims=True)
    norm=np.sqrt(np.sum(z*z,axis=2))
    require(min(norm.ravel())>0.,'Degenerate short history')
    unit=z/norm[:,:,None]
    cor=[(unit[:,i]*unit[:,j]).sum(1) for i,j in PAIRS]
    return np.column_stack(cor+[np.log(norm[:,i]/norm[:,0]) for i in [1,2,6,3]])


def targets(base,e,d):
    grid=tp.case_grid()
    _,_,panel,_=tp.tc.read_inputs(base,e,d,read(tp.mt.OUT)['market'])
    truth=pc.truth()
    obs={}
    for k,interval in PLAN['calendar'].items():
        dates=grid['core' if k=='short' else k]
        require(np.array_equal(dates['rows'],np.arange(*interval)),'Panel dates')
        obs[k]={}
        for s in PLAN['sources']:
            a=panel(dates['dates'],PLAN['clock'],s)
            close(abs(a['price']-a['current']).max(),0.,1.e-12)
            y=features(np.array([[a[i] for i in FIELDS]]))[0]
            ref=truth[k][s]
            for index,item in enumerate(('pq','ps','now','future','lag','qs_route','rise','output')):
                close(y[index],ref[item],1.e-11)
            obs[k][s]=y.tolist()
    return obs


def weights(g):
    """Generate adjacent differences with exactly the same endpoints as the real observations."""
    require(g.shape[0]==69 and g.shape[2]==4,'Response grid')
    t=np.arange(53,68)[:,None]-np.arange(69)
    def level(i,h=0):
        return np.where((t+h>=0)[:,:,None],g[t+h,i],0.)
    def growth(i,h=0):
        return level(i,h)-level(i,h-1)
    a=np.stack([growth(0),growth(1),growth(2),level(4)-level(0),growth(0,1),
                growth(0,-1),growth(11)-growth(10)])
    return np.ascontiguousarray(a.reshape(7*15,-1).T)


def draw(n,seed):
    rng=np.random.default_rng(seed)
    return rng.integers(2,size=(n,69,4),dtype=np.int8)*2-1


def simulate(g,tapes):
    w=weights(g)
    out={k:[] for k in PLAN['calendar']}
    for i in range(0,len(tapes),PLAN['chunk']):
        signs=tapes[i:i+PLAN['chunk']]
        x=(signs.reshape(len(signs),-1)@w).reshape(-1,7,15)
        for k,(lo,hi) in PLAN['calendar'].items():
            require(lo==53 and hi<=68,'Growth window')
            out[k].append(features(x[:,:,:hi-lo]))
    return {k:np.vstack(v) for k,v in out.items()}


def square(x,mat):
    return np.sum((x@mat)*x,axis=-1)


def rank(test,x):
    # A tie at the observation counts in the tail.
    high=test>=x
    n=len(test)
    return dict(count=int(high.sum()),half=int(high[:n//2].sum()),
                plus_one=float((1+high.sum())/(1+n)),value=float(x))


def score(train,reference,obs):
    mu,sd=train.mean(0),train.std(0,ddof=1)
    require(sd.min()>0. and np.isfinite(sd).all(),'Scale')
    t=(train-mu)/sd
    corr=t.T@t/(len(train)-1)
    v=(reference-mu)/sd
    y=(np.array(obs)-mu)/sd
    groups={}
    for label,cols in PLAN['groups'].items():
        S=corr[np.ix_(cols,cols)]
        spec=y[cols]
        held=v[:,cols]
        z=groups[label]=dict(sup=rank(abs(held).max(1),abs(spec).max()),
                             ridges=[])
        for a in RIDGE:
            A=np.linalg.inv((1.-a)*S+a*np.eye(len(cols)))
            z['ridges'].append(rank(square(held,A),square(spec,A)))
    return dict(groups=groups,standard=y.tolist())


def cases(group,key,market,train,ref):
    model=pr.model(key,'joint') if group=='j' else pc.instance(group,key)
    g,qual=pc.ms.response(model)
    if group in ('p','j'):
        qual.pop('share_error')
    z=simulate(g,train)
    v=simulate(g,ref)
    win={}
    for k in PLAN['calendar']:
        win[k]=dict(mean=z[k].mean(0).tolist(),sd=z[k].std(0,ddof=1).tolist(),
                    bands=np.quantile(v[k],PLAN['bands'],axis=0).tolist(),
                    surveys={s:score(z[k],v[k],obs) for s,obs in market[k].items()})
    return dict(quality=qual,periods=win)


def flat(v):
    for group,designs in v['cases'].items():
        for name,c in designs.items():
            for clock,h in c['periods'].items():
                for source,w in h['surveys'].items():
                    for k,stats in w['groups'].items():
                        cond=dict(group=group,key=name,window=clock,source=source,features=k)
                        for x,y in zip(['sup',*RIDGE],[stats['sup'],*stats['ridges']],strict=True):
                            yield dict(**cond,statistic=x,**y)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(set(PLAN['pcg64']))==2 and
            PLAN['calendar']==pc.PLAN['dates'] and list(v['cases'])==list(KEYS),'Scope')
    truth=pc.truth()
    for group,cases_ in v['cases'].items():
        require(list(cases_)==KEYS[group],'Coverage')
        for rec in cases_.values():
            qual=rec['quality']
            require(qual['neutral']==3 and qual['linear']<1.e-8 and qual['hedge']<1.e-7 and
                    qual['slack']>0. and list(rec['periods'])==list(PLAN['calendar']),'Policy')
            for k,h in rec['periods'].items():
                q=np.array(h['bands'])
                require(q.shape==(3,12) and np.all(q[1:]>=q[:-1]) and
                        min(h['sd'])>0. and list(h['surveys'])==PLAN['sources'],'Summary')
                for s,r in h['surveys'].items():
                    obs=v['targets'][k][s]
                    for i,z in enumerate(('pq','ps','now','future','lag','qs_route','rise','output')):
                        close(obs[i],truth[k][s][z],1.e-11)
                    normalized=(np.array(obs)-h['mean'])/h['sd']
                    close(abs(normalized-r['standard']).max(),0.,1.e-11)
                    require(list(r['groups'])==list(PLAN['groups']),'Distances')
                    for name,detail in r['groups'].items():
                        require(len(detail['ridges'])==len(RIDGE),'Shrinkage')
                        close(detail['sup']['value'],max(abs(normalized[PLAN['groups'][name]])),1.e-11)
    n=PLAN['eval']
    for row in flat(v):
        require(0<=row['half']<=n//2 and 0<=row['count']-row['half']<=n//2
                and np.isfinite(row['value']) and row['value']>=0.,'Distance')
        close((1+row['count'])/(n+1),row['plus_one'],1.e-15)
    return v


def run(base,e,d,out):
    private_directory(out)
    market=targets(base,e,d)
    train,ref=[draw(n,seed) for n,seed in zip([PLAN['train'],PLAN['eval']],PLAN['pcg64'],strict=True)]
    hashes={}
    for tag,t in [('train',train),('eval',ref)]:
        np.save(out/(tag+'.npy'),t,allow_pickle=False)
        hashes[tag]=digest(out/(tag+'.npy'))
    v=dict(plan=PLAN,sha256_lf=fingerprints(FILES),targets=market,tapes=hashes,cases={})
    for group,names in KEYS.items():
        result=v['cases'][group]={}
        for name in names:
            result[name]=cases(group,name,market,train,ref)
            print(group,name,flush=True)
    validate(v)
    return finish(out,v,{'distances.csv':list(flat(v))})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('base','e','d','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    a=cli.parse_args()
    if a.base is None:
        require(not a.publish and all(z is None for z in [a.out,a.e,a.d]),'Arguments')
        validate(read(OUT))
    else:
        record=run(a.base,a.e,a.d,a.out)
        if a.publish:
            write_json(OUT,record)
