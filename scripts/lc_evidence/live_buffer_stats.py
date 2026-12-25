"""Use pre-window quantities for the cost comparison, not the direction of a spread."""
import argparse
from pathlib import Path
import numpy as np
from . import live_buffer as buf,live_split as split,live_cover as cover,emp_screen as screen
from .record import VERIFY,check_hashes,fingerprints,finish,private_directory,require,read,write_json,months,mapped

OUT = VERIFY/'lc_evidence_live_buffer_20261225.json'
FILES = list(dict.fromkeys([*buf.FILES,*split.FILES,split.OUT,*cover.FILES,cover.OUT,
                            *screen.FILES,Path(__file__).resolve()]))
P = buf.PLAN
N = P['draws']
KEYS = ['p_q','q_sd','p_sd','b_sd','s_sd','u_sd','u_b','u_s','u_k']
NEW = ['d_sd','d_b','d_s','d_k','share_b','share_s','share_k','u_d']
SCOPE = ['free','main','gross']


def target(z):
    # Finite-calendar expected sample variances. No ergodic wealth assumption.
    h = P['windows'][0]
    end = P['burn']+h
    a = z['W']
    coeff = []
    for _ in range(end):
        coeff.append(z['M'][[17,4]]@a)
        a = z['T']@a
    k = np.arange(P['burn'],end)[:,None]-np.arange(end)
    d = np.diff(np.where((k>=0)[:,:,None,None],np.array(coeff)[k],0.),axis=0)
    var = ((d-d.mean(0))**2).sum((0,1,3))/(h-2)
    require(var.min()>0,'Positive dispersion')
    return float(np.sqrt(var[0]/var[1]))


def backward(study,run):
    _,ends,_,_,_ = split.stock.load(study)
    train = months('2023-06','2024-04')
    routes = mapped(screen.cal.source(run,'routes'),'month')
    dt = np.array([float(ends[t]['downstream_t']) for t in train])
    flow = np.array([float(routes[t]['primary_t']) for t in train])
    require(round(float(np.median(dt/flow)),6)==P['scale']['primary'] and
            all(cover.scale(k)==v for k,v in P['scale'].items()),'Survey scales')
    return float(np.std(np.diff(np.log(dt)))/np.std(np.diff(np.log(flow))))


def metrics(p,q,b,s,u,d=None):
    """All inputs are logs at levels or log spreads computed before slicing."""
    gp,gq,gu = [np.diff(y,axis=1) for y in (p,q,u)]
    b,s = b[:,1:],s[:,1:]
    X = np.stack((np.ones_like(gp),gp,gq),axis=2)
    blocks = [b,s,b-s,gu]
    if d is not None:
        gd = np.diff(d,axis=1)
        blocks.extend([gd,gu-gd])
    y = np.stack(blocks,axis=2)
    require(np.all(np.linalg.matrix_rank(X)==3),'Controls')
    w = y-X@(np.linalg.pinv(X)@y)
    size = np.linalg.norm(w,axis=1,keepdims=True)
    require(size.min()>1e-13,'Finite historical and simulated variation')
    w = w/size
    cross = w[:,:,3:].transpose(0,2,1)@w[:,:,:3]
    ss = np.std(np.stack([gq,gp,b,s,gu],axis=-1),axis=1,ddof=1)
    val = np.column_stack([screen.correlation(gp,gq),ss,cross[:,0]])
    if d is not None:
        val = np.column_stack((val,np.std(gd,axis=1,ddof=1),cross[:,1],cross[:,2],screen.correlation(gu,gd)))
    require(np.isfinite(val).all(),'Finite moments')
    return val


def obs(study,run):
    panel = split.load(study)[10]
    def log(k):
        return np.log([[a[k] for a in panel]])
    x = metrics(log('spot')-log('cpi'),log('q'),log('close1')-log('spot'),
                log('close2')-log('close1'),log('U'),log('D'))
    actual = dict(zip(KEYS+NEW,x[0].tolist(),strict=True))
    same = split.stats(split.links(panel))
    for name,source in [('u','U'),('d','D'),('share','R')]:
        for term in ['b','s','k']:
            require(abs(actual[name+'_'+term]-same[source+'_'+term])<1e-10,'Survey comparison')
    tall = {}
    for kind,h in screen.cal.PLAN['periods'].items():
        if kind in ['prior','extended']:
            z = screen.historic(run,kind)
            values = screen.stats(z)[0]
            tall[str(z.shape[1])] = dict(zip(screen.COLS,values.tolist(),strict=True))
    require(set(tall)=={'22','26'},'Extended windows')
    return actual,tall


def summaries(a,labels):
    require(a.shape==(N,len(labels)),'All simulations')
    return {k:[float(v) for v in row] for k,row in zip(labels,np.quantile(a,[.05,.5,.95],axis=0).T,strict=True)}


def assess(z,i,tape,extra):
    index = buf.CASES[i][0] if extra else i
    if not extra:
        z = dict(z,M=np.vstack([z['M'],z['M'][6]@z['T']]))
    paths = screen.simulate(z,index,tape)
    train = np.diff(paths[:,:11],axis=1)
    ratio = train[:,:,17].std(1)/train[:,:,4].std(1) if extra else None
    x = paths[:,:17]
    result = {}
    for j,key in enumerate(SCOPE):
        a = metrics(x[:,:,5],x[:,:,4],x[:,:,6]-x[:,:,5],x[:,:,-1]-x[:,:,6],x[:,:,7+j],
                    x[:,:,17] if extra else None)
        fields = KEYS+NEW if extra else KEYS
        result[key] = dict(metrics=summaries(a,fields),
                           signed=int(((a[:,6]<0)&(a[:,7]>0)).sum()))
        if extra:
            result[key].update(both=int(((a[:,10]>0)&(a[:,11]<0)).sum()),
                               pair=int(((a[:,10]>0)&(a[:,11]<0)&(a[:,13]<0)&(a[:,14]>0)).sum()))
    late = {}
    for n in [22,26]:
        late[str(n)] = summaries(screen.stats(paths[:,:n]),screen.COLS)
    return dict(stock=result,extended=late),ratio


def classify(value,targets):
    return np.argmin(abs(np.log(np.asarray(value)[...,None]/np.asarray(targets))),axis=-1)


def solve(study,run,local,out):
    private_directory(out)
    require(screen.B==P['burn'],'Burn length')
    tape = np.random.default_rng(P['seed']).choice([-1.,1.],size=(N,screen.B+26,8))
    previous = backward(study,run)
    detail,ranking,failed,retained = {},[],[],[]
    # Numerical work and training precede reading the scoring spread data below.
    for part,idx in enumerate(P['indices']):
        base,z = buf.supply.load(run/'局部B',idx)
        brief,_ = assess(z,idx,tape,False)
        detail['base'+str(idx)] = dict(artifact=base['artifact'],**brief)
        for scale in P['scale']:
            ids,targets,sim = [],[],[]
            for cost in P['eta']:
                i = buf.CASES.index((idx,scale,cost))
                info,z = buf.load(local/str(part),i)
                if not info['ok']:
                    failed.append([i,info['exception']])
                    continue
                keep = {k:v for k,v in info.items() if k!='version'}
                keep['ratio'] = target(z)
                keep['loss'] = abs(float(np.log(keep['ratio']/previous)))
                ids.append(i)
                targets.append(keep['ratio'])
                audit,ratio = assess(z,i,tape,True)
                detail[str(i)] = dict(**keep,**audit)
                sim.append(ratio)
                print(i,keep['ratio'],flush=True)
            if len(ids)!=len(P['eta']):
                continue
            labels = classify(sim,targets)
            chosen = ids[int(classify(previous,targets))]
            confusion = np.array([np.bincount(row,minlength=len(ids)) for row in labels])
            for j,c in enumerate(ids):
                for r,v in enumerate(sim[j]):
                    retained.append(dict(case=c,rep=r,ratio=v,choice=ids[labels[j,r]]))
            ranking.append(dict(index=idx,scale=scale,ids=ids,rules=targets,chosen=chosen,
                                confusion=confusion.tolist()))
    actual,extended = obs(study,run)
    results = dict(sha256_lf=fingerprints(FILES),design=P,training=previous,ranking=ranking,
                   failed=failed,observed=actual,extended=extended,scenarios=detail,
                   estimated=False,nonlinear=False)
    return finish(out,results,{'choice.csv':retained})


def validate(r):
    check_hashes(r,FILES)
    require(P==r['design'] and not r['estimated'] and not r['nonlinear'],'Design')
    cases = r['scenarios']
    require(len(cases)+len(r['failed'])==40,'All candidates')
    for entry in r['ranking']:
        ids = entry['ids']
        require([buf.CASES[i] for i in ids]==[(entry['index'],entry['scale'],v) for v in P['eta']]
                and entry['rules']==[cases[str(i)]['ratio'] for i in ids]
                and entry['chosen']==ids[int(classify(r['training'],entry['rules']))] and
                np.all(np.array(entry['confusion']).sum(1)==N),'Observed choice and simulated recovery')
    for tag,item in cases.items():
        extra = not tag.startswith('base')
        if extra:
            require(item['design']==list(buf.CASES[int(tag)]) and item['direction']<1e-7 and
                    item['mapping']<1e-6 and item['minimum']>0 and item['center']<1e-10 and
                    max(item['linear'],item['original'])<1e-8 and item['portfolio_error']<1e-7
                    and item['margin']>0 and item['neutral']==3,'Local gates')
        for view in SCOPE:
            section = item['stock'][view]
            require(0<=section['signed']<=N and (not extra or 0<=section['pair']<=section['both']<=N)
                    and list(section['metrics'])==(KEYS+NEW if extra else KEYS),'Stock comparisons')
            for triple in section['metrics'].values():
                require(triple==sorted(triple) and len(triple)==3 and np.isfinite(triple).all(),'Quantiles')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ['study','run','local','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    r = validate(solve(a.study,a.run,a.local,a.out))
    if a.public:
        write_json(OUT,r)
