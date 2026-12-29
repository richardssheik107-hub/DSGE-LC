"""#797. One constrained nonlinear search, direct checks, no censoring."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import dispatch_commit_profile as p
from .record import ROOT,require,read,digest,fingerprints


old = p.old
FILES = [*p.FILES,Path(__file__).resolve()]
FOLDER = 'profile797'
T = p.T
EPS = 1.e-9


def signature():
    require(read(p.REG)['tolerance']==dict(gate=T,physical=EPS,log=.01,interior=T,
            ftol=1.e-11,maxiter=120),'Unchanged nonlinear criteria')
    return old.canonical(fingerprints(FILES))


def phase_of(entries):
    first = {}
    for k in entries:
        prefix,s,t = k.rsplit('_',2)
        pair = int(s),int(t)
        first[prefix] = min(first.get(prefix,pair),pair)
    out = {}
    for k in entries:
        prefix,s,t = k.rsplit('_',2)
        out[k] = 'pilot' if first[prefix]==(int(s),int(t)) else 'remaining'
    return out


def inputs(lab):
    public = read(p.market.PUBLIC)
    p.market.verify(public)
    path = lab/p.run.FOLDER/'paired.json'
    require(digest(path)==public['archive'],'Signed #796 records')
    data = read(path)
    que = phase_of([k for k,v in data['decisions'].items() if v['flags'][-1]])
    require(len(que)==public['all']['addresses'][-1],'Every linear survivor')
    return data,que


def starts(lab,data,edition,lane):
    f = lab/p.run.FOLDER/f'{edition}{lane}.json'
    a = read(f)
    require(digest(f)==data['files'][f.stem] and a['proof']==digest(f.with_suffix('.npz'))
            and a['edition']==edition and a['lane']==lane and a['source']==p.run.signature(),
            'Corresponding LP starts')
    with np.load(f.with_suffix('.npz'),allow_pickle=False) as w:
        val = w['values']
        ends = np.r_[0,w['ends']]
    index,out = 0,{}
    for k,v in a['records'].items():
        index += sum('stats' in row for row in v['steps'])
        if v['steps'][-1]['ok']:
            x = val[ends[index-1]:ends[index]]
            require(len(x)==50 and x[-1]==1. and data['decisions'][k]['flags'][-1],'Primal start')
            out[k] = x
    require(index==len(ends)-1 and ends[-1]==len(val),'Proof tape complete')
    return out


def market(z,s,t,Q,I,P,F,truth):
    j = t+1
    r = I[0]+z['held1'][s]+z['reserve1'][s]
    h = I[j]+z['held2'][s,t]+z['reserve2'][s,t]
    pred = np.log([P[0]/z['P'],Q[0]/z['Q'],r/z['stock'],F/P[0],
                   P[j]/P[0],Q[j]/Q[0],h/r])
    obs = np.r_[truth[0],truth[1,:3]]
    cls = lambda u:(u>1.e-10).astype(int)-(u< -1.e-10).astype(int)
    same = bool(np.array_equal(cls(obs),cls(pred)))
    distance = float(np.max(abs(pred-obs)))
    return dict(sign=same,exact=bool(same and distance<=.01),distance=distance)


def assess(c,x):
    b,s,t = c['b'],c['s'],c['t']
    z = b['z']
    require(x.shape==(34,) and x[-1]==1.,'Normalized SLSQP point')
    base = dict(valid=False,witness=False,strict=False,anchored=False,funded=False)
    if not np.isfinite(x).all():
        return base
    Q,f,P,I,H = [c[k]@x for k in ('Q','f','P','I','H')]
    if min(Q.min(),P.min(),f.min(),x[23],I[0])<=0. or I.min()< -EPS:
        return base
    a = p.core.direct.replay(z,s,P[0],P[1:],f[0],f[1:],I[0],I[1:])
    y = c['trans']@x
    y[32:41] = np.r_[a['U1'],a['U2']]
    y[41:49] = a['V2']
    actual = p.audit.replay(c['r'],s,Q,f,P,I,H)
    check = market(z,s,t,Q,I,P,x[23],b['truth'])
    eq,de,lim,dl,net = p.residual(c,x)
    err = max(abs(a['g']-eq[0]),abs(a['H']-eq[1]),float(np.max(abs(actual['tight']-net))))
    require(err<=EPS,'Independent CES, inventory and procurement replay')
    spot = P-z['share']*y[32:41]
    interior = min(P.min(),f.min(),Q.min(),I[0],spot.min(),(spot+c['fee']).min())
    g,h = abs(a['g']),abs(a['H'])
    # The next queue keeps its old residual, so forbid the wider two-sided
    # E20 change allowed by the preliminary LP at that date.
    cap = T*(min(1.,z['spotref'])+(1.-z['late'])*min(1.,z['pref']))
    physical = max(float(np.max(c['hard']@x)),float(np.max(np.vstack(b['blocks'])@y)))
    finance = np.max(b['blocks'][0][-(12+9*len(p.core.planes.COEF)+18+2):
                                      -(12+9*len(p.core.planes.COEF)+18)]@y)
    mass = c['r']['prob2'][s,:,None]*c['r']['M2'][s,:,1:]
    values = (mass.T@P[1:])/mass.sum(0)
    gap = max(values[0]-x[23],x[23]-values[1],abs(x[23]-values[2]))
    require(abs(abs(eq[2])-abs(values[2]-x[23]))<1.e-12 and
            abs(finance+T-max(values[0]-x[23],x[23]-values[1]))<1.e-12,'Pricing directions')
    controls = bool(interior>T and physical<=EPS and g<=a['g_tol'] and I[0]*g<=T and
                    h<=cap and gap<=T)
    tight,anchored = (float(actual[k].min()) for k in ('tight','anchored'))
    witness = bool(controls and tight>=-T)
    strict = bool(witness and check['exact'])
    # Net labor income before household asset flows. E33.W is not imposed.
    income = actual['wage']**2/actual['worker']-actual['worker']
    return dict(valid=True,witness=witness,strict=strict,anchored=bool(witness and anchored>=-T),
                funded=bool(strict and anchored>=-T),physical=physical,inner=float(interior),
                g=g,H=h,price=float(gap),controls=controls,tight=tight,floor=anchored,
                difference=float(err),market=check,labor_balance=income.tolist())


def eligible(lab,que,code):
    success = {}
    for ed in 'AB':
        found = {}
        for lane in range(8):
            file = lab/FOLDER/'pilot'/f'{ed}{lane}.json'
            run = read(file)
            require(run['source']==code and run['phase']=='pilot' and run['edition']==ed
                    and run['lane']==lane and run['proof']==digest(file.with_suffix('.npz')),
                    'Pilot complete before remaining observations')
            found.update({k:any(a['strict'] for a in row['post']) for k,row in run['records'].items()})
        require(set(found)=={k for k,v in que.items() if v=='pilot'},'Fixed pilot addresses')
        success[ed] = sum(found.values())
    return success


def run(lab,edition,lane,phase):
    clock = perf_counter()
    folder = lab/FOLDER/phase
    require(not folder.is_relative_to(ROOT) and folder.resolve()==folder,'Local profiles only')
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f'{edition}{lane}.json'
    require(not path.exists() and not path.with_suffix('.npz').exists(),'Preserve all trials')
    code = signature()
    data,que = inputs(lab)
    if phase=='remaining':
        require(min(eligible(lab,que,code).values())>0,'Pilot gate')
    points = starts(lab,data,edition,lane)
    trial,records = [],{}
    for d,i,entry,r,ab,mask in p.run.products(lab,edition,lane):
        for s,t in np.argwhere(mask):
            k = f'{d}_{i}_{s}_{t}'
            if que.get(k)!=phase:
                continue
            c = p.make(entry,r,ab,i,int(s),int(t))
            w = points[k]
            require(np.max(np.vstack(c['b']['blocks'])@w)<=EPS,'Start passes original linear test')
            x = p.initial(c,w)
            y,status = p.optimize(c,x)
            trial.append([x,y])
            records[k] = dict(stats=status,post=[assess(c,u) for u in (x,y)])
        print(lane,edition,d,i,len(records),round(perf_counter()-clock,2),flush=True)
    require(set(records)=={k for k in points if que[k]==phase} and signature()==code,
            'Complete assigned sample, stable code')
    np.savez(path.with_suffix('.npz'),points=np.array(trial).reshape(-1,2,34))
    old.store(path,dict(id=797,source=code,edition=edition,lane=lane,phase=phase,
                       records=records,proof=digest(path.with_suffix('.npz'))))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--phase',choices=('pilot','remaining'),required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    cli.add_argument('--lane',type=int,choices=range(8),required=True)
    run(**vars(cli.parse_args()))
