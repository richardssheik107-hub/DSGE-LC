"""An endpoint bound for adjacent changes and next-period pricing, not a rejection test."""
import argparse
from pathlib import Path

import numpy as np

from . import expiry_clock as ec, marginal_timing as mt
from .record import VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,require,rows,write_json

mw = mt.mw
FILES = list(dict.fromkeys([*mt.FILES,mt.OUT,*ec.FILES,ec.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_forecast_boundary_20261223.json'
PLAN = dict(samples=ec.PLAN['sample'],clock=['tenth','early','trailing','monthly_spot','monthly'],
            unit=['real','nominal'],change=['log','simple'],price=['close','settle'],
            main=['chain','tenth','real','log','close'],min_window=10,draws=16384,block=2048,
            seeds=[202612231241,202612231242,202612231243,202612231244],
            notes='Date alignment is required. No interior deletion. Ratio of expected '
            'centered cross products is not the expectation of a ratio. Simulations condition '
            'on each local design. No fit or tests of the global model.')


def center(x):
    return x-np.mean(x,axis=-1,keepdims=True)


def statistics(x,b,y):
    require(x.shape==b.shape==y.shape and np.max(abs(x[...,1:]-y[...,:-1]))<1.e-11,
            'Only adjacent changes')
    z,u = x-b,y-b
    T = x.shape[-1]
    def cov(a,d):
        return np.sum(center(a)*center(d),axis=-1)/(T-1)
    vx,vb,vu = cov(z,z),cov(b,b),cov(u,u)
    raw = cov(z,u)
    diff = raw-vb/(2*T)
    require(np.min([vx,vb,vu])>0,'No variation')
    return dict(raw=raw,vx=vx,vb=vb,vu=vu,excess=diff,
                standardized=diff/np.sqrt(vx*vu),minimum=np.maximum(0.,diff)/(np.sqrt(vx)+np.sqrt(vu)+np.sqrt(vb)/T),
                constant_margin=raw-(np.sqrt(2*vb*vu)-vu)/T,
                horizon=T)


def history(data):
    return {k:float(v) for k,v in statistics(data['growth'],data['premium'],data['forward']).items()}


def empirical(folder):
    v = ec.validate(read(ec.OUT))
    table = rows(folder/'levels.csv',v['local_sha256']['levels.csv'])
    designs = []
    periods = []
    for sample,n in PLAN['samples'].items():
        for key in PLAN['clock']:
            part = [r for r in table if r['clock']==key][-n:]
            require(len(part)==n and all(u['target_dates']==w['current_dates'] for u,w in
                    zip(part[:-1],part[1:],strict=True)),'Dates')
            for unit in PLAN['unit']:
                for kind in PLAN['change']:
                    for price in PLAN['price']:
                        p = ec.panel(part,unit,kind,price)
                        ref = v['results'][sample][key][unit][kind][price]
                        for name,(i,j) in ec.PLAN['pairs'].items():
                            close(float(np.corrcoef(p[i],p[j])[0,1]),ref[name]['corr'],1.e-10)
                        identity = [sample,key,unit,kind,price]
                        value = history(p)
                        designs.append(dict(key=identity,**value))
                        if identity==PLAN['main']:
                            for w in range(PLAN['min_window'],n+1):
                                for i in range(n+1-w):
                                    z = history({name:q[i:i+w] for name,q in p.items()})
                                    periods.append(dict(start=part[i]['month'],end=part[i+w-1]['month'],**z))
    require(designs[0]['key']==PLAN['main'],'Benchmark')
    return designs,periods


def loadings(a):
    t = np.arange(48,68)
    lags = t[:,None]-np.arange(len(a))
    def level(i,j):
        return np.where((i>=0)[:,:,None],a[i,j,:3],0.).reshape(len(t),-1)
    spot = level(lags,0)
    x = spot-level(lags-1,0)
    b = level(lags,4)-spot
    y = level(lags+1,0)-spot
    require(abs(a[:,:,3]).max()<1.e-11 and abs((x[1:]-y[:-1])).max()<1.e-11,'Clock')
    u = np.zeros_like(x)
    u.reshape(len(t),-1,3)[np.arange(len(t)),t+1] = a[0,0,:3]
    close(abs(u-(y-b)).max(),0.,1.e-10)
    return x,b,y


def exact(x,b,y):
    """Rademacher mean and variance of the unstandardized excess."""
    T = len(x)
    z,u = x-b,y-b
    close(abs(x[1:]-y[:-1]).max(),0.,1.e-11)
    close(abs(np.triu(z@u.T)).max(),0.,1.e-11)
    close(abs(np.triu(b@u.T)).max(),0.,1.e-11)
    close(abs((x[0]@u.T)).max(),0.,1.e-11)
    close(abs(u@u.T-np.eye(T)*np.sum(u[0]**2)).max(),0.,1.e-11)
    zb,ub,bb = map(lambda w:w-w.mean(0),[z,u,b])
    A = (zb.T@ub-bb.T@bb/(2*T))/(T-1)
    A = .5*(A+A.T)
    mean = float(np.trace(A))
    var = float(2*np.sum(np.triu(A,1)**2)*2)
    zb2,ub2,bb2 = [float(np.sum(w*w)/(T-1)) for w in [zb,ub,bb]]
    once = u[:-1].sum(0)
    raw = float(np.sum(zb*ub)/(T-1))
    end = float(((b[-1]-b[0])@once-once@once)/(T*(T-1)))
    close(raw,end,1.e-13)
    close(mean,raw-bb2/(2*T),1.e-14)
    bound = (np.sqrt(2*bb2*ub2)-ub2)/T
    require(raw<=bound+1.e-14 and mean<0,'Endpoint inequality')
    return dict(expectation=mean,sd=float(np.sqrt(var)),moment_ratio=mean/np.sqrt(zb2*ub2),
                constant_bound=bound,raw=raw,variance=[zb2,ub2,bb2])


def finite(x,b,y,target):
    """The same sign histories for all designs, omitting only inactive collateral."""
    mat = np.ascontiguousarray(np.vstack([x,b,y[-1:]]).T)
    result = []
    for seed in PLAN['seeds']:
        gen = np.random.Generator(np.random.PCG64(seed))
        events = 0
        exceed = 0
        avg = 0.
        for _ in range(PLAN['draws']//PLAN['block']):
            tape = 2.*gen.integers(0,2,size=(PLAN['block'],69,4),dtype=np.int8)[:,:,:3].reshape(-1,207)-1.
            g = tape@mat
            z = statistics(g[:,:20],g[:,20:40],np.c_[g[:,1:20],g[:,-1]])
            events += int(np.count_nonzero(z['excess']>0))
            exceed += int(np.count_nonzero(z['standardized']>=target))
            avg += float(z['excess'].sum())/PLAN['draws']
        result.append([events,exceed,avg])
    return result

def validate(v):
    check_hashes(v,FILES)
    src = mt.validate(read(mt.OUT))
    require(v['plan']==PLAN and list(v['cases'])==list(src['cases']),'Source and scope')
    src_ec = ec.validate(read(ec.OUT))
    exp = [[s,k,u,c,p] for s in PLAN['samples'] for k in PLAN['clock'] for u in PLAN['unit']
           for c in PLAN['change'] for p in PLAN['price']]
    for key,item in zip(exp,v['market'],strict=True):
        require(item['key']==key,'Empirical panel')
        T = PLAN['samples'][key[0]]
        ref = src_ec['results']
        for h in key:
            ref = ref[h]
        sx,sb,sy = ref['now']['sd_x'],ref['now']['sd_y'],ref['next']['sd_y']
        xy = ref['serial']['corr']*sx*sy
        xb = ref['now']['corr']*sx*sb
        by = ref['next']['corr']*sb*sy
        raw = xy-xb-by+sb**2
        close(item['raw'],raw,1.e-12)
        close(item['vx'],sx*sx+sb*sb-2*xb,1.e-12)
        close(item['vu'],sy*sy+sb*sb-2*by,1.e-12)
        close(item['vb'],sb*sb,1.e-12)
        close(item['excess'],raw-sb**2/(2*T),1.e-12)
        close(item['standardized'],item['excess']/np.sqrt(item['vx']*item['vu']),1.e-11)
        den = np.sqrt(item['vx'])+np.sqrt(item['vu'])+np.sqrt(item['vb'])/T
        close(item['minimum'],max(item['excess'],0.)/den,1.e-11)
        close(item['constant_margin'],raw-(np.sqrt(2*item['vb']*item['vu'])-item['vu'])/T,1.e-11)
        require(item['horizon']==T,'Length')
    require(len(v['rolling'])==21-PLAN['min_window'],'Rolling windows')
    for w,summary in enumerate(v['rolling'],PLAN['min_window']):
        require(summary['horizon']==w and 0<=summary['positive']<=summary['n']==21-w and
                summary['low']<=summary['high'],'Overlapping blocks')
    N = PLAN['draws']
    for name,case in v['cases'].items():
        require(case['source']==src['cases'][name]['files'][0] and len(case['tests'])==99,'Impulse archive')
        for k,rec in enumerate(case['tests']):
            r = rec['exact']
            z,u,b = r['variance']
            close(r['expectation'],r['raw']-b/40,1.e-14)
            close(r['constant_bound'],(np.sqrt(2*b*u)-u)/20,1.e-14)
            close(r['moment_ratio'],r['expectation']/np.sqrt(z*u),1.e-11)
            require(r['expectation']<0. and r['sd']>0. and r['raw']<=r['constant_bound']+1.e-14,
                    'Bound')
            require(k==rec['index'] and len(rec['mc'])==len(PLAN['seeds']),'Design')
            for positive,above,avg in rec['mc']:
                require(0<=positive<=N and 0<=above<=N and np.isfinite(avg),'Simulations')
    return v


def run(root,levels,out):
    private_directory(out)
    emp,roll = empirical(levels)
    summaries = []
    for w in range(PLAN['min_window'],21):
        z = [r['standardized'] for r in roll if r['horizon']==w]
        summaries.append(dict(horizon=w,n=len(z),low=min(z),high=max(z),positive=sum(i>0 for i in z)))
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,market=emp,rolling=summaries,cases={})
    target = emp[0]['standardized']
    print('reference',emp[0],flush=True)
    for name in mw.mn.PLAN['names']:
        folder = root/'消息批次A'/name
        _,a = mw.load(folder)
        group = v['cases'][name] = dict(source=digest(folder/'audit.json'),tests=[])
        for k,g in enumerate(a):
            h = loadings(g)
            item = dict(index=k,exact=exact(*h),mc=finite(*h,target))
            group['tests'].append(item)
            if (k+1)%11==0:
                print(name,k+1,flush=True)
    return finish(out,validate(v),{'intervals.csv':roll})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','levels','out'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.root is None:
        require(not args.publish and args.out is None and args.levels is None,'Provide inputs')
        validate(read(OUT))
    else:
        v = run(args.root,args.levels,args.out)
        if args.publish:
            write_json(OUT,v)
