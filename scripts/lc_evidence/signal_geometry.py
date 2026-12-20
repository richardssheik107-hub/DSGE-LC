"""Separate forecast projections from a purely mechanical change of contemporaneous covariance."""
import argparse
from pathlib import Path

import numpy as np

from .record import (ROOT, VERIFY, read, rows, check_hashes, close, require, fingerprints,
                     private_directory, digest, write_json, finish, months)


def ref(s):
    return VERIFY/f'lc_evidence_{s}_20261220.json'


INFO,PAIR,START,CLOCK = map(ref,('information_blocks','planning_review','start_rigidity','schedule_split'))
OUT = ref('signal_geometry')
FILES = [INFO,PAIR,START,CLOCK,Path(__file__).resolve()]
PLAN = dict(grid=1152,calendar=['2020-01','2025-03'],start=35,
            drop=dict(all=[],june=[41],both=[40,41]),cushion=1.e-7,
            note='No re-fit. Fix each output impulse and update the projection of its innovations. '
                 'Visible projections may use arbitrary contemporaneous co-movements. '
                 'Unobserved residuals vanish on observed coordinates. '
                 'Constant second moments for each forecast component across dates.')


def peak(x):
    return float(np.max(abs(x)))


def metric(t,n=63):
    """Centered sum of squares in lag coordinates, without making a month-by-month filter."""
    ks = np.arange(n)
    count = np.isin(ks[:,None]+ks,t).astype(float)
    raw = np.diag(count.sum(0))
    return raw-count.T@count/len(t),raw


def geometry(q,F,A):
    """Centered Q norm, and -twice centered announcement-execution cross-products."""
    B = q.T@A@q
    z = F.T@A@(q-F)
    return (B+B.T)/2,-z-z.T


def ray(B,D):
    """Rayleigh upper endpoint and a normalized shock direction, no symmetric whitening."""
    inv = np.linalg.inv(np.linalg.cholesky(B))
    u = inv@D@inv.T
    d,w = np.linalg.eigh((u+u.T)/2)
    r = inv.T@w[:,-1]
    r /= np.linalg.norm(r)
    if r[0]<0:
        r = -r
    close(float(r@D@r/(r@B@r)),float(d[-1]),1.e-8)
    return float(d[-1]),r


def forecast(q,gamma,coeff):
    """q consists of log-change impulse coefficients at lags 0 to 62."""
    f = gamma*q
    f[0] = q[0]*coeff
    return f


def coordinates(case):
    visible = np.zeros(3,dtype=bool)
    visible[case['known']] = True
    return visible


def envelope(q,gamma,mu,visible,A):
    full = np.arange(3)
    actual = []
    loose = []
    for name,alpha,allowed in [('visible',mu,full if visible.any() else []),
                               ('hidden',0.,full[~visible])]:
        B,D = geometry(q,forecast(q,gamma,alpha),A)
        bound,direction = ray(B,D)
        loose.append((bound,name,direction))
        if len(allowed):
            ix = np.ix_(allowed,allowed)
            v,r = ray(B[ix],D[ix])
            # Certify the endpoint with a conservative positive-definiteness margin.
            np.linalg.cholesky((v+PLAN['cushion'])*B[ix]-D[ix])
            extended = np.zeros(3)
            extended[allowed] = r
            actual.append((v,name,extended))
    best = lambda seq:max(seq,key=lambda z:z[0])
    return best(actual),best(loose)


def ratio_parts(y,f,A,raw):
    centered = float(y@A@y)
    require(centered>0,'Output scale')
    total = float(-2*(f@A@(y-f))/centered)
    cross = float(-2*(f@raw@(y-f))/centered)
    means = float(2*(f@(raw-A)@(y-f))/centered)
    upper = float(.5*y@(raw-A)@y/centered)
    close(cross+means,total,1.e-10)
    require(means<=upper+1.e-9,'Centering')
    return dict(contrast=total,raw=cross,means=means,mean_ceiling=upper)


def inspect(q,gamma,mu,visible,A,raw,record):
    """A rank-one free covariance reveals the whole sign through any nonzero visible loading."""
    f = forecast(q,gamma,mu*visible)
    B,D = geometry(q,f,A)
    bound,u = ray(B,D)
    close(bound,record['maximum'],1.e-8)
    require(abs(u[visible]).max()>1.e-8 and abs(u[~visible]).max()>1.e-8,'Rank-one revelation')
    actual = q@u
    old = ratio_parts(actual,f@u,A,raw)
    revised = ratio_parts(actual,forecast(q,gamma,mu)@u,A,raw)
    close(old['contrast'],bound,1.e-8)
    now = q[0]*u
    observed = float(now[visible].sum())
    hidden = float(now[~visible].sum())
    require(revised['raw']<1.e-10,'Full projection')
    return dict(unit=u.tolist(),components=now.tolist(),observed=observed,hidden=hidden,
                cancellation=float(abs(observed+hidden)/(abs(observed)+abs(hidden))),
                variance_ratio=float(u@B@u/((u*u)@np.diag(B))),
                old=old,reprojected=revised)


def robust(left,right,low,high):
    """Maximize F(y-F) over a rectangle. Relax all publication intervals independently."""
    require(np.all(left<=right) and np.all(low<=high),'Intervals')
    def cross(x):
        y = np.clip(.5*x,left,right)
        return y*(x-y)
    best = float(np.maximum(cross(low),cross(high)).sum())
    c = (low+high).mean()/2
    ceiling = float(np.maximum((low-c)**2,(high-c)**2).sum())
    require(best<0 and ceiling>0,'No strictly positive lower bound')
    return float(-2*best/ceiling)


def observed(panel,dates,t,target):
    sample = [panel[dates[j]] for j in t]
    y,f,m,v,l,h,low,high = np.array([[float(r[k]) for k in
        ('book','plan','miss','version','low','high','ylo','yhi')] for r in sample]).T
    require(peak(y-f-m-v)<1.e-12 and np.all(l<=f) and np.all(f<=h) and
            np.all(low<=f+m+1.e-12) and np.all(f+m<=high+1.e-12),'Publication support')
    n = len(t)
    A = np.eye(n)-np.ones((n,n))/n
    parts = ratio_parts(y,f,A,np.eye(n))
    close(parts['contrast'],target,1.e-12)
    b = (y-y.mean())@(y-y.mean())
    first,version = -2*f@m/b,-2*f@v/b
    close(parts['raw'],float(first+version),1.e-12)
    return dict(**parts,n=n,first=float(first),version=float(version),
                book_floor=robust(l,h,y,y),release_floor=robust(l,h,low,high))


def source(base,info):
    root = base/'排产时点_20261220'
    require(info==read(root/'排产信息/audit.json'),'Information audit changed')
    folder = root/'排产准备'
    require(digest(folder/'audit.json')==read(PAIR)['original'],'Planning cases')
    cases = read(START)['cases']+read(folder/'audit.json')['cases']
    require(len(cases)==PLAN['grid'],'Designs')
    for i,r in enumerate(cases):
        file = root/'建设安排'/f'load{i:03}.npy' if i<288 else folder/f'group{i-288:03}.npy'
        require(digest(file)==r['pulse'],'Impulse hash')
        a = np.load(file,allow_pickle=False)
        c = r['case']
        visible = coordinates(c)
        mu = 1/(1+c['ratio']) if visible.any() else 0.
        gamma = r.get('announced',1.)
        theta = r.get('target',1.)
        close(gamma,mu+(1-mu)*theta,1.e-12)
        require(0<=mu<=gamma<=1 and a.shape==(69,21,4) and
                peak(a[:,[1,4],3])<1.e-10,'Information set')
        qty = a[:63,1,:3]
        q = np.diff(qty,axis=0,prepend=np.zeros((1,3)))
        require(peak(a[:62,4,:3]-qty[:-1]-theta*q[1:])<1.e-10,'Schedule date')
        yield i,q,gamma,mu,visible


def review(base):
    info = read(INFO)
    check_hashes(info,[ROOT/k for k in info['sha256_lf']])
    dates = months(*PLAN['calendar'])
    panel = rows(base/'合同与生产_20261220/排产分解/正式核验/monthly.csv',
                 read(CLOCK)['local_sha256']['monthly.csv'])
    lookup = {r['month']:r for r in panel}
    report,matrices,ledger = {},{},[]
    for name,drop in PLAN['drop'].items():
        t = np.setdiff1d(np.arange(PLAN['start'],len(dates)),drop)
        ref_block = info['windows'][name]
        matrices[name] = metric(t)
        report[name] = dict(observed=observed(lookup,dates,t,ref_block['target']),
                            separated=ref_block['restrictions']['separated']['gap']['actual_dates']['maximum'])
    for i,q,gamma,mu,visible in source(base,info):
        for name,(A,raw) in matrices.items():
            d = report[name]
            old = info['windows'][name]['restrictions']['free']['gap']['actual_dates']
            if i==old['id']:
                d['anomaly'] = dict(index=i,**inspect(q,gamma,mu,visible,A,raw,old))
            best,relaxed = envelope(q,gamma,mu,visible,A)
            ledger.append(dict(index=i,window=name,projected=best[0],mode=best[1],
                               unconstrained=relaxed[0],other=relaxed[1]))
            for label,(value,mode,direction) in [('projected',best),('loose',relaxed)]:
                if label not in d or d[label]['maximum']<value:
                    d[label] = dict(maximum=value,mode=mode,index=i,unit=direction.tolist())
    for name,d in report.items():
        print(name,d['projected'],d['loose']['maximum'],d['anomaly']['reprojected'],flush=True)
    return report,ledger


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['windows'])==list(PLAN['drop']),'Calendar')
    info = read(INFO)
    for name,r in v['windows'].items():
        old = info['windows'][name]
        m = r['observed']
        require(m['n']==28-len(PLAN['drop'][name]) and
                min(m['release_floor'],m['book_floor'])>0 and
                m['contrast']>m['mean_ceiling']>=m['means'],'Sample moments')
        close(m['contrast'],old['target'],1.e-12)
        close(m['first']+m['version'],m['raw'],1.e-12)
        close(m['raw']+m['means'],m['contrast'],1.e-12)
        for label in ('projected','loose'):
            j = r[label]
            require(0<=j['index']<PLAN['grid'] and j['mode'] in ('visible','hidden'),'Ray')
            close(np.linalg.norm(j['unit']),1.,1.e-12)
        close(r['separated'],old['restrictions']['separated']['gap']['actual_dates']['maximum'])
        limit = r['projected']['maximum']
        require(r['separated']<=limit+1.e-8 and limit<=r['loose']['maximum']+1.e-8
                and r['loose']['maximum']+PLAN['cushion']<m['contrast'],'Relaxation order')
        a = r['anomaly']
        z = old['restrictions']['free']['gap']['actual_dates']
        require(z['id']==a['index'] and a['observed']*a['hidden']<0 and
                0<a['variance_ratio']<1 and a['reprojected']['raw']<=1.e-10 and
                a['reprojected']['contrast']<=limit+1.e-8,'Rank-one signaling')
        close(a['old']['contrast'],z['maximum'],1.e-8)
        close(a['cancellation'],abs(a['observed']+a['hidden'])/(abs(a['observed'])+abs(a['hidden'])))
    return v


def run(base,out):
    sig = fingerprints(FILES)
    location = private_directory(out)
    report,ledger = review(base)
    require(len(ledger)==PLAN['grid']*3,'Every date and every case')
    v = validate(dict(plan=PLAN,windows=report,sha256_lf=sig))
    return finish(location,v,{'directions.csv':ledger})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    record = run(args.base,args.out)
    if args.publish:
        write_json(OUT,record)
