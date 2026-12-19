"""Conditional calendar scores with uncertain quote timing and output versions, plus D replay."""
import argparse
from pathlib import Path

import numpy as np

from . import calendar_split as cal, grade_match as grade, turn_matched_report as pair
from .record import (HERE, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     measurement, private_directory, read, require, rows, write_json)

SPEC = HERE/'calendar_box_scope.json'
PLAN = read(SPEC)
FILES = list(dict.fromkeys([SPEC,Path(__file__).resolve(),*cal.FILES,cal.OUT,*grade.FILES,grade.OUT,
                            *pair.FILES,pair.OUT]))
OUT = VERIFY/'lc_evidence_calendar_box_20261220.json'
CASES = [(kind,p,q) for kind in ('raw','within') for p in ('monthly','all_dates')
         for q in ('national','first_rate','releases')]


def optimize(x,y,a,b,sign):
    """Minimize sign*(x+A u)'(y+B v), box radii already included, u,v in [-1,1]."""
    require(sign in (-1,1) and x.shape==y.shape==(a.shape[0],)==(b.shape[0],),'Bilinear dimensions')
    require(all(np.isfinite(t).all() for t in (x,y,a,b)),'Finite box')
    v0 = float(x@y)
    d,e,m = a.T@y,b.T@x,a.T@b
    def undecided(linear,coupling):
        radius = abs(coupling).sum(axis=1)
        return (abs(linear)<=radius+PLAN['roundoff_guard']) & (radius>0)
    f,g = undecided(d,m),undecided(e,m.T)
    swap = f.sum()>g.sum()
    if swap:
        d,e,m,f = e,d,m.T,g
    n = int(f.sum())
    require(n<=22,'Endpoint budget')
    best = np.inf
    for start in range(0,2**n,4096):
        ids = np.arange(start,min(start+4096,2**n))
        u = np.tile(np.where(sign*d<0,1.,-1.),(len(ids),1))
        u[:,f] = ((ids[:,None]>>np.arange(n))&1)*2.-1.
        slope = e+u@m
        loss = sign*(v0+u@d)-abs(slope).sum(axis=1)
        i = int(loss.argmin())
        if loss[i]<best:
            best = float(loss[i])
            first,second = u[i].copy(),np.where(sign*slope[i]<0,1.,-1.)
    u,v = (second,first) if swap else (first,second)
    px,qy = x+a@u,y+b@v
    require(np.linalg.norm(px)*np.linalg.norm(qy)>0,'Degenerate endpoint')
    close(float(px@qy),sign*best,1e-11)
    return sign*best,u,v,n


def sources(base,lab):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    raw = read(grade.OUT)
    grade.validate(raw)
    data = rows(lab/'品级匹配/source.csv',raw['local_sha256']['source.csv'])
    require([z['month'] for z in data]==cal.DATES,'Certified full sample')
    data = data[34:]
    release = '产量版本.csv'
    code = read(grade.pc.po.sp.sc.em.PRIOR)['local_sha256'][release]
    versions = rows(home/'第一阶段交付_20261217'/release,code)
    daily = measurement(home,'daily_local.csv','计算结果')
    sample = []
    for z in data:
        vals = np.array([[float(r['P']),float(r['industrial'])] for r in daily
                         if r['date'][:7]==z['month'] and r['P']])
        require(vals.shape==(int(z['n']),2) and np.min(vals)>0 and
                np.allclose(vals.mean(axis=0),[float(z[k]) for k in ('price_B','price_I')],
                            rtol=1e-12,atol=1e-8),'Price source')
        sample.append(vals/float(z['deflator']))
    avg = np.log([v.mean(axis=0) for v in sample])
    ranges = dict(monthly=np.sort(avg,axis=1),all_dates=np.log([[v.min(),v.max()] for v in sample]))
    output = np.array([[float(z[k]) for k in ('volume_B','volume_I','total')] for z in data])
    series,boxes = grade.variants(cal.DATES[34:],output,versions)
    return np.diff(avg[:,0]),ranges,series,boxes


def accounts(base,lab):
    observed,prices,series,boxes = sources(base,lab)
    tags = [int(s[-2:])-1 for s in cal.DATES[35:]]
    change = np.diff(np.eye(35),axis=0)
    bounds,witnesses = [],[]
    for kind,p,q in CASES:
        z = np.ones((34,1)) if kind=='raw' else np.eye(12)[tags]
        h = np.eye(34)-z@np.linalg.solve(z.T@z,z.T)
        px = prices[p]
        qy,rate = boxes[q]
        norm = np.linalg.norm(h@observed)*np.linalg.norm(h@series['national' if q=='releases' else q])
        require(norm>0,'Reference variation')
        def pack(values,op):
            mid = values.mean(axis=1)
            radius = (values[:,1]-values[:,0])/2
            require(np.min(radius)>=0,'Order')
            return h@(op@mid), (h@op)*radius
        x,a = pack(px,change)
        y,b = pack(qy,np.eye(34) if rate else change)
        out = dict(mode=kind,price=p,volume=q)
        for side,sign in [('low',1),('high',-1)]:
            val,u,v,n = optimize(x,y,a,b,sign)
            p0 = np.diff(np.where(u>0,px[:,1],px[:,0]))
            q0 = np.where(v>0,qy[:,1],qy[:,0])
            if not rate:
                q0 = np.diff(q0)
            close(float((h@p0)@(h@q0))/norm,val/norm,1e-10)
            out[side] = val/norm
            out['binary'] = n
            witnesses.append(dict(mode=kind,price=p,volume=q,side=side,
                                  price_upper=(u>0).astype(int).tolist(),volume_upper=(v>0).astype(int).tolist()))
        bounds.append(out)
    return bounds,witnesses


def matched(lab,proof,history):
    folder = lab/'同路径比较'
    bfolder = lab/'持货路径'
    idx,bidx = read(folder/'index.json'),read(bfolder/'index.json')
    source = lab/'转向重解/验证/design.json'
    require(digest(folder/'index.json')==proof['archive'] and digest(bfolder/'index.json')==proof['source']
            and digest(source)==read(pair.review.OUT)['design'],'Histories')
    design = read(source)
    panel = np.full((2,7,256,69,2),np.nan)
    for _,a,g,k,seed,tape in pair.suite.tasks():
        for j,(root,info,meta,label) in enumerate([(bfolder,bidx,bidx,'strata'),(folder,idx,design,'paired')]):
            tag = f'{label}{a:02d}_0_{g:04d}'
            file = root/tag/'history.npz'
            require(info['parts'][tag]['history']==digest(file) and seed==proof['seed'] and g==k,'Matched history')
            with np.load(file,allow_pickle=False) as ar:
                require(np.array_equal(ar['seq'][:1],tape) and tuple(ar['fields'])==pair.stock.rp.FIELDS,
                        'Same innovations')
                z = pair.stock.au.table(ar['data'][:66])
            require(np.all(z['accepted']==1) and np.array_equal(z['h'],np.arange(66))
                    and np.all(z['index']==0),'No selected paths')
            head = meta['cases'][f'{a}_{k}']['levels']
            for h,key in enumerate(('P','Q')):
                panel[j,a,k,:3,h] = head[key]
                panel[j,a,k,3:,h] = z[key]
    require(np.isfinite(panel).all() and np.min(panel)>0,'Complete panel')
    logs = np.log(panel)
    result = []
    for k in cal.CUTS:
        bench = next(r['residual'] for r in history['monthly']['rows'] if r['window']=='late' and r['cut']==k)
        data = cal.contrast(*cal.window(logs,k,69))
        for i in range(7):
            if k==cal.K:
                prev = next(w for w in proof['comparison'][i]['windows'] if w['lo']==34 and w['hi']==68)
                for row,rule in enumerate(('B','D')):
                    close(float(np.median(data['raw'][row,i])),prev[rule],1e-12)
            b,d = data['residual'][:,i]
            result.append(dict(cut=k,arm=i,B=float(np.median(b)),D=float(np.median(d)),target=bench,
                               difference=float(abs(b-d).max()),flips=int(np.count_nonzero(np.sign(b)!=np.sign(d))),
                               reached=int((d>=bench).sum()),peak=float(d.max()),positive=int((d>0).sum())))
    return result


def validate(v):
    check_hashes(v,FILES)
    calref = cal.validate(read(cal.OUT))
    ref = grade.validate(read(grade.OUT))['windows']['late']['stress']
    proof = pair.validate(read(pair.OUT))
    require(proof['accepted'] and v['signature']==proof['archive'] and v['weights']==proof['D'],'Certified D')
    require([(r['mode'],r['price'],r['volume']) for r in v['bounds']]==CASES,'Bound cases')
    for r in v['bounds']:
        require(np.isfinite([r['low'],r['high']]).all() and r['low']<=r['high'] and 0<=r['binary']<=22,'Bounds')
        if r['mode']=='raw':
            old = next(s for s in ref if s['prices']==r['price'] and s['quantities']==r['volume'])
            close(r['low'],old['same_lower'],1e-10)
            close(r['high'],old['same_upper'],1e-10)
    require([(r['cut'],r['arm']) for r in v['simulation']]==[(k,i) for k in cal.CUTS for i in range(7)],
            'Full replay')
    for r in v['simulation']:
        target = next(x['residual'] for x in calref['monthly']['rows']
                      if x['window']=='late' and x['cut']==r['cut'])
        require(r['target']==target and -1<=r['B']<=1 and -1<=r['D']<=r['peak']<=1
                and abs(r['B']-r['D'])<=r['difference']+1e-13 and 0<=r['flips']<=256 and
                0<=r['reached']<=r['positive']<=256 and (r['reached']>0)==(r['peak']>=target)
                and (r['positive']>0)==(r['peak']>0),'Matched check')
    return v


def run(base,lab,out):
    sig = fingerprints(FILES)
    proof = pair.validate(read(pair.OUT))
    bounds,paths = accounts(base,lab)
    sims = matched(lab,proof,cal.validate(read(cal.OUT)))
    v = validate(dict(sha256_lf=sig,weights=proof['D'],signature=proof['archive'],bounds=bounds,simulation=sims))
    return finish(private_directory(out),v,{'bounds.csv':bounds,'endpoints.csv':paths,'simulation.csv':sims})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base','lab','out'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--publish',action='store_true')
    opts = vars(p.parse_args())
    publish = opts.pop('publish')
    if any(opts.values()):
        require(all(opts.values()),'Full inputs')
        v = run(**opts)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Local run required')
        v = validate(read(OUT))
    print(len(v['bounds']),len(v['simulation']))
