"""R6 physical output ledger, using only the saved branches and histories."""
import argparse
from pathlib import Path

import numpy as np

from . import due_news as dn
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

DOC = ROOT/'references/lc_evidence_output_ledger_20261225.json'
OUT = VERIFY/DOC.name
PLAN = read(DOC)
FILES = [*dn.FILES,dn.OUT,DOC,Path(__file__).resolve()]
COLS = ('total due spot advance free rest expected_rest innovation '
        'expected_free expected_spot_advance').split()
INDEX = [0,1,6,7]
EPS = PLAN['zero']


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-12)


def flows(z,opening,due):
    reserve = z['physical']-z['inv']
    check(reserve,z['earmarked']+z['client'])
    free = z['inv']-.99*opening
    spot = z['delivered']-due-reserve
    require(min(spot.min(),reserve.min(),due.min(),opening.min())>0,'Nonnegative dispatch and stock')
    check(spot+due+reserve+free,z['q'])
    if 'ds' in z:
        check(spot,z['ds'])
    return spot,reserve,free


def forecast(now,old):
    # The net free-stock addition differs from the simple change by replacement of lost stock.
    u,v,expected = dn.ledger(now,old)
    q = now['q']
    change = (now['expected_stock']+.01*now['inv']-(now['inv']-.99*old['inv']))/q
    rest = ((expected-v)-(q-u))/q
    return u,v,expected,rest,change


def components(old,now,nxt):
    u,v,B,rest,efree = forecast(now,old)
    q = now['q']
    a,b,c = flows(now,old['inv'],u)
    d,e,f = flows(nxt,now['inv'],v)
    check(.99*e,.25*(.75*nxt['c']+.25*now['c']))
    g = (nxt['q']-q)/q
    values = np.stack(np.broadcast_arrays(
        g,(v-u)/q,(d-a)/q,(e-b)/q,(f-c)/q,g-(v-u)/q,rest,(nxt['q']-B)/q,efree,rest-efree),-1)
    verify(values)
    return values


def verify(a):
    require(np.isfinite(a).all() and a.shape[-1]==len(COLS),'Finite ledgers')
    check(a[...,0],a[...,1]+a[...,5])
    check(a[...,5],a[...,2:5].sum(-1))
    check(a[...,5],a[...,6]+a[...,7])
    check(a[...,6],a[...,8]+a[...,9])


def score(x,y):
    require(x.shape==y.shape[:2],'Two axes and common support')
    dx = x-x.mean()
    scale = x.std()*y[...,0].std()
    require(scale>1.e-15,'Output and inventory dispersion')
    out = (dx[...,None]*(y-y.mean((0,1)))).mean((0,1))/scale
    verify(out)
    return out


def sign(x):
    return (x>EPS).astype(int)-(x< -EPS).astype(int)


def lines(y):
    # Agreement of the individual monthly components with the same month's non-due total.
    z = sign(y[...,2:5])*sign(y[...,5:6])
    return dict(n=y[...,0].size,same=(z>0).sum((0,1)).tolist(),
                opposite=(z<0).sum((0,1)).tolist(),panels=[])


def profile(x,y,w):
    z = score(x,y)
    return dict(weight=w,full=z.tolist(),same=(sign(z[2:5])*sign(z[5])).tolist())


def add_rows(rows,s,l,mode,y,stocks,failed):
    for i,j in np.ndindex(y.shape[:2]):
        if mode=='branch':
            path,t,child = i%16,PLAN['child_dates'][i//16]-1,j
        else:
            path,t,child = i,PLAN['first_t']+j,''
        rows.append(dict(s=s,label=l,mode=mode,path=path,t=t,child=child,flagged=bool(failed[i,j]),
                         half=stocks[0][i,j],free_change=stocks[1][i,j],full=stocks[2][i,j],
                         **dict(zip(COLS,y[i,j],strict=True))))


def flags(z):
    return (z['peak']>1.e-8)|(z['floor']<=0)|(z['settlement']>1.e-12)


def grid(root,source,ref,earlier,rows):
    s,l = ref['s'],ref['label']
    report,z,now,issues = dn.br.load(root,source,s,l)
    require(report==ref['audit'] and len(issues)==earlier['grid']['flags'],'Branch provenance')
    states = []
    for t in PLAN['child_dates']:
        p = dn.br.pb.folder(source,s,l)/f't{t}.npz'
        require(digest(p)==report['dates'][str(t)]['file'],'Parent archive')
        with np.load(p,allow_pickle=False) as archive:
            states.append(archive['parent'])
    x = np.concatenate(states)[:,None,:]
    # Parent state t stores t-1 free inventory, previous commitments and current due.
    old = dict(inv=x[...,18],physical=x[...,18]+.25*x[...,19]/.99,c=x[...,5])
    y = components(old,now,z)
    require(y.shape==(160,16,len(COLS)),'Every parent and child')
    mean = y.mean(1,keepdims=True)
    check(mean[...,7],0.)
    check(mean[...,4],mean[...,8])
    check(mean[...,2]+mean[...,3],mean[...,9])
    parent,child = lines(mean),lines(y)
    failure = flags(z)|flags(now)
    child['flags'] = int(failure.sum())
    parent['flags'] = int(failure.any(1).sum())
    # Also split section 272's forecast directly at its original 2,560 child states.
    # Only the free term can be separated. Grandchild dispatch and advance stock are not saved.
    _,_,future,remainder,free = forecast(z,now)
    nxt = (future-z['q'])/z['q']
    continuation = np.stack([nxt,nxt-remainder,free,remainder-free],-1)
    stocks = []
    for w,b in zip(PLAN['weights'],earlier['grid']['breakdown'],strict=True):
        stock = dn.measure(now,old,w)
        parent['panels'].append(profile(stock,mean,w))
        stocks.append(np.broadcast_to(stock,y.shape[:2]))
        child['panels'].append(profile(stocks[-1],y,w))
        check(child['panels'][-1]['full'][7],0.)
        following = dn.scores(dn.measure(z,now,w),continuation)
        check(following[:2],b['pooled'][:2])
        check(following[2:].sum(),b['pooled'][2])
        child['panels'][-1]['continuation'] = following.tolist()
    add_rows(rows,s,l,'branch',y,stocks,failure)
    return parent,child


def long_panel(root,ref,earlier,rows,omissions):
    s,l = ref['s'],ref['label']
    report,z,issues = dn.rj.jc.unpack(root,s,l,'long','ratio')
    require(report['archive']==ref['archive'] and len(issues)==earlier['long']['flags'],'History')
    t = np.arange(PLAN['first_t'],PLAN['last_t']+1)
    old,now,nxt = [{k:z[k][:,t+j] for k in ('q','planned','expected_miss','inv','physical','c',
                    'delivered','earmarked','client','ds','expected_stock')} for j in (-1,0,1)]
    y = components(old,now,nxt)
    require(y.shape==(32,219,len(COLS)),'Full long panel')
    bad = ~(z['passed'][:,t-1]&z['passed'][:,t]&z['passed'][:,t+1])
    result = dict(**lines(y),flags=int(bad.sum()),history_flags=len(issues))
    stocks = []
    for w,b in zip(PLAN['weights'],earlier['long']['breakdown'],strict=True):
        stock = dn.measure(now,old,w)
        stocks.append(stock)
        profile_w = profile(stock,y,w)
        check(np.array(profile_w['full'])[INDEX],b['full'])
        cuts = []
        for k in range(32):
            keep = np.arange(32)!=k
            cut = score(stock[keep],y[keep])
            cuts.append(cut)
            omissions.append(dict(s=s,label=l,weight=w,omit=k,**dict(zip(COLS,cut,strict=True))))
        cuts = np.asarray(cuts)
        check(cuts.min(0)[INDEX],b['low'])
        check(cuts.max(0)[INDEX],b['high'])
        profile_w.update(low=cuts.min(0).tolist(),high=cuts.max(0).tolist())
        result['panels'].append(profile_w)
    add_rows(rows,s,l,'long',y,stocks,bad)
    return result



def validate(v):
    check_hashes(v,FILES)
    reference = dn.validate(read(dn.OUT))
    require(v['plan']==PLAN and v['columns']==COLS and v['continuation']==
            ['expected_total','due','expected_free','expected_spot_advance']
            and PLAN['child_dates']==dn.br.pb.dates(),'Design')
    for c,src,pair in zip(v['cases'],reference['cases'],PLAN['cases'],strict=True):
        require([c['s'],c['label']]==pair==[src['s'],src['label']],'Frozen designs')
        for name,n in [('parent',160),('branch',2560),('long',7008)]:
            r = c[name]
            require(r['n']==n and 0<=r['flags']<=n and all(0<=a<=n-b<=n for a,b in
                    zip(r['same'],r['opposite'],strict=True)),'Full support')
            for j,(panel,w) in enumerate(zip(r['panels'],PLAN['weights'],strict=True)):
                a = np.array(panel['full'])
                verify(a)
                require(panel['weight']==w and abs(a[0])<=1.+EPS and
                        panel['same']==(sign(a[2:5])*sign(a[5])).tolist(),'Signed scores')
                if name=='parent':
                    check(a[4],a[8])
                    check(a[7],0.)
                if name=='branch':
                    next_scores = panel['continuation']
                    b = src['grid']['breakdown'][j]['pooled']
                    check(next_scores[:2],b[:2])
                    check(sum(next_scores[2:]),b[2])
                    check(a[7],0.)
                if name=='long':
                    b = src['long']['breakdown'][j]
                    for key in ('full','low','high'):
                        check(np.array(panel[key])[INDEX],b[key])
                    require(r['history_flags']==src['long']['flags'] and
                            np.all(np.array(panel['low'])<=panel['high']),'Omission ranges')
    return v


def run(root,source,out):
    private_directory(out)
    reference = dn.validate(read(dn.OUT))
    groups = read(dn.br.OUT)['groups']
    long = read(dn.rj.OUT)['cases'][6:]
    cases,rows,omissions = [],[],[]
    for g,h,a in zip(groups,long,reference['cases'],strict=True):
        parent,child = grid(root,source,g,a,rows)
        extended = long_panel(root,h,a,rows,omissions)
        cases.append(dict(s=g['s'],label=g['label'],parent=parent,branch=child,long=extended))
        print(g['s'],g['label'],np.round(extended['panels'][0]['full'],5),flush=True)
    rec = dict(plan=PLAN,columns=COLS,cases=cases,sha256_lf=fingerprints(FILES),
               continuation=['expected_total','due','expected_free','expected_spot_advance'])
    return finish(out,validate(rec),{'ledger.csv':rows,'omit.csv':omissions})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','source','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    v = run(args.root,args.source,args.out)
    if args.publish:
        write_json(OUT,v)
    else:
        require(v==read(OUT),'Different from signed report')
