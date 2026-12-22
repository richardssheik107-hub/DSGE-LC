"""Local shock surprises and the monthly contract chain. All dates and both price changes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_timing as dt, stock_adjust_linear as sl, ore_index as oi
from . import expiry_clock as ec
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_chain_response_20261222.json'
FILES = list(dict.fromkeys([*dt.FILES,dt.OUT,*sl.FILES,sl.OUT,*oi.FILES,*ec.FILES,ec.OUT,
                             Path(__file__).resolve()]))
PLAN = dict(horizon=69,dates=[48,67],clock='tenth',quotes=['close','settle'],
            deflators=['real','nominal','realized_cpi'],index=oi.REFERENCES,rate=oi.RATES,
            note='Current and next log differences, signed log premium. Compare archived '
                 'delivery and inventory experiments against separately solved settlement rules. '
                 'Partially identifying restrictions apply only to tangent solutions.')


def triplet(now,basis,future):
    n = len(now)
    def scale(u):
        return (u-u.mean(axis=0)).ravel()/np.sqrt(n-1)
    x,h,y = map(scale,(now,basis,future))
    a,b,c = map(np.linalg.norm,(x,h,y))
    u = y-h
    e = np.linalg.norm(u)
    return dict(now=float(x@h/(a*b)),future=float(h@y/(b*c)),serial=float(x@y/(a*c)),
                ratio=float(b/a),change=float(a),next_change=float(c),spread=float(b),
                surprise=float(e),error_share=float(e/c),error_corr=float(h@u/(b*e)))


def market(folder):
    v = ec.validate(read(ec.OUT))
    src = rows(folder/'levels.csv',v['local_sha256']['levels.csv'])
    data = [r for r in src if r['clock']==PLAN['clock']]
    require([r['month'] for r in data]==months('2023-12','2025-08'),'Contract dates')
    pairs = {}
    for unit,price in product(PLAN['deflators'],PLAN['quotes']):
        p = ec.panel(data[1:],unit,'log',price)
        x,b,y = (p[k] for k in ('growth','premium','forward'))
        require(np.max(abs(x[1:]-y[:-1]))<1e-12,'Wrong endpoints')
        r = triplet(x,b,y)
        comp = v['results']['chain']['tenth'][unit]['log'][price]
        for k,j in [('now','now'),('future','next'),('serial','serial')]:
            close(r[k],comp[j]['corr'],1e-11)
        close(r['ratio'],comp['now']['ratio'],1e-11)
        error = y-b
        r.update(peak=float(max(abs(error))),range=float(np.ptp(error)),
                 omit_range=float(min(np.ptp(np.delete(error,j)) for j in range(len(error)))))
        pairs[unit+'_'+price] = r
    return pairs


def chain(a):
    # First-order F has to predict next log P: only impact surprises remain.
    p,f = a[:,0],a[:,4]
    close(float(np.max(abs(f[:-1]-p[1:]))),0.,1e-10)
    j = np.arange(48,68)[:,None]-np.arange(69)
    def at(arr,k):
        return np.where((k>=0)[:,:,None],arr[k],0.)
    spot = at(p,j)
    b = at(f,j)-spot
    nxt = at(p,j+1)-spot
    now = spot-at(p,j-1)
    u = nxt-b
    close(float(abs(u-(j==-1)[:,:,None]*p[0]).max()),0.,1e-10)
    c = triplet(now,b,nxt)
    # Centering can induce small own-future covariance; without it the identity is exact.
    close(c['surprise'],float(np.linalg.norm(p[0])),1e-10)
    close(float(np.sum(u*b)),0.,1e-10)
    err_width = 2*float(abs(p[0]).sum())
    return dict(**c,error_width=err_width,load=p[0].tolist())


def stock(folder):
    v = sl.validate(read(sl.OUT))
    data = rows(folder/'impulses.csv',v['local_sha256']['impulses.csv'])
    for case in v['cases']:
        k = case['factor']
        sub = [r for r in data if float(r['factor'])==k]
        idx = sorted({r['shock'] for r in sub})
        require(len(idx)==4 and len(sub)==276,'Signs')
        a = np.zeros((69,5,4))
        for t,r in enumerate(sub):
            i,j = int(r['horizon']),idx.index(r['shock'])
            a[i,:3,j] = [float(r[s]) for s in ('p','q','s')]
        # Conditional mean price, determined up to month 67 from the stored horizon.
        a[:-1,4] = a[1:,0]
        yield k,a,case['linear_floor']


def index(name,rate):
    m = oi.Linked(name,rate)
    res = oi.jets.op.b.op.re.select_portfolio(m)
    s = res['solution']
    queue = oi.jets.sr.news.queue(m,oi.jets.CASE)
    aug = oi.jets.sr.rev.augment(m,queue,s,oi.jets.CASE)
    def raw(step):
        return oi.jets.sr.original_raw(m,queue,s,aug,oi.jets.CASE,step)
    slope = float(np.max(abs(raw(.001)-raw(-.001))/.002))
    pos = res['portfolio_scaled_residual']
    lin = s['linear_equation_max_residual']
    eig = s['closed_eigenvalues']
    margin = res['zero_risk_anchor_collateral_slack']
    require(max(slope,lin)<1e-8 and pos<1e-7 and margin>0 and
            max(abs(eig))<1.00002 and sum(abs(eig-1)<2e-7)==3,'Local equation')
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    def fn(v):
        x = center+v*m.scale
        z = m.recover(x[None],(m.positive_anchor*np.exp(s['policy']@v))[None],
                      s['holdings'][None])
        return np.array([np.log(z[k][0]) for k in ['spot','q','physical','capacity','forward']]+
                        [z['inv'][0],z['paid'][0],z['index_fee'][0],z['j'][0]])
    J = dt.complex_jacobian(fn,np.zeros(m.ns))
    b = np.eye(m.ns,4)*(m.p.shock_scales/m.scale[:4])
    a = []
    for t in range(69):
        a.append(J@b)
        b = s['transition']@b
    a = np.array(a)
    floors = fn(np.zeros(m.ns))-abs(a).sum(axis=(0,2))
    return a,dict(slope=slope,position=float(pos),linear=float(lin),margin=float(margin),
                  minimum_free=float(floors[5]),minimum_paid=float(floors[6]),
                  minimum_new=float(floors[8]),hedges=s['holdings'].tolist())


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['groups'])==['delivery','stock','index'],'Experiment')
    require([len(t) for t in v['groups'].values()]==[76,9,12] and len(v['market'])==6,'Count')
    for key,group in v['groups'].items():
        for r in group:
            if 'error' in r:
                require(key=='index' and bool(r['error']),'Unreported failure')
                continue
            c = r['chain']
            close(c['surprise'],float(np.linalg.norm(c['load'])),1e-10)
            close(c['error_width'],2*sum(abs(z) for z in c['load']),1e-10)
            close(c['spread']/c['change'],c['ratio'])
            close(c['next_change']**2,c['surprise']**2+c['spread']**2+
                  2*c['error_corr']*c['surprise']*c['spread'],1e-12)
    return v


def run(timing,inventory,prices,out):
    private_directory(out)
    data = market(prices)
    group = dict(delivery=[],stock=[],index=[])
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),market=data,groups=group)
    results = dt.validate(read(dt.OUT))
    table = []
    for j,r in enumerate(results['records']):
        src = timing/f'load{j:02d}.npy'
        require(digest(src)==r['hash'],'Delivery archive')
        a = np.load(src,allow_pickle=False)
        if j==0:
            original = a[:,:5,:4]
        group['delivery'].append(dict(id=j,chain=chain(a),support=r['eligible']))
    for factor,a,floor in stock(inventory):
        z = chain(a)
        if factor==0:
            for k,x in chain(original).items():
                if k!='load':
                    close(z[k],x,1e-9)
        group['stock'].append(dict(id=factor,chain=z,free=floor))
    for name,rate in product(PLAN['index'],PLAN['rate']):
        info = dict(id=f'{name}_{rate}')
        try:
            a,test = index(name,rate)
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as err:
            info['error'] = str(err)
        else:
            if rate==0:
                require(abs(a[:,:5]-original).max()<1e-10,'Baseline consistency')
            info.update(test=test,chain=chain(a),**dt.summary(a))
            np.save(out/(info['id']+'.npy'),a,allow_pickle=False)
            info['hash'] = digest(out/(info['id']+'.npy'))
        group['index'].append(info)
        print(info['id'],info.get('error','ok'),flush=True)
    for name,records in group.items():
        for r in records:
            if 'chain' in r:
                table.append(dict(group=name,id=r['id'],**r['chain']))
    return finish(out,validate(v),{'comparison.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['timing','inventory','prices','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.timing,a.inventory,a.prices,a.out)
    if a.publish:
        write_json(OUT,v)
