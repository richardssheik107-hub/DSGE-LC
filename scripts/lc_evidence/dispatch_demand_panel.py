"""#641. Matched demand contrasts on the complete signed #613 panel, without tail selection."""
from pathlib import Path
import argparse
import numpy as np
from . import (dispatch_demand_ledger as labor, dispatch_demand_inputs as inputs,
               dispatch_demand_stock as stock, dispatch_demand_support as support,
               dispatch_depth as depth)
from .record import ROOT, read, require, fingerprints, write_json
from .dispatch_release import hash_object

REG = ROOT/'references/lc_evidence_dispatch_demand_panel_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_demand_panel_20261228.json'
FILES = list(dict.fromkeys([*depth.FILES,*labor.FILES,*stock.FILES,*support.FILES,*inputs.FILES,REG,
                           Path(__file__).with_name('dispatch_release.py'),Path(__file__).resolve()]))
EPS = read(REG)['threshold']
ARMS = ('identity','both')
NAMES = ['log_P','log_Q','log_plant','log_F_P','log_wage','log_hours','log_cW','face',
         'lag','wage','hours','consumption','bond_price',
         'stock','old_stock','output','minus_flex','minus_pickup','free','reserved','held']
TARGET = ['change_log_P','change_log_Q','change_log_plant','log_F_P']


def provenance():
    table = fingerprints(FILES)
    return dict(files=len(table),sha256_lf=hash_object(table))


def price(z):
    levels = depth.market.levels(z,z['plant_stock'])
    a = np.log(levels)
    a[:,3] -= a[:,0]
    return a


def transition(levels, j):
    require(j in (1,2) and levels.shape==(6,4),'Signed target transition')
    y = levels[j].copy()
    y[:3] -= levels[j-1,:3]
    return y


def compare(t,get,arm,k,day):
    x,v,j,a = get(arm,k,day)
    y,w,h,b = get(arm,k+4,day)
    require(j==h and j in (1,2) and t.m.title_excluded==0., 'Common information and custody')
    support.verify(t,k,x,y)
    rows = []
    maximum = 0.
    for i in range(6):
        z0,z1 = t.allocation(x[i],v[i]),t.allocation(y[i],w[i])
        acct,e1 = labor.ledger(t,x[i],z0,y[i],z1)
        flow,e2 = stock.ledger(t,x[i],z0,y[i],z1)
        require(acct.shape==(8**i,10) and flow.shape==(8**i,8) and
                np.isfinite(acct).all() and np.isfinite(flow).all() and
                np.isfinite([e1,e2]).all() and min(e1,e2)>=0., 'Independent accounts')
        maximum = max(maximum,e1,e2)
        if i<5:
            for path,z in ((x,z0),(y,z1)):
                np.testing.assert_allclose(path[i+1][:,11],np.repeat(z['next_bonds'][:,0],8),
                                           atol=EPS,rtol=0.)
                np.testing.assert_allclose(path[i+1][:,18],np.repeat(z['inv'],8),
                                           atol=EPS,rtol=0.)
        pair = np.column_stack((price(z1)-price(z0),acct[:,:9],flow))
        require(pair.shape==(8**i,len(NAMES)) and np.isfinite(pair).all(),'Complete address pairs')
        rows.append(pair.mean(0))
    means = np.array(rows)
    target = transition(means[:,:4],j)
    np.testing.assert_allclose(target,np.subtract(b,a),atol=EPS,rtol=0.)
    require(maximum<=EPS,'Worker and inventory accounts')
    return means,target,j,float(maximum)


def directions(x):
    return np.where(x>EPS,1,np.where(x< -EPS,-1,0))


def signs(x):
    d = directions(x)
    counts = [(d==k).sum(0).tolist() for k in (-1,0,1)]
    return dict(negative=counts[0],zero=counts[1],positive=counts[2],
                price_up_output_down=int(((d[:,0]>0)&(d[:,1]<0)).sum()),
                price_up_output_up=int(((d[:,0]>0)&(d[:,1]>0)).sum()))


def summarize(x):
    require(x.ndim==3 and x.shape[:2]==(7,4) and x.shape[2] in (4,len(NAMES)) and
            np.isfinite(x).all(),'Seven dates and all four initial shock pairs')
    grouped = x.mean(1)
    return dict(mean=grouped.mean(0).tolist(),pairs=signs(x.reshape(28,-1)),dates=signs(grouped))


def project(base,root):
    stamp = provenance()
    t,days,get = inputs.signed(base,root)
    require(len(days)==len(set(days))==7 and t.lam==1., 'Complete five-step schedule')
    arms = {}
    for arm in ARMS:
        levels = np.empty((7,4,6,len(NAMES)))
        targets = np.empty((7,4,len(TARGET)))
        layers = np.zeros((7,4),dtype=int)
        peak = 0.
        with depth.model.installed(t,arm):
            for i,day in enumerate(days):
                for k in range(4):
                    y,a,h,e = compare(t,get,arm,k,day)
                    levels[i,k],targets[i,k],layers[i,k] = y,a,h
                    peak = max(e,peak)
                print(arm,i+1,'of seven',flush=True)
        require(np.all(layers==layers[:,:1]) and (layers==2).sum()==4,'All target clocks')
        arms[arm] = dict(peak=peak,layers=[summarize(levels[:,:,j]) for j in range(6)],
                         target=summarize(targets))
    require(stamp==provenance(),'Unchanged programs')
    return dict(id=641,source=stamp,matched=56,depth=5,fields=NAMES,target_fields=TARGET,
                nodes_per_contrast=sum(8**j for j in range(6)),arms=arms)


def verify_entry(row,fields):
    m = np.asarray(row['mean'])
    require(m.shape==(len(fields),) and np.isfinite(m).all(),'Complete finite answers')
    for key,n in [('dates',7),('pairs',28)]:
        d = row[key]
        counts = np.asarray([d[k] for k in ('negative','zero','positive')])
        require(counts.shape==(3,len(fields)) and counts.dtype.kind=='i' and
                counts.min()>=0 and (counts.sum(0)==n).all() and
                0<=d['price_up_output_down']<=counts[0,1] and
                0<=d['price_up_output_up']<=counts[2,1] and
                d['price_up_output_up']+d['price_up_output_down']<=counts[2,0],
                'Joint and marginal directions')
        require(((counts[2]>0)|(m<=EPS+1.e-14)).all() and
                ((counts[0]>0)|(m>=-EPS-1.e-14)).all(),'Directions agree with means')
    if fields==NAMES:
        require(max(abs(m[7]-m[8:13].sum()),abs(m[13]-m[14:18].sum()),
                    abs(m[13]-m[18:21].sum()))<=EPS,'Mean budget and warehouse controls')


def verify(body):
    require(EPS==1.e-10 and body['id']==641 and body['source']==provenance()
            and body['depth']==5 and body['matched']==56 and body['nodes_per_contrast']==37449
            and body['fields']==NAMES and body['target_fields']==TARGET and
            set(body['arms'])==set(ARMS),'Fixed signed panel')
    for arm,report in body['arms'].items():
        require(0.<=report['peak']<=EPS and len(report['layers'])==6,'All dates and original gates')
        for j,row in enumerate(report['layers']):
            verify_entry(row,NAMES)
            if j==0:
                require(all(row['pairs']['zero'][i]==28 for i in (8,14,17,20)),
                        'Common inherited face, stock, current contract pickup and paid carry')
            if arm=='identity':
                require(row['pairs']['zero'][20]==28,'No paid pickup delay at identity')
        verify_entry(report['target'],TARGET)
    return hash_object(body)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(bool(a.base)==bool(a.private),'Both private directories together')
    data = project(a.base,a.private) if a.private else None
    if a.publish:
        require(data is not None,'Private replay required')
        verify(data)
        write_json(PUBLIC,data)
    body = read(PUBLIC)
    if data is not None:
        require(body==data,'Same release on signed data')
    print('Verified private demand panel' if data else 'Portable checks',verify(body))
