"""Is splitting one ore restriction into three supply innovations sufficient at first order?"""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_moments as dm
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_dispatch_contrast_20261222.json'
FILES = [*dm.FILES,dm.OUT,Path(__file__).resolve()]
PLAN = dict(cases=['split','mica','sc'],dates=dm.PLAN['dates'],rounding=5.,
            pairs=['sc-mica','sc-salt','mica-salt'],versions=['ordinary','calendar'],
            scope='The route availability innovations can co-move with each other. They are '
                  'orthogonal to the original shocks at all leads and lags. Same persistence '
                  'as z_m. Required expected cross products, not tests of statistical significance.')


def responses():
    prior = dm.validate(read(dm.OUT))
    h = {}
    for name in PLAN['cases']:
        h[name],quality = dm.loads(name)
        close(quality['linear'],prior['cases'][name]['quality']['linear'])
    # Relative to split, only the z_m column changes. Two independent solutions
    # recover the same response to an innovation in aggregate effective scarcity.
    alt = []
    for name,k in [('mica',1),('sc',0)]:
        d = h[name]-h['split']
        close(abs(d[:,:,:,[0,2]]).max(),0.,1.e-12)
        alt.append(d[:,:,:,1]/dm.rd.SHARES[k])
    cross = float(abs(alt[0]-alt[1]).max())
    close(cross,0.,1.e-12)
    p = dm.rd.Dispatch(dm.rd.design('split')).p
    rho = p.shock_persistence[1]
    t = np.arange(37,64)[:,None]-np.arange(69)
    def level(j):
        return np.where(j>=0,p.shock_scales[1]*rho**np.maximum(0,j),0.)
    return level(t)-level(t-1),alt[0][:,:,:2],cross,rho


def projection(dates,calendar):
    design = np.ones((len(dates),1))
    if calendar:
        design = np.column_stack([np.eye(12)[[int(t[5:])-1 for t in dates]],
                                  np.eye(3)[[int(t[:4])-2023 for t in dates]]])
    a = np.eye(len(dates))-design@np.linalg.pinv(design)
    require(abs(a@a-a).max()<1.e-11 and abs(a-a.T).max()<1.e-11,'Projection')
    return a


def slope(g,h,a):
    u = a@g
    b = np.einsum('ij,ijk->k',u,h)/(u*u).sum()
    require(b[0]>0>b[1],'Direction')
    return b,-b[1]/b[0]


def lower_bound(x,y,dx,dy):
    """Absolute correlation lower bound under arbitrary L2 perturbations."""
    nx,ny = np.linalg.norm(x),np.linalg.norm(y)
    require(min(nx,ny)>0 and dx>=0 and dy>=0,'Norm')
    margin = abs(x@y)-nx*dy-ny*dx-dx*dy
    return float(max(0.,margin)/((nx+dx)*(ny+dy)))


def compare(g,h,p,q,ratios,errors,dates,calendar):
    a = projection(dates,calendar)
    b,k = slope(g,h,a)
    info = dict(df=round(float(np.trace(a))),coeff=b.tolist(),k=float(k),pairs={})
    def cor(x,y):
        return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
    for idx,name in enumerate(PLAN['pairs']):
        x = a@ratios[:,idx]
        y = a@(q+k*p)
        gap = cor(x,y)
        floor = lower_bound(x,y,np.linalg.norm(errors[:,idx]),np.linalg.norm(errors[:,3]))
        require(0<=floor<=abs(gap)+1e-12,'Rounding allowance')
        info['pairs'][name] = dict(p=cor(x,a@p),q=cor(x,a@q),contrast=gap,minimum=floor)
    return info


def measurements(z,rounding):
    require(z.shape==(28,3) and z.min()>rounding>=0,'Volume')
    wide = np.column_stack([z,z.sum(1)])
    bound = -np.log1p(-rounding*np.array([1,1,1,3])/wide)
    diff = bound[1:]+bound[:-1]
    i,j = [0,0,1],[1,2,2]
    changes = np.diff(np.log(wide),axis=0)
    return changes[:,i]-changes[:,j],np.column_stack([diff[:,i]+diff[:,j],diff[:,3]])


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and 0<v['rho']<1 and v['cross']<1.e-12,'Design')
    keys = {f'{clock}_{basis}_{method}' for clock in ['average','last']
            for basis in ['monthly','daily'] for method in PLAN['versions']}
    require(set(v['results'])==keys,'Comparison')
    for key,z in v['results'].items():
        close(z['coeff'][0]*z['k']+z['coeff'][1],0.,1.e-12)
        require(z['k']>0 and z['df']==(13 if key.endswith('calendar') else 26) and
                list(z['pairs'])==PLAN['pairs'],'Moments')
        for s in z['pairs'].values():
            require(-1<=s['leave_min']<=s['leave_max']<=1 and
                    0<=s['minimum']<=abs(s['contrast'])+1.e-12<=1+1.e-11,'Sensitivity')
    return v


def run(base,e,out):
    private_directory(out)
    g,h,cross,rho = responses()
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cross=cross,rho=rho,results={})
    data = dm.observed(base,e)
    seq = months('2023-01',PLAN['dates'][1])
    tab = {s['month']:s for s in dm.sr.cost.panel(base)}
    z = np.array([[float(tab[t][r+'_t']) for r in dm.rd.ROUTES] for t in seq])
    ratios,errors = measurements(z,PLAN['rounding'])
    q = np.diff(np.log(z.sum(1)))
    close(abs(q-data[:,1]).max(),0.,1.e-12)
    days = np.diff(np.log(dm.sr.rc.calendar_days(seq)))
    logs = []
    for clock,p in [('average',data[:,0]),('last',dm.last_quote(base,data)[:,0])]:
        for basis,y in [('monthly',q),('daily',q-days)]:
            for method in PLAN['versions']:
                key = f'{clock}_{basis}_{method}'
                def score(mask):
                    return compare(g[mask],h[mask],p[mask],y[mask],ratios[mask],errors[mask],
                                   np.array(seq[1:])[mask],method=='calendar')
                primary = score(slice(None))
                trials = []
                for i,date in enumerate(seq[1:]):
                    w = score(np.arange(27)!=i)
                    row = dict(case=key,omit=date,**{k:r['contrast'] for k,r in w['pairs'].items()})
                    trials.append(row)
                for pair,item in primary['pairs'].items():
                    values = [row[pair] for row in trials]
                    item.update(leave_min=min(values),leave_max=max(values))
                logs.extend(trials)
                v['results'][key] = primary
    return finish(out,validate(v),{'sensitivity.csv':logs})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','e','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    report = run(a.base,a.e,a.out)
    if a.publish:
        write_json(OUT,report)
