"""Retrospective necessary bounds for the observed terms of E09, no model fit."""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from model.dsge.parameters import Parameters
from . import dispatch
from .record import ROOT, VERIFY, read, rows, require, close

REF = VERIFY/'lc_evidence_dispatch_20261217.json'
FILES = [REF,dispatch.PLAN,Path(dispatch.__file__).resolve(),ROOT/'model/dsge/parameters.py',
         Path(__file__).resolve()]
BILLS = dispatch.BILLS[:4]
TOL = 1e-7


def monotone(u,g):
    """Rounded integer percentages. Equal displays may be ordered by G inside their bin."""
    require(len(u)==len(g)>1 and np.all(u==np.rint(u)), 'Integer display')
    ix = np.lexsort((g,u))
    order = g[ix]
    # Tight. Choose f_i=max_{k<=i}(G_k)-min G, after ordering ties favorably.
    load = np.maximum.accumulate(order)-min(g)
    r = order-load
    forced = (u[:,None]<u[None,:])
    violations = forced & (g[:,None]>g[None,:])
    gap = np.where(forced,g[:,None]-g[None,:],0)
    i,j = np.unravel_index(np.argmax(gap),gap.shape)
    close(float(np.ptp(r)),float(gap.max()))
    lengths = []
    for a,v in enumerate(order):
        lengths.append(1+max((lengths[b] for b in range(a) if order[b]<=v),default=0))
    return dict(range=float(np.ptp(r)),comparisons=int(forced.sum()),conflicts=int(violations.sum()),
                omit=len(g)-max(lengths),left=int(i),right=int(j)),violations


def power(u,g,z,mode):
    """Minimize range of the unobserved sum over alpha,kappa>=0 and rounded utilization."""
    nu = Parameters().nu_q
    margin = dispatch.S['rounding_pp']
    require(margin==0.5 and np.min(u)>margin and np.max(u)+margin<100,'Utilization basis')
    low,high = [((u+k)/100)**nu for k in (-margin,margin)]
    one = np.ones(len(g))
    zero = np.zeros(len(g))
    # Intersect [G-alpha*hi-k*z, G-alpha*lo-k*z] and [b,b+width].
    a = np.vstack([np.c_[-high,-z,-one,-one],np.c_[low,z,one,zero]])
    b = np.r_[-g,g]
    r = linprog([0,0,0,1],A_ub=a,b_ub=b,bounds=[
        (0,None),(0,0 if mode=='static' else None),(None,None),(0,None)],method='highs')
    require(r.success,'Load interval program')
    alpha,k,base,width = r.x
    unassigned = np.maximum(g-alpha*high-k*z,base)
    charge = g-k*z-unassigned
    require(np.min(charge-alpha*low)>=-TOL and np.max(charge-alpha*high)<=TOL
            and max(unassigned)<=base+width+TOL,'Power witness')
    close(float(np.ptp(unassigned)),float(width),TOL)
    return dict(width=float(width),load=float(alpha),adjust=float(k),lower=float(base))


def run(base):
    data = rows(base/'第二阶段_成本与排产/研究表/calendar.csv',read(REF)['local_sha256']['calendar.csv'])
    require([x['month'] for x in data]==dispatch.GRID,'Calendar drift')
    common = [i for i,r in enumerate(data) if r['output'] and r['util_pct'] and
              all(r['level_gap_'+k] for k in BILLS)]
    inner = [i for i in common if i and i+1<len(data) and data[i-1]['output'] and data[i+1]['output']]
    require((len(common),len(inner))==(29,28),'Common sample changed')
    scale = dispatch.SCALE
    beta = Parameters().beta

    def q(i):
        return float(data[i]['output'])/scale

    output, contrasts, leave = [],[],[]
    rec = {}
    for key,ids in [('all',common),('from_2024',[i for i in common if data[i]['month']>='2024-01']),
                    ('2025',[i for i in common if data[i]['month']>='2025-01']),('interior',inner)]:
        dates = [data[i]['month'] for i in ids]
        u = np.array([float(data[i]['util_pct']) for i in ids])
        tests = []
        for k in BILLS:
            g = np.array([float(data[i]['level_gap_'+k]) for i in ids])
            m,bad = monotone(u,g)
            tests.append(bad)
            omit = []
            for j,month in enumerate(dates):
                v = monotone(np.delete(u,j),np.delete(g,j))[0]
                leave.append(dict(window=key,bill=k,drop=month,**{l:v[l] for l in ('range','omit','conflicts')}))
                omit.append(v['range'])
            for i,j in zip(*np.where(bad)):
                contrasts.append(dict(window=key,bill=k,lower_load=dates[i],higher_load=dates[j],
                                      gap=float(g[i]-g[j]),load_change_pp=float(u[j]-u[i])))
            modes = {'static':np.zeros(len(g))}
            if key=='interior':
                today = np.array([q(i)-q(i-1) for i in ids])
                ahead = np.array([q(i+1)-q(i) for i in ids])
                modes.update(current=today,hindsight=today-beta*ahead)
            for mode,z in modes.items():
                fit = power(u,g,z,mode)
                if mode=='static':
                    require(fit['width']>=m['range']-TOL,'Power relaxation reversed')
                output.append(dict(window=key,bill=k,mode=mode,n=len(g),**m,
                                   date1=dates[m['left']],date2=dates[m['right']],
                                   leave_min=min(omit),leave_max=max(omit),**fit))
        def span(v):
            return [min(v),max(v)]
        static = [r for r in output if r['window']==key and r['mode']=='static']
        rec[key] = dict(n=len(ids),start=dates[0],end=dates[-1],
                        comparable=static[0]['comparisons'],always=int(np.logical_and.reduce(tests).sum()),
                        omit=span([v['omit'] for v in static]),range=span([v['range'] for v in static]),
                        leave_min=min(v['leave_min'] for v in static),
                        extremes=sorted({v['date1']+' vs '+v['date2'] for v in static}),
                        power={mode:span([v['width'] for v in output
                                          if v['window']==key and v['mode']==mode]) for mode in modes})
    return dict(unit='10000 constant base-year CNY per tonne',bills=BILLS,windows=rec,nu=Parameters().nu_q,
                beta_for_hindsight=beta,structural_estimation=False,forecast=False),{
                'e09_bounds.csv':output,'e09_pairs.csv':contrasts,'e09_omit.csv':leave}
