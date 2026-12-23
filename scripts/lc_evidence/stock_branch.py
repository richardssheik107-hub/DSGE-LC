"""A physical upper bound on inventories on the active expedite branch, in output units.

The two surveys need not share a population. These are conditional tests of a proposed
measurement, never allocation estimates. Keep row data and optimizer vectors local.
"""
import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np

from . import stock_cutoff as sc
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

pb = sc.pb
OUT = VERIFY/'lc_evidence_stock_branch_20261223.json'
PANEL = VERIFY/'lc_evidence_feed_window_read_20261223.json'
FILES = [*sc.FILES, sc.OUT, PANEL, Path(__file__).with_name('feed_audit.py'), Path(__file__).resolve()]
PLAN = dict(survival=.99, early=.25, urgent=.25, lag=.25, toll=.5, weights=[.6,.2,.2],
            shifts=[-1,0,1], dates=pb.PLAN['window'], cases=['active','switch','switch_panel'],
            sources=['single','seller','partial','wide'], tol=1.e-7, common_scale='mean SMM monthly output',
            note='SMM envelope from joint weekly and monthly calendar. Comparison is Mysteel stock '
                 'in own output months, expressed in SMM tonnes. All output available even if recycled. '
                 'Allow unobserved initial contracts and zero commitment. No claims of common survey scope.')
A, E, H, L, T = (PLAN[k] for k in ('survival','early','urgent','lag','toll'))
PHI = E+(1.-E)*H


def ceiling(y0, y1, q):
    """The smallest feasible combined early fraction for adjacent *operating* balances."""
    d = q+A*y0-y1
    require(np.all(d > 0.), 'Nonpositive shipments')
    return A*y0/d


def data(base, offset, start='2024-05', stop='2025-09'):
    panel, stocks, volume = pb.load(base)
    panel = [r for r in panel if start <= r['month'] <= stop]
    ms, _ = sc.blocks(base/'第一阶段_产业依据与方程检验/研究复核')
    q, other, _, clocks, _ = pb.readings(panel,stocks,volume)
    # The production intervals and the monthly reading are outer rounding boxes.
    total = np.array([ms[r['month']][-1] for r in panel])
    close(abs(q.mean(1)-total).max(),0.)
    cap = np.array([ms[r['month']][[2,1,0]] for r in panel]) + .5
    cal = pb.calendar(panel,{k+timedelta(days=offset):v for k,v in stocks.items()},volume,
                      return_nodes=True)
    mat, b, sel, nodes = cal
    # Exact selectors, not an independent monthly interpolation.
    ends = [nodes.index(pb.end(r['month'])) for r in panel]
    prod = np.zeros_like(sel)
    for row,i,j in zip(prod,[0]+ends[:-1],ends,strict=True):
        row[i:j] = 1.
    scale = total.mean()
    x, _ = pb.solve(sel[0], mat, b)
    require(np.all(abs(scale*(prod@x)-total) < .5001), 'Monthly selector')
    return dict(B=mat, rhs=b, Y=sel, Q=prod, N=other/scale, cap=cap/scale, scale=scale,
                last=clocks['last']/scale, q=q/scale, months=[r['month'] for r in panel])


def audit_lp(c, mat, b, eq=None, d=None):
    x, gap = pb.solve(c,mat,b,eq,d)
    return x, float(c@x), gap


def cuts(z):
    y,q = z['Y'],z['Q']
    peak = []
    for w in range(1,len(y)):
        # Even the smallest attainable violation, month by month.
        c = A*(1-PHI)*y[w-1]+PHI*(y[w]-q[w])
        _,low,gap = audit_lp(c,z['B'],z['rhs'])
        peak.append((low,gap))
    return np.array(peak)


def panel_ceiling(base):
    rec = read(PANEL)
    ratio = []
    for k,group in rec['cases'].items():
        folder = base/'夜间推进_20261223'/'双窗实物B'/k
        require(digest(folder/'audit.json')==group['archive'] and group['valid'], 'Prior checks')
        table = rows(folder/'rows.csv',group['rows'])
        require(len(table)==group['total'] and len(table)==256*69, 'No subsampling')
        ratio.append(max(float(r['inv'])/float(r['q']) for r in table))
    return max(ratio)


def program(z, branch, book, span, limit, route=False, objective='peak', flex=False):
    """Joint calendar. Buffer B is off the operating book, never sold twice.

    Y=I+E+B. Quantity transferred off the active book is X=Q+aS[-1]-S.
    Span one permits custody only of goods removed in this same month. B[0]
    unrestricted. Longer horizons permit unsold-onward custody without decay.
    """
    n,k = z['Y'].shape
    # Calendar, I, committed, post-transfer, C[-1:16], coverage, objective.
    dim = k+4*n+3
    unit = np.eye(dim)
    def pad(x):
        return np.pad(x,((0,0),(0,dim-k)))
    y,q = map(pad,(z['Y'],z['Q']))
    i,f,b = unit[k:k+3*n].reshape(3,n,dim)
    c,weight,t = unit[k+3*n:-2],unit[-2],unit[-1]
    s = i+f
    due = A/E*f[:-1]
    batch = (1-E)*due+f[1:]
    x = q[1:]+A*s[:-1]-s[1:]
    spot = x-due
    available = x-A*f[:-1]
    amt = H*available-A*i[:-1]
    mat,rhs = [pad(z['B'])],[z['rhs']]
    def le(m,r=0.):
        mat.append(m)
        rhs.append(np.broadcast_to(r,(len(m),)))
    eq = [y-s-b, f-(E/A)*((1-L)*c[1:]+L*c[:-1])]
    le(-spot)
    le(batch-q[1:])
    first = f[0]+(1-E)*(1-L)*c[0]
    le((first-q[0])[None])
    le(T*(1-E)*due-(1-H)*available)
    if route:
        for j,mix in enumerate(PLAN['weights']):
            le(mix*T*np.vstack([first,batch]),z['cap'][:,j])
    if branch=='active':
        le(-amt)
    elif branch=='switch_panel':
        le(i-limit*q)
    else:
        require(branch=='switch','Unknown branch')
    # Post-transfer shelf cannot be replenished without a handover.
    le(b[1:]-b[:-1]-x)
    if span:
        for j in range(span,n):
            le(b[j:j+1]-x[j-span:j].sum(0))
    else:
        eq.append(b)
    if not flex:
        eq.append(weight[None])
    if book!='single':
        low,high = z['N'].T
        # partial: both surveys count all free stock; the fraction of committed
        # stock counted by the second is completely flexible, including endpoints.
        bot = i+(1-T)*f if book=='seller' else i
        top = dict(partial=s, seller=bot, wide=y)[book]
        slack = t if objective=='gap' else 0.
        if flex:
            le(bot-slack-high[:,None]*weight)
            le(-top-slack+low[:,None]*weight)
        else:
            le(bot-slack,high)
            le(-top-slack,-low)
    if objective=='peak':
        le(b-t)
    elif objective=='inventory':
        le(i-t*z['q'][:,1,None])
    elif objective=='scale':
        require(flex, 'Scale')
        le((weight-t)[None],1.)
        le((-weight-t)[None],-1.)
    elif objective=='gap':
        require(book!='single','Need second survey')
    else:
        raise ValueError(objective)
    equality = np.vstack(eq)
    return (t,np.vstack(mat),np.hstack(rhs),equality,np.zeros(len(equality))),dict(
        reported=y,output=q,free=i,early=f,custody=b,new=c[1:],prior=c[:1],due=due,batch=batch,
        transferred=x,spot=spot,rush_index=amt,coverage=weight[None])


def optimize(z, branch, book, span, limit, route=False, objective='peak', flex=False):
    prob,mapping=program(z,branch,book,span,limit,route,objective,flex)
    x,value,gap=audit_lp(*prob)
    return value,gap,{k:u@x for k,u in mapping.items()}

WINDOWS = {'all':['2024-05','2025-09'],'short':['2024-05','2025-04'],
           'extended':['2024-05','2025-08'],'late':['2025-02','2025-09']}
# One objective per row, never combine witnesses of distinct minima.
QUESTIONS = {
    'all_active':('active','single',1,'peak'),
    'all_flexible':('switch','single',0,'inventory'),
    'all_sample':('switch_panel','single',1,'peak'),
    'two_active':('active','partial',1,'gap'),
    'active_scale':('active','partial',1,'scale'),
    'no_wait':('switch','partial',0,'gap'),
    'seller_wait':('switch','seller',1,'peak'),
    'any_wait':('switch','partial',1,'peak'),
    'seller_min':('switch','seller',1,'inventory'),
    'any_min':('switch','partial',1,'inventory'),
    'sample_gap':('switch_panel','partial',1,'gap'),
    'sample_scale':('switch_panel','partial',1,'scale'),
    'sample_wide':('switch_panel','wide',1,'peak')}
PLAN.update(windows=WINDOWS,questions={k:list(v) for k,v in QUESTIONS.items()})


def analytic(z):
    # Lower and upper printed endpoints are taken independently, thus conservative.
    n,q=z['N'][:,0],z['q'][:,1]
    h=ceiling(n[:-1],n[1:],q[1:])
    lhs=(1-PHI)*A*n[:-1]+PHI*n[1:]
    ratio=((1-E)*n[:-1]-E/A*(q[1:]-n[1:]))/q[:-1]
    return dict(forced=int(sum(h>PHI+PLAN['tol'])), max_early=float(h.max()),
                min_free=max(0.,float(ratio.max())), scale_upper=float(min(PHI*q[1:]/lhs)),
                difference=max(0.,float(max(lhs-PHI*q[1:])/((1-PHI)*A+PHI))))


def scenario(z, limit, route):
    out = {}
    records = []
    for name,(branch,book,span,obj) in QUESTIONS.items():
        v,gap,k=optimize(z,branch,book,span,limit,route,obj,obj=='scale')
        w = float(k['coverage'][0]) if obj=='scale' else 1.
        require(w>0., 'Nontrivial survey coverage')
        out[name] = dict(value=v,gap=gap,weight=w)
        for j,m in enumerate(z['months']):
            row = dict(case=name,month=m,coverage=w)
            for field,u in k.items():
                if field in ('coverage','prior'):
                    continue
                row[field] = float(u[j]) if len(u)==len(z['months']) else (None if not j else float(u[j-1]))
            row['prior'] = float(k['prior'][0])
            records.append(row)
    return out,records


def validate(v):
    check_hashes(v, FILES)
    require(v['plan']==PLAN and list(v['results'])==list(WINDOWS)
            and 0<v['panel_peak']<1.,'Inputs')
    for key, pair in WINDOWS.items():
        by = v['results'][key]
        n = len(pb.months(*pair))-1
        require(list(by)==[str(i) for i in PLAN['shifts']],'Cutoffs')
        for row in by.values():
            f = row['independent']
            require(0<=f['forced']<=n and 0<=row['calendar_forced']<=n and
                    row['cut_gap']<=PLAN['tol'],'Necessary cuts')
            for label in ['aggregate','by_route']:
                r = row[label]
                require(list(r)==list(QUESTIONS) and all(
                    -PLAN['tol']<=a['value']<3 and a['gap']<=PLAN['tol'] and a['weight']>0
                    for a in r.values()),'Solutions')
                for name,(_,_,_,mode) in QUESTIONS.items():
                    if mode=='scale':
                        close(abs(r[name]['weight']-1.),r[name]['value'],1.e-7)
                    require(row['by_route'][name]['value']+PLAN['tol']>=row['aggregate'][name]['value'],
                            'Extra route limits cannot improve an optimum')
                for higher,lower in [('seller_wait','any_wait'),('seller_min','any_min')]:
                    require(r[higher]['value']+PLAN['tol']>=r[lower]['value'],'Nesting')
                require(r['any_min']['value']+PLAN['tol']>=f['min_free'] and
                        r['two_active']['value']+PLAN['tol']>=f['difference'] and
                        r['active_scale']['weight']<=f['scale_upper']+PLAN['tol'],'Analytic lower bounds')
    return v


def run(base,out):
    private_directory(out)
    check_hashes(read(sc.OUT),sc.FILES)
    limit=panel_ceiling(base)
    v=dict(plan=PLAN,sha256_lf=fingerprints(FILES),panel_peak=limit,results={})
    logs,duals=[],[]
    for name,span in WINDOWS.items():
        v['results'][name]={}
        for shift in PLAN['shifts']:
            z=data(base,shift,*span)
            keys=cuts(z)
            for date,(lower,err) in zip(z['months'][1:],keys,strict=True):
                duals.append(dict(window=name,shift=shift,date=date,minimum=lower,gap=err))
            a = v['results'][name][str(shift)] = dict(independent=analytic(z),
                  calendar_forced=int(sum(keys[:,0]>PLAN['tol'])), cut_gap=float(keys[:,1].max()))
            for key,rule in [('aggregate',False), ('by_route',True)]:
                a[key], rows0=scenario(z,limit,rule)
                logs.extend(dict(window=name,shift=shift,rule=key,**r) for r in rows0)
    return finish(out,validate(v),{'witness.csv':logs,'cuts.csv':duals})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('base','out'):
        parser.add_argument('--'+arg,required=True,type=Path)
    parser.add_argument('--publish',action='store_true')
    opts=parser.parse_args()
    payload=run(opts.base,opts.out)
    if opts.publish:
        write_json(OUT,payload)
