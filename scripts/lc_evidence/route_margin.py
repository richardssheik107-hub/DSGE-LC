"""Necessary utilization inequalities for two routes, allowing different invoice calendars."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import dispatch_proxy as dp, settle_test as st, summer_routes as summer
from .record import (VERIFY, check_hashes, close, digest, doc, fingerprints, finish, mapped,
                     measurement, months, private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_route_margin_20261222.json'
FILES = list(dict.fromkeys([*summer.FILES, summer.OUT, dp.SUP, dp.BASE, st.BOOK,
              doc('measurement'), Path(dp.__file__).resolve(), Path(__file__).resolve()]))
PLAN = dict(windows={'all':['2023-01','2025-09'], 'same_report':['2023-10','2025-09'],
                     'recent':['2024-01','2025-09'], '2024':['2024-01','2024-12'], '2025':['2025-01','2025-09']},
            rounding_pp=.5, lag_months=[0,1,2], supplements=['last','own','real'],
            ambiguity_pp=[1.,2.5,5.], reset=['invoice','intercept','within'],
            measures=['cost','profit'], event=['2025-07','2025-08'],
            note='Conditional on comparable interior utilization, common benefit, fixed '
                 'monotone cost schedules, ex post proxy mixtures. Necessary tests only.')
KEYS = ['sc_cost','mica_cost','sc_profit','mica_profit']
TOL = 1.e-6


def original(book, home):
    from openpyxl import load_workbook
    require(digest(book)==read(st.BOOK)['sources']['smm']['sha256'],'Workbook')
    source = mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    local = {t:r for t,r in source.items() if t[:7] in dp.DATES}
    raw = {}
    wb = load_workbook(book,read_only=True,data_only=True)
    try:
        it = wb['SMM锂冶炼利润'].iter_rows(max_col=5,values_only=True)
        require(next(it)==('日期','外购锂云母精矿成本(元/吨)','外购锂辉石精矿成本(元/吨)',
                           '锂云母生产毛利(元/吨)','锂辉石生产毛利(元/吨)'),'Headers')
        for date,mc,sc,mp,sp in it:
            if not date or str(date)[:7] not in dp.DATES:
                continue
            t = date.date().isoformat()
            require(t not in raw and t in local,'Distinct dates')
            for key,x in zip(KEYS,(sc,mc,sp,mp)):
                if x is None:
                    require(not local[t][key],'Missing')
                else:
                    close(float(local[t][key]),x)
            raw[t] = np.array([sc,mc,sp,mp],float)
    finally:
        wb.close()
    require(raw.keys()==local.keys(),'Unmatched dates')
    x = np.array(list(raw.values()))
    ok = np.isfinite(x)
    require(np.all(ok[:,::2]==ok[:,1::2]) and np.all(x[:,:2][ok[:,:2]]>0),'Paired quotes')
    return raw,dict(days=len(raw),cost=int(ok[:,0].sum()),profit=int(ok[:,2].sum()),
                    complete=int(ok.all(axis=1).sum()))


def grades(home, raw):
    folder = home/'缺口补采_20261217'/'核验表'
    def load(name):
        return rows(folder/name,read(dp.SUP)['local_sha256'][name])
    tab = load('三工艺成本按日.csv')
    quality = dp._versions(load('三工艺成本原列.csv'),tab)
    same = mapped(tab,'day')
    panel = []
    for t in PLAN['event']:
        dates = sorted(k for k in quality if k[:7]==t)
        require(all(quality[k]['stable'] and k in raw for k in dates),'Retain all event dates')
        pairs = []
        for k in dates:
            sc,low,high = [int(same[k][f]) for f in dp.COSTS]
            pairs.append([low-sc,high-sc,raw[k][1]-raw[k][0]])
        panel.append(np.array(pairs))
    merged = np.vstack(panel)
    return dict(n=[len(a) for a in panel],
                change=(panel[1].mean(0)-panel[0].mean(0)).tolist(),
                rank_disagree=((merged[:,:2]*merged[:,2,None])<0).sum(axis=0).tolist())


def contrasts(u, allowed, adjacent=False, rounding=.5):
    """Index i has higher SC and lower mica utilization. Ignore ambiguous orderings."""
    u, allowed = np.asarray(u),np.asarray(allowed,bool)
    require(u.shape==(len(allowed),2) and np.isfinite(u).all() and rounding>=0,'Rates')
    delta = u[:,None,:]-u[None,:,:]
    i,j = np.where((delta[:,:,0]>2*rounding)&(delta[:,:,1]<-2*rounding)&
                   allowed[:,None]&allowed[None,:])
    keep = np.abs(i-j)==1 if adjacent else np.ones(len(i),bool)
    return i[keep],j[keep]


def lower(diff, separate):
    """Minimize L-infinity relative wedge. Check primal and dual in yuan per tonne."""
    require(diff.ndim==2 and diff.shape[1]==6 and np.isfinite(diff).all(),'Invoice lags')
    if not len(diff):
        return None
    if separate:
        a = diff
        e = np.kron(np.eye(2),np.ones(3))
    else:
        a = diff[:,:3]+diff[:,3:]
        e = np.ones((1,3))
    # Use thousands for conditioning. Each comparison can absorb twice the level bound.
    aub = np.column_stack([a/1000.,-2.*np.ones(len(a))])
    eq = np.column_stack([e,np.zeros(len(e))])
    c = np.zeros(aub.shape[1])
    c[-1] = 1.
    fit = linprog(c,A_ub=aub,b_ub=np.zeros(len(a)),A_eq=eq,b_eq=np.ones(len(e)),
                  method='highs',options={'primal_feasibility_tolerance':1e-9,
                                          'dual_feasibility_tolerance':1e-9})
    require(fit.success,'Mixture LP')
    w = fit.x[:-1]
    y,z = fit.ineqlin.marginals,fit.eqlin.marginals
    require(min(w)>=-1e-9 and max(abs(e@w-1))<1e-8 and max(y)<=1e-9 and
            max(aub.T@y+eq.T@z-c)<=1e-8,'Primal/dual')
    value = max(0.,float(max(a@w))/2)
    close(value,fit.fun*1000,TOL)
    close(value,sum(z)*1000,TOL)
    return value


def evaluate(x, i, j):
    if not len(i):
        return dict(n=0)
    diff = x[j]-x[i]
    wrong = diff[:,0]+diff[:,3]
    return dict(n=len(i),opposite=int((wrong>TOL).sum()),fixed=max(0.,float(max(wrong))*.5),
                common=lower(diff,False),separate=lower(diff,True))


def invoices(raw, data, field, rule):
    """Two signed components: minus SC plus mica cost, or SC minus mica profit."""
    z = []
    for r in data:
        x = np.array([raw[k] for k in sorted(raw) if k[:7]==r['month']])
        pair = x[:,:2]*[-1,1] if field=='cost' else x[:,2:]*[1,-1]
        p = pair[np.isfinite(pair if rule=='own' else x).all(axis=1)]
        require(len(p)>0,'Full months')
        point = p[-1] if rule=='last' else p.mean(0)
        z.append(point/float(r['cpi']) if rule=='real' else point)
    # Each month has two earlier consecutive months available even at the first comparison.
    return np.column_stack([np.array(z)[2-h:len(z)-h,k] for k in range(2)
                            for h in PLAN['lag_months']])


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['quotes']==dict(days=712,cost=711,profit=710,complete=709),'Scope')
    require(len(v['cases'])==len(PLAN['windows'])*len(PLAN['measures'])*(1+len(PLAN['supplements'])),
            'Crossings')
    for label,r in v['cases'].items():
        a,b = r['all'],r['adjacent']
        require(a['n']>=b['n'] and a['opposite']>=b.get('opposite',0),'Subsample')
        for case in [a,b]:
            if not case['n']:
                continue
            require(case['n']>=case['opposite']>=0 and
                    case['fixed']+TOL>=case['common']>=case['separate']-TOL and
                    case['separate']>=0 and (case['fixed']>TOL/2)==(case['opposite']>0),'Nested')
        for key in ('fixed','common','separate'):
            require(a[key]+TOL>=b.get(key,0.),'Adjacency')
        require(r['joint']+TOL>=a['separate'],'Cross-month')
        if label.startswith('recent_') and label.endswith('_average'):
            g = r['relax']
            require(all(0<=g[k]<=r['joint']+TOL for k in PLAN['reset']) and
                    max(np.diff([r['joint'],*g['wider']]))<=TOL,'Relaxation')
        if label.endswith('_average'):
            require(0<=r['omit_min']<=r['omit_max']<=r['joint']+TOL,'Delete one level')
    return v


def joint(x, u, rounding=.5, reset=None, years=None):
    """H = B - c_sc. H and H - D - e must respect all sure utilization orderings."""
    n = len(x)
    require(x.shape==(n,6) and u.shape==(n,2) and np.isfinite(x).all() and
            np.isfinite(u).all() and n>0 and np.all(np.asarray(rounding)>=0),'Shape')
    band = np.broadcast_to(rounding,(n,2))
    order = (u-band)[:,None,:]>(u+band)[None,:,:]
    return joint_bound(x,order,reset,years)


def joint_bound(x, order, reset=None, years=None):
    n = len(x)
    require(order.shape==(n,n,2) and order.dtype==bool and not (order&order.swapaxes(0,1)).any(),
            'Order')
    if reset is not None:
        require(reset in PLAN['reset'] and years.shape==(n,) and
                set(years)=={2024,2025},'Calendar split')
    if reset=='invoice':
        x = np.column_stack([x*(years==y)[:,None] for y in (2024,2025)])
    nw = x.shape[1]
    if reset=='intercept':
        x = np.column_stack([x,1000.*(years==2025)])
    # Variables are simplexes, optional year differential, H[1:], e[:], epsilon.
    # Normalize H[0]. The second year can float freely in the within-year check.
    width = x.shape[1]
    size = width+2*n
    blocks = []
    eye = np.eye(n)
    for k in range(2):
        current = order[:,:,k].copy()
        if reset=='within':
            current &= years[:,None]==years[None,:]
        i,j = np.where(current)
        a = np.zeros((len(i),size))
        a[:,width:width+n-1] = (eye[j]-eye[i])[:,1:]
        if k==1:
            a[:,:width] = (x[i]-x[j])/1000.
            a[:,width+n-1:-1] = eye[i]-eye[j]
        blocks.append(a)
    cap = np.zeros((2*n,size))
    cap[:,width+n-1:-1] = np.vstack([eye,-eye])
    cap[:,-1] = -1.
    aub = np.vstack([*blocks,cap])
    eq = np.zeros((nw//3,size))
    eq[:,:nw] = np.kron(np.eye(nw//3),np.ones(3))
    c = np.zeros(size)
    c[-1] = 1.
    res = linprog(c,A_ub=aub,b_ub=np.zeros(len(aub)),A_eq=eq,b_eq=np.ones(len(eq)),
                  bounds=[(0,None)]*nw+[(None,None)]*(size-nw-1)+[(0,None)],
                  method='highs',options={'primal_feasibility_tolerance':1e-9,
                                          'dual_feasibility_tolerance':1e-9})
    require(res.success,'Joint LP')
    v = res.x
    y,z = res.ineqlin.marginals,res.eqlin.marginals
    dual = aub.T@y+eq.T@z-c
    require(max(abs(eq@v-1))<1e-8 and min(v[:nw])>=-1e-9 and max(aub@v)<1e-8
            and max(y)<=1e-9 and max(dual)<=1e-8 and max(abs(dual[nw:-1]))<=1e-8,'Joint certificate')
    close(sum(z)*1000,res.fun*1000,TOL)
    return max(0.,float(res.fun)*1000)


def recent(x,u,volumes,dates):
    years = np.array([int(t[:4]) for t in dates])
    days = summer.rc.calendar_days(dates)[:,None]
    gaps = {k:joint(x,u,PLAN['rounding_pp'],k,years) for k in PLAN['reset']}
    gaps['wider'] = [joint(x,u,b) for b in PLAN['ambiguity_pp']]
    delta = summer.PLAN['round_t']
    gaps['quantity'] = joint(x,volumes,delta)
    gaps['daily'] = joint(x,volumes/days,delta/days)
    return gaps


def run(base, book, out):
    private_directory(out)
    summer.validate(read(summer.OUT))
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    raw,quotes = original(book,home)
    data = summer.cost.panel(base)
    dates = [r['month'] for r in data[2:]]
    require(dates==months(*PLAN['windows']['all']) and
            [r['month'] for r in data if r['report']=='TH2603']==months(*PLAN['windows']['same_report']),
            'Dates and vintage')
    u = np.array([[float(r[k+'_pct']) for k in ['sc','mica']] for r in data[2:]])
    require((u>0).all() and (u<100).all(),'Interior survey rates')
    july,aug = [dates.index(t) for t in PLAN['event']]
    require(min((u[aug]-u[july])*[1,-1])>2*PLAN['rounding_pp'],'Summer directions')
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),quotes=quotes,grades=grades(home,raw),
             event={},cases={})
    leave, detail = [],[]
    for field,rule in product(PLAN['measures'],['average',*PLAN['supplements']]):
        x = invoices(raw,data,field,rule)
        proxy = x[:,0]+x[:,3]
        v['event'][field+'_'+rule] = float(proxy[aug]-proxy[july])
        for name,(first,last) in PLAN['windows'].items():
            keep = np.array([first<=t<=last for t in dates])
            pair = contrasts(u,keep,False,PLAN['rounding_pp'])
            step = contrasts(u,keep,True,PLAN['rounding_pp'])
            case = dict(all=evaluate(x,*pair),adjacent=evaluate(x,*step),
                        joint=joint(x[keep],u[keep],PLAN['rounding_pp']))
            v['cases'][f'{name}_{field}_{rule}'] = case
            if rule!='average':
                continue
            for i,j in zip(*pair):
                detail.append(dict(sample=name,proxy=field,higher_sc=dates[i],higher_mica=dates[j],
                                   adjacent=bool(abs(i-j)==1),slack=float(proxy[i]-proxy[j])))
            if name=='recent':
                volumes = np.array([[float(r[k+'_t']) for k in ('sc','mica')] for r in data[2:]])
                case['relax'] = recent(x[keep],u[keep],volumes[keep],list(np.array(dates)[keep]))
            bounds = []
            for cut in np.where(keep)[0]:
                mask = keep.copy()
                mask[cut] = False
                gap = joint(x[mask],u[mask],PLAN['rounding_pp'])
                bounds.append(gap)
                leave.append(dict(sample=name,proxy=field,excluded=dates[cut],joint=gap))
                if cut==aug:
                    case['without_aug'] = gap
            case.update(omit_min=min(bounds),omit_max=max(bounds))
    return finish(out,validate(v),{'contrasts.csv':detail,'omit_month.csv':leave})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['base','book','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    receipt = run(args.base,args.book,args.out)
    if args.publish:
        write_json(OUT,receipt)
