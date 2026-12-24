"""238. Fixed production-schedule and stock-change cross term, using the closed 229 archive.

No input after the August 2025 target month. Keep growth, chained indices and
actual tonne changes separate. All shadow-weight exercises concern two observed
sample covariances and do not infer a pricing kernel or a distribution.
"""
import argparse
from pathlib import Path

import numpy as np

from . import stock_refit as sr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

PE = VERIFY/'lc_evidence_plan_error_20261224.json'
WD = VERIFY/'lc_evidence_week_dispatch_20261224.json'
OUT = VERIFY/'lc_evidence_plan_stock_sign_20261225.json'
FILES = list(dict.fromkeys([*sr.FILES, PE, WD, Path(__file__).resolve()]))
SMM = months('2023-08','2025-03')
STEEL = months('2024-07','2025-08')
OVERLAP = sorted(set(SMM)&set(STEEL))
TONNES = [m for m in SMM if m<='2024-07' and m!='2024-06']
PERIOD = dict(smm=SMM, steel=STEEL, smm_overlap=OVERLAP, steel_overlap=OVERLAP,
              smm_inside=SMM[:-4], steel_to_july=STEEL[:-1], physical=TONNES)
CASES = dict(separate=0., shared=.5, substitute=-.5, shared_s1=.5, substitute_s1=-.5)
FACTORS = {k:1 if k.endswith('_s1') else 4 for k in CASES}
PLAN = dict(periods=PERIOD, ceiling='2025-08',factors=FACTORS,interactions=CASES,
            month='Prior monthly change of the inventory survey paired with its own production survey.',
            tail='Prior last two SMM labels in the same month; never the target-month tail as outcome.',
            outcome='Current full-month survey change; realized minus announced production change.',
            cuts='Exclude one formed pair, or all pairs touching a block of one or three source months.',
            physical='Tonne differences only. Fixed-cost proxy moments, no inference.',
            instruments=['month','tail'], stock='Survey total as a diagnostic proxy for unpledged goods.',
            chain='Indices start at 1 separately for stocks and output before each full sample.',
            endpoint='Extra sensitivity after observing the shared monthly endpoint; vary only the stock response.',
            scope='Ex post observation check, no fitted slope, market estimation or later period.')
GUARD = 1.e-11


def coefficients():
    kI = {}
    for s in (4,1):
        with sr.design(s) as key:
            m = sr.fj.model(sr.fj.CASES[key])
        require(min(m.k,m.kI)>0,'Positive terms')
        if s==4:
            cost = float(m.k)
        close(m.k,cost,1.e-13)
        kI[str(s)] = float(m.kI)
    return dict(k=cost,kI=kI,ratio={k:float(rho*np.sqrt(kI[str(FACTORS[k])]/cost)) for k,rho in CASES.items()})


def source(prior):
    ref = read(PE)
    require(read(prior/'audit.json')==ref and ref['plan']['smm']==SMM and
            ref['plan']['steel']==STEEL and ref['plan']['physical']==TONNES,
            'Wrong 229 archive')
    data = rows(prior/'pairs.csv',ref['local_sha256']['pairs.csv'])
    require(len(data)==282 and all(r['month']<=PLAN['ceiling'] for r in data),'Archive cutoff')
    return data


def build(data):
    def table(key,dates):
        records = mapped([r for r in data if r['case']==key],'month')
        require(list(records)==dates,'Date support '+key)
        return records
    output = []
    tonnes = table('no_base',TONNES)
    for key,dates in [('smm',SMM),('steel',STEEL)]:
        main,tail = table(key,dates),table(key+'_tail',dates)
        q_base,stock_base = 1.,1.
        for j,t in enumerate(dates):
            x,z = main[t],tail[t]
            q,f,s,i = (float(x[k]) for k in ('q','f','prior','current'))
            require(min(q,f,s,i,float(z['prior']),float(z['current']))>-1.,'Positive survey indices')
            for name,value in [('q',q),('f',f)]:
                close(value,float(z[name]),1.e-12)
            if j:
                close(float(main[dates[j-1]]['current']),s,1.e-12)
            prev = dict(month=s,tail=float(z['prior']),last_smm=float(z['current']))
            def add(unit,actual,forecast,stock,last_change=None):
                output.append(dict(source=key,period=t,unit=unit,**prev,actual=actual,
                                   forecast=forecast,stock=stock,last_change=last_change))
            add('growth',q,f,i)
            add('index',q*q_base,f*q_base,i*stock_base)
            if t in tonnes and key=='smm':
                r = tonnes[t]
                # Cross-check the shared monthly stock endpoint from both
                # adjacent survey changes. No tonnes inferred for other dates.
                require(abs(s)>1.e-9,'Endpoint cannot be recovered')
                opening = float(r['prior'])*(1+s)/s
                require(opening>0,'Invalid stock units')
                close(i*opening,float(r['current']),1.e-8)
                add('tonnes',float(r['q']),float(r['f']),float(r['current']),
                    opening*prev['tail']/(1+prev['tail']))
            q_base *= 1.+q
            stock_base *= 1.+i
    return output


def center(z):
    return z-np.mean(z,axis=0)


def unit(z):
    scale = np.linalg.norm(z,axis=0)
    require(np.min(scale)>1.e-12,'Degenerate series')
    return z/scale


def unpack(panel):
    a = np.array([[r[k] for k in ('month','tail','actual','forecast','stock')] for r in panel])
    require(a.ndim==2 and a.shape[0]>=4 and np.isfinite(a).all(),'Comparison panel')
    X = unit(center(a[:,:2]))
    q,f,s = a[:,2:].T
    return X,q,f,q-f,s


def statistics(panel):
    X,q,f,u,s = unpack(panel)
    common = np.linalg.norm(center(q))
    require(common>1.e-12,'Flat production')
    scores = X.T@np.column_stack([f,q,u])/common
    np.testing.assert_allclose(scores[:,1]-scores[:,0],scores[:,2],atol=1.e-12,rtol=0)
    stats = {}
    for j,k in enumerate(PLAN['instruments']):
        stats[k] = dict(forecast=float(scores[j,0]),actual=float(scores[j,1]),
                        miss=float(scores[j,2]),miss_corr=float(X[:,j]@unit(center(u))),
                        carry_corr=float(X[:,j]@unit(center(s))))
    return stats


def deletions(panel):
    # Even the tail comparison includes the t-1 inventory needed for the
    # current monthly change. Use the union of both instruments' supports.
    dates = [r['period'] for r in panel]
    lag = lambda m,j:str(np.datetime64(m,'M')-j)
    valid = [{t,lag(t,1),lag(t,2)} for t in dates]
    full = months(lag(dates[0],2),dates[-1])
    for label,w in [('pair',0),('month',1),('quarter',3)]:
        for i,t in enumerate(dates if not w else full[:len(full)-w+1]):
            group = [r for j,r in enumerate(panel) if
                     (j!=i if not w else valid[j].isdisjoint(full[i:i+w]))]
            yield label,t,group


def interval(x):
    x = list(x)
    return [float(min(x)),float(max(x))]


def sign(a,b):
    z = a*b
    return 'positive' if z < -GUARD else 'negative' if z > GUARD else 'indeterminate'


def sensitivity(cuts):
    stats = {}
    for label in ['pair','month','quarter']:
        values = [statistics(r) for k,_,r in cuts if k==label]
        stats[label] = dict(n=len(values))
        for name in PLAN['instruments']:
            a = [r[name] for r in values]
            stats[label][name] = dict(miss=interval(u['miss_corr'] for u in a),
                                      stock=interval(u['carry_corr'] for u in a),
                                      positive=sum(sign(u['miss_corr'],u['carry_corr'])=='positive'
                                                   for u in a))
    return stats


def weight_radius(X,y):
    """min ||w-1||_inf subject to X.T @ diag(y) @ w = 0, w >= 0.

    For two centered instruments the separating directions can be enumerated
    from lines where one component of diag(y) X d is zero. Dual ratio is
    homogeneous and fractional linear within each cone.
    """
    A = y[:,None]*X
    require(X.shape==(len(y),2) and np.linalg.matrix_rank(X)==2,'Two independent tests')
    rank = np.linalg.matrix_rank(A)
    if rank==0:
        return 0.
    if rank==1:
        col = A[:,np.linalg.norm(A,axis=0).argmax()]
        return float(abs(col.sum())/abs(col).sum())
    normals = np.column_stack([A[:,1],-A[:,0]])
    normals = normals[np.linalg.norm(normals,axis=1)>0]
    B = A@unit(normals.T)
    ratio = abs(B.sum(0))/abs(B).sum(0)
    return float(ratio.max())


def tonnes_test(panel,ratio):
    X,q,_,u,s = unpack(panel)
    require({r['unit'] for r in panel}=={'tonnes'},'Stock and output must share units')
    U,R = np.linalg.qr(X)
    require(np.linalg.cond(R)<1.e6,'Collinear dates')
    scale = np.linalg.norm(center(q))
    norms = np.linalg.norm(center(s))
    out = {}
    for name,d in ratio.items():
        y = u+d*s
        projected = U.T@y
        strength = np.linalg.norm(projected)
        rest = y-U@projected
        np.testing.assert_allclose(X.T@rest/scale,0,atol=1.e-12,rtol=0)
        out[name] = dict(coefficient=d,moments=(X.T@y/scale).tolist(),
                         discrepancy=float(strength/scale),radius=weight_radius(X,y),
                         minimum_other=float(strength/(abs(d)*norms)) if d else None)
    return out


def endpoints(panel,d):
    """Additional endpoint stress test. The longer window is not an alternative FOC."""
    X,q,_,u,s = unpack(panel)
    extra = np.array([r['last_change'] for r in panel])
    U,_ = np.linalg.qr(X)
    a = U.T@(u+d*s)
    b = d*(U.T@extra)
    scale = np.linalg.norm(center(q))
    tail = X[:,1]
    require(abs(tail@extra)>1.e-10 and d>0,'Prior-week variation')
    t = float(max(0.,min(1.,-(a@b)/(b@b))))
    return dict(extended_corr=float(tail@unit(center(s+extra))),
                stock_zero=float(-(tail@s)/(tail@extra)),
                shared_zero=float(-(tail@(u+d*s))/(d*(tail@extra))),
                extended=((X.T@(u+d*(s+extra)))/scale).tolist(),
                lower_point=t,lower_discrepancy=float(np.linalg.norm(a+t*b)/scale))


def report(records,coef):
    result = {}
    for label,dates in PERIOD.items():
        real = label=='physical'
        src = 'smm' if real else label.split('_')[0]
        parts = {}
        for unit_name in (['tonnes'] if real else ['growth','index']):
            panel = [r for r in records if r['source']==src and r['period'] in dates and r['unit']==unit_name]
            require([r['period'] for r in panel]==dates,'No omitted month')
            stats = statistics(panel)
            if unit_name!='index':
                # Chaining could carry a deleted observation forward into
                # later indices. Only delete months for unchained quantities.
                stats['nonoverlap_smm_tails'] = float(unit(center(np.array([r['tail'] for r in panel])))@
                                                       unit(center(np.array([r['last_smm'] for r in panel]))))
                cuts = list(deletions(panel))
                stats['deletions'] = sensitivity(cuts)
            if real:
                stats['joint'] = tonnes_test(panel,coef['ratio'])
                stats['endpoint'] = endpoints(panel,coef['ratio']['shared'])
                stats['stress'] = {}
                for name in ('pair','month','quarter'):
                    probes = [tonnes_test(r,coef['ratio']) for j,_,r in cuts if j==name]
                    stats['stress'][name] = {k:{field:interval([t[k][field] for t in probes])
                        for field in ('discrepancy','radius','minimum_other') if stats['joint'][k][field] is not None}
                        for k in CASES}
            parts[unit_name] = stats
        result[label] = dict(n=len(dates),**parts)
    return result


def validate(v):
    check_hashes(v,FILES)
    a,b = read(PE),read(WD)
    require(v['plan']==PLAN and not v['estimated'] and
            v['input']==a['local_sha256']['pairs.csv'] and set(v['results'])==set(PERIOD),
            'Horizon and upstream archive')
    coef = v['cost']
    require(coef['k']>0 and min(coef['kI'].values())>0 and set(coef['ratio'])==set(CASES),'Coefficients')
    close(coef['kI']['4'],4*coef['kI']['1'],1.e-12)
    for k,rho in CASES.items():
        close(coef['ratio'][k],rho*np.sqrt(coef['kI'][str(FACTORS[k])]/coef['k']),1.e-13)
    for name,dates in PERIOD.items():
        case = v['results'][name]
        physical = name=='physical'
        require(case['n']==len(dates) and
                set(case)==({'n','tonnes'} if physical else {'n','growth','index'}),'Panel coverage')
        for group in (['tonnes'] if physical else ['growth','index']):
            obj = case[group]
            for k in PLAN['instruments']:
                z = obj[k]
                close(z['actual']-z['forecast'],z['miss'],1.e-12)
                require(max(abs(z[a]) for a in ('actual','miss_corr','carry_corr'))<=1.+GUARD,'Correlation')
            if group=='index':
                continue
            require(abs(obj['nonoverlap_smm_tails'])<=1.+GUARD,'Independent labels')
            for label in ('pair','month','quarter'):
                d = obj['deletions'][label]
                size = len(months(dates[0],dates[-1]))
                expected = len(dates) if label=='pair' else size+2*(label=='month')
                require(d['n']==expected,'Source blocks')
                for k in PLAN['instruments']:
                    require(0<=d[k]['positive']<=d['n'] and
                            all(-1.-GUARD<=d[k][u][0]<=d[k][u][1]<=1.+GUARD for u in ('miss','stock')),
                            'Deletion range')
    for key in ('smm','steel'):
        z = v['results'][key]['growth']
        close(z['month']['miss'],a['results'][key]['lag'],1.e-12)
        close(z['month']['miss_corr'],a['results'][key]['raw_corr'],1.e-12)
        for label,test in [('all',z),('joint',v['results'][key+'_overlap']['growth'])]:
            ref = b['results'][key][label]['metrics']
            for j in ('actual','forecast','miss'):
                close(test['tail'][j],ref[j],1.e-12)
            close(test['tail']['miss_corr'],ref['corr_miss'],1.e-12)
    t = v['results']['physical']['tonnes']
    for k in CASES:
        z = t['joint'][k]
        close(z['coefficient'],coef['ratio'][k],1.e-13)
        require(0<=z['radius']<=1.+GUARD and len(z['moments'])==2 and
                max(map(abs,z['moments']))<=z['discrepancy']+GUARD and
                (z['minimum_other'] is None if not CASES[k] else z['minimum_other']>=0),
                'Two instrument projection')
        for stress in t['stress'].values():
            require(all(0<=l<=h for l,h in stress[k].values()),'Counterpart intervals')
    e = t['endpoint']
    require(0<=e['lower_point']<=1. and
            0<=e['lower_discrepancy']<=t['joint']['shared']['discrepancy']+GUARD,'Endpoint bound')
    close(t['joint']['shared']['moments'][1]*(1-e['shared_zero'])+
          e['shared_zero']*e['extended'][1],0,1.e-12)
    close(t['joint']['shared']['moments'][1]*(1-e['stock_zero'])+
          e['stock_zero']*e['extended'][1],t['joint']['separate']['moments'][1],1.e-12)
    for j,instrument in enumerate(PLAN['instruments']):
        close(t['joint']['separate']['moments'][j],t[instrument]['miss'],1.e-12)
        close(t['joint']['shared']['moments'][j]+t['joint']['substitute']['moments'][j],
              2*t[instrument]['miss'],1.e-12)
    return v


def run(prior,out):
    private_directory(out)
    data = build(source(prior))
    coef = coefficients()
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),estimated=False,cost=coef,
             input=read(PE)['local_sha256']['pairs.csv'],results=report(data,coef))
    return finish(out,validate(v),{'checks.csv':data})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--prior',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.prior,args.out)
    if args.publish:
        write_json(OUT,v)
    print(v['results']['physical']['tonnes']['joint'])
