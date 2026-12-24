"""Production plans, subsequent realizations and stock held at the previous close."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import stock_selection as st, plan_vintages as pv, plant_coverage as pc
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_stock_schedule_20261224.json'
FILES = list(dict.fromkeys([*st.FILES, *pv.FILES, *pc.FILES, pv.OUT,pc.OUT,Path(__file__).resolve()]))
MONTHS = months('2024-07','2025-08')
PLAN = dict(months=MONTHS, short=MONTHS[:9], windows=[20,36], paths=16,
            stock=['SMM','Mysteel'], variants=['monthly','daily','old_scope','no_expansion',
            'no_rate_conflict','no_feb_mar','joint9','smm_vintages9'],
            unit='log change, last observed monthly factory stock, no interpolation',
            decomposition='Common output denominator, plan levels normalized by previous output',
            replay=st.rep.PLAN, all_branches=16, selected=False)

def dot(x,y):
    return float(np.dot(x-x.mean(),y-y.mean()))


def corr(x,y):
    return dot(x,y)/np.sqrt(dot(x,x)*dot(y,y))


def split(x,y,parts):
    require(len(x)==len(y)==len(parts) and len(x)>=5 and
            np.isfinite(parts).all() and np.isfinite([x,y]).all(), 'Invalid series')
    np.testing.assert_allclose(parts.sum(1),y,rtol=0,atol=1.e-12)
    scale = np.sqrt(dot(x,x)*dot(y,y))
    require(scale>1.e-12,'No output or stock movement')
    weights = [dot(x,u)/scale for u in parts.T]
    close(sum(weights),corr(x,y),1.e-12)
    f = parts[:,0]
    omit = []
    for i in range(len(x)):
        keep = np.arange(len(x))!=i
        omit.append([corr(x[keep],v[keep]) for v in (y,f)])
    return dict(n=len(x),quantity=corr(x,y),plan=corr(x,f),parts=weights,
                omit_min=np.min(omit,axis=0).tolist(),omit_max=np.max(omit,axis=0).tolist())


def components(y,*cumulative):
    return np.diff(np.column_stack([np.zeros_like(y),*cumulative,y]),axis=1)


def real(base):
    u,_,cal,_ = st.mj.observations(base,base/'夜间推进_20261223')
    require(st.mj.DATES[2:-1]==MONTHS,'Production months')
    grid = {r['month']:r for r in cal if r['slot']=='10'}
    steel = mapped(pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    seen = read(pc.REF)['monthly']
    vintage = mapped(rows(base/'排产时点_20261220/预告版本/正式核验/same.csv',
                          read(pv.OUT)['local_sha256']['same.csv']),'month')
    details = []
    for j,m in enumerate(MONTHS,2):
        prev,older = st.mj.DATES[j-1],st.mj.DATES[j-2]
        row = steel[m]
        q = float(row['prior_t'])
        close(q,float(steel[prev]['actual_t']),1.e-10)
        # The calendar release column in section 207 is a *production* timestamp.
        stock_date = max(seen[t]['seen_label'] for t in (prev,older))
        plan_date = row['plan_reported']
        require(plan_date[:7]==m and plan_date==grid[prev]['release'] and
                stock_date>prev and stock_date<row['reported'], 'Plan, inventory and output dates')
        days = lambda t:monthrange(*map(int,t.split('-')))[1]
        other = vintage.get(m)
        require((other is not None)==(j<11),'Overlap')
        details.append(dict(month=m, prior_week=grid[prev]['survey'], prior_inventory=stock_date,
                            plan=plan_date, actual=row['reported'], first=other['first_at'] if other else '',
                            expansion=bool(row['old_t']),rate_conflict=row['plan_rate_compatible']=='False',
                            announced=np.log(float(row['planned_t'])/q),
                            survey=np.log(float(row['actual_t'])/q),
                            original=np.log(float(row['old_t'] or row['actual_t'])/q),
                            days=np.log(days(m)/days(prev)),three=u[9,j-1,1],
                            SMM=u[9,j-2,2],Mysteel=u[33,j-2,2]))
    report = dict(known_before_plan=[d['month'] for d in details if d['prior_inventory']<d['plan']],
                  primary_issues=[d['month'] for d in details if d['rate_conflict']],
                  expansion=[d['month'] for d in details if d['expansion']],
                  smm_pre=[d['month'] for d in details if d['first'] and d['first'][:7]<d['month']],
                  smm_before_inventory=sum(d['first']<d['prior_inventory'] for d in details[:9]),
                  sample={})
    y,f,r,prior,days = [np.array([d[k] for d in details]) for k in
                        ('three','announced','survey','original','days')]
    vs = [np.array([float(vintage[m][k]) for m in PLAN['short']]) for k in ('first','last','initial','book')]
    for name in PLAN['stock']:
        x = np.array([d[name] for d in details])
        results = report['sample'][name] = {}
        for k in PLAN['variants']:
            if k=='smm_vintages9':
                results[k] = split(x[:9],y[:9],components(y[:9],*vs))
                continue
            keep = np.array([not ((k=='no_expansion' and d['expansion']) or
                                 (k=='no_rate_conflict' and d['rate_conflict']) or
                                 (k=='no_feb_mar' and d['month'][-2:] in ('02','03')) or
                                 (k=='joint9' and d['month'] not in PLAN['short'])) for d in details])
            shift = days if k=='daily' else np.zeros_like(y)
            realized = prior if k=='old_scope' else r
            data = components(y-shift,f-shift,realized-shift)
            result = split(x[keep],(y-shift)[keep],data[keep])
            result['own_quantity'] = corr(x[keep],(realized-shift)[keep])
            results[k] = result
    return report,details


def conditional(base,root,s,out):
    """Reopen the policy and integrate output over all innovation realizations."""
    private_directory(out)
    _,x,z,rec,_ = st.archive(base,root,s,6)
    n = PLAN['paths']
    tape = st.rep.tape()
    saved = []
    with st.fit.design(s):
        m,f,meta = st.proj.load(base,root,s,6)
        require(meta['policy']==rec['policy'] and meta['correction']==rec['projection'],'Same policy')
        for start in PLAN['windows']:
            for t in range(start+1,start+15):
                h = x[:,t]
                current = f(h)
                child = m.successors(h,current)
                following = f(child.reshape(n*16,m.ns))
                price_kernel = m.p.beta*(following['consumption'][:,1].reshape(n,16) /
                                          current['consumption'][:,1,None])**(-m.p.gamma[1])
                q = following['q'].reshape(n,16)
                branch = tape[:,t+1]
                selected = np.arange(n),branch
                for actual,archived in [(child[selected],x[:,t+1]),(current['planned'],z['planned'][:,t]),
                                        (q[selected],z['q'][:,t+1]),(current['q'],z['q'][:,t])]:
                    np.testing.assert_allclose(actual,archived,atol=1.e-12,rtol=0)
                val = price_kernel@m.prob
                target = (price_kernel*q)@m.prob/val
                gap = val*(target-current['planned'])
                require(np.isfinite(gap).all() and val.min()>0 and q.min()>0,'Forecast support')
                for i in range(n):
                    saved.append(dict(start=start,t=t,path=i,selected=int(branch[i]),
                                      planned=current['planned'][i],weighted=target[i],mass=val[i],
                                      gap=gap[i],**{'q'+str(j):qty for j,qty in enumerate(q[i])},
                                      **{'w'+str(j):weight for j,weight in enumerate(price_kernel[i])}))
            print('Integrated',s,start,flush=True)
    record = dict(sha256_lf=fingerprints(FILES),plan=PLAN,policy=rec['policy'],factor=s,
                  projection=rec['projection'],max_gap=max(abs(v['gap']) for v in saved))
    return finish(out,record,{'tree.csv':saved})

def mixture(x,g):
    """Equal weight on each parent month and every child of that month."""
    center = np.mean(g,axis=1)
    var = float(np.var(center))
    rest = float(np.mean(np.var(g,axis=1)))
    close(var+rest,float(np.var(g)),1.e-15)
    rho = corr(x,center)
    realized = corr(np.repeat(x,g.shape[1]),g.ravel())
    close(realized,rho*np.sqrt(var/(var+rest)),1.e-12)
    return dict(signal=rho,integrated=realized,uncertain_share=rest/(var+rest))


def model(root,base,s,folder):
    rec = read(folder/'audit.json')
    check_hashes(rec,FILES)
    _,state,z,a,_ = st.archive(base,root,s,6)
    require(rec['policy']==a['policy'] and rec['projection']==a['projection'] and
            rec['factor']==s and rec['plan']==PLAN,'Branch provenance')
    raw = rows(folder/'tree.csv',rec['local_sha256']['tree.csv'])
    require(len(raw)==32*14 and max(abs(float(r['gap'])) for r in raw)==rec['max_gap'],
            'Conditional support')
    grid = {(int(r['path']),int(r['t'])):r for r in raw}
    results = []
    for start in PLAN['windows']:
        for i in range(PLAN['paths']):
            seq = [grid[i,t] for t in range(start+1,start+15)]
            chosen = [int(r['selected']) for r in seq]
            q = np.array([[float(r['q'+str(j)]) for j in range(16)] for r in seq])
            weights = np.array([[float(r['w'+str(j)]) for j in range(16)] for r in seq])
            prev = slice(start+1,start+15)
            now = slice(start+2,start+16)
            output,plan = z['q'][i,now],z['planned'][i,prev]
            np.testing.assert_allclose(q[np.arange(14),chosen],output,rtol=0,atol=1.e-12)
            np.testing.assert_allclose(plan,state[i,now,17],rtol=0,atol=1.e-12)
            np.testing.assert_allclose(np.mean((q-plan[:,None])*weights,axis=1),
                                       [float(r['gap']) for r in seq],rtol=0,atol=1.e-14)
            lagged = z['q'][i,prev]
            survey = .5*(z['physical'][i]+z['inv'][i])
            x = np.diff(np.log(survey[start:start+15]))
            f,y = np.log(plan/lagged),np.log(output/lagged)
            g = np.log(q/lagged[:,None])
            stat = split(x,y,components(y,f))
            # Exact log gap between planned growth and average output growth.
            # Distinguish numerical FOC residual, pricing-kernel tilt and log curvature.
            weighted = np.sum(q*weights,axis=1)/weights.sum(1)
            pieces = [np.log(plan/weighted),np.log(weighted/q.mean(1)),
                      np.log(q.mean(1)/lagged)-g.mean(1)]
            np.testing.assert_allclose(sum(pieces),f-g.mean(1),atol=1.e-12,rtol=0)
            results.append(dict(factor=s,start=start,path=i,plan=stat['plan'],quantity=stat['quantity'],
                                announced=stat['parts'][0],execution=stat['parts'][1],
                                **mixture(x,g),equation=max(abs(pieces[0])),
                                pricing=max(abs(pieces[1])),curvature=max(abs(pieces[2]))))
    stats = {k:dict(mean=float(u.mean()),median=float(np.median(u)),min=float(u.min()),max=float(u.max()))
             for k in list(results[0])[3:] for u in [np.array([v[k] for v in results])]}
    return dict(factor=s,source=digest(folder/'audit.json'),policy=a['policy'],projection=a['projection'],
                windows=len(results),children=len(raw)*16,peak=rec['max_gap'],measures=stats),results


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==3 and not v['estimation'],'Plan or scope')
    for name in PLAN['stock']:
        by = v['market']['sample'][name]
        require(list(by)==PLAN['variants'],'Sensitivities')
        for k,r in by.items():
            close(r['quantity'],sum(r['parts']),1.e-12)
            require(r['n']==(9 if k in ('joint9','smm_vintages9') else
                             12 if k in ('no_expansion','no_rate_conflict','no_feb_mar') else 14),
                    'Actual overlaps')
    for s,r in zip(st.fit.FACTORS,v['cases'],strict=True):
        require(r['factor']==s and r['windows']==32 and r['children']==7168,'Path coverage')
        stats = r['measures']
        close(stats['quantity']['mean'],stats['announced']['mean']+stats['execution']['mean'])
        require(stats['uncertain_share']['min']>=0 and stats['uncertain_share']['max']<=1,
                'Forecast variance shares')
    return v


def report(base,root,work,out,upstream=st.OUT):
    private_directory(out)
    market,dates = real(base)
    cases,detail = [],[]
    selection = st.validate(read(upstream))
    for s,record in zip(st.fit.FACTORS,selection['cases'],strict=True):
        info,windows = model(root,base,s,work/str(s))
        require(info['policy']==record['high']['policy'] and info['projection']==record['high']['projection'],
                'Wrong reference policy')
        info['passed'] = record['numerical'] and info['peak']<=st.rep.PLAN['limit']
        close(info['measures']['quantity']['mean'],record['market']['mean_q_lag'],1.e-10)
        detail.extend(windows)
        cases.append(info)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,selection=digest(upstream,True),
             market=market,cases=cases,estimation=False)
    return finish(out,validate(v),{'calendar.csv':dates,'windows.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','root','work'):
        cli.add_argument('--'+key,required=True,type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--upstream',type=Path,default=st.OUT)
    cli.add_argument('--factor',type=int,choices=st.fit.FACTORS)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    if args.factor is not None:
        require(args.out is None and not args.publish,'Run each branch panel separately')
        conditional(args.base,args.root,args.factor,args.work/str(args.factor))
    else:
        require(args.out is not None,'Supply a new output folder')
        result=report(args.base,args.root,args.work,args.out,args.upstream)
        if args.publish:
            require(result['selection']==digest(st.OUT,True),'Publish only against the released source')
            write_json(OUT,result)
