"""Matched frozen policies, full recorded residual panel, physical flow reconciliation."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import stock_replay as rep, market_joint as mj
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_stock_selection_20261224.json'
FILES = list(dict.fromkeys([*rep.FILES, *mj.FILES, Path(__file__).resolve()]))
PLAN = dict(replay=rep.PLAN, sample_months=15, share=.5, higher=6, diagnostic=4,
            trees=[0,20,59], tree_path=0, allowance=1.e-8,
            origin='own deterministic portfolio, common physical anchor',
            reported=['SMM/close/10','SMM/close/end','Mysteel/close/10','Mysteel/close/end'])
COLS = ('spot','q','inv','physical','forward')
PARTS = ('spot_exit','first_delivery','second_delivery','free_net','contract_net')
a, proj, fit = rep.a, rep.proj, rep.fit


def archive(base, root, s, degree):
    home = root/f'audit{degree}A'/str(s)
    rec = read(home/'audit.json')
    check_hashes(rec, rep.FILES)
    require(rec['factor']==s and degree==rec['order'] and rec['plan']==rep.PLAN,
            'Design, order or random seed')
    src, target = proj.paths(base, root, s, degree)
    sample, field = target/'training.npz','tape'
    if (s,degree)==(4,6):
        sample = base/'夜间推进_20261223'/'原料投影输入'/fit.REFERENCE/'projection.npz'
        field = 'tapes'
    for path,name in [(src,'policy'),(target/'rule.npz','projection'),(sample,'sample')]:
        require(digest(path)==rec[name], 'Unmatched policy, rule or training data')
    with np.load(sample, allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank[field],proj.fp.tapes())
    with np.load(src, allow_pickle=False) as bank:
        anchor = bank['base']
    n, T = rep.PLAN['paths'], rep.PLAN['months']
    signs = rep.tape()
    panel = rows(home/'rows.csv',rec['local_sha256']['rows.csv'])
    eq = rows(home/'equations.csv',rec['local_sha256']['equations.csv'])
    require(len(panel)==len(eq)==n*T and len(eq[0])>200, 'All paths, months and original equations')
    losers, events = set(), []
    for j,(r,e) in enumerate(zip(panel,eq,strict=True)):
        t,i = divmod(j,n)
        require((t,i)==(int(r['t']),int(r['path']))==(int(e.pop('t')),int(e.pop('path')))
                and signs[i,t]==int(r['sign']), 'Shuffled paths or equations')
        residuals = {k:float(v) for k,v in e.items()}
        require(np.isfinite(list(residuals.values())).all(),'Nonfinite equation')
        key = max(residuals,key=lambda k:abs(residuals[k]))
        require(key==r['binding'] and abs(residuals[key])==float(r['peak']), 'Raw residual peak')
        close(abs(residuals['settlement']),float(r['settlement']),1.e-15)
        valid = rep.passes({k:float(r[k]) for k in ['peak','floor','settlement']})
        require(str(valid)==r['valid'],'Failure flag')
        if not valid:
            losers.add(i)
            events.append(dict(factor=s,order=degree,**r))
    require(len(losers)==n-rec['passed_paths'] and rec['failures']==len(events),
            'Failure coverage')
    z = {k:np.array([float(r[k]) for r in panel]).reshape(T,n).T
         for k in (*rep.FIELDS,'peak','floor','settlement','basis','premium','forecast')}
    x = np.array([json.loads(r['state']) for r in panel]).reshape(T,n,27).transpose(1,0,2)
    require(np.isfinite(x).all() and np.isfinite(list(z.values())).all(),'Missing state')
    require(rec['max_error']==z['peak'].max() and rec['min_margin']==z['floor'].min()
            and rec['max_settlement']==z['settlement'].max(), 'Incorrect extrema')
    close(rec['kI'],s*rec['spot']/rec['q'],1.e-13)
    err = [z['adjust_deriv']-rec['kI']*(z['inv']-x[:,:,18]),
           z['adjustment']-.5*rec['kI']*(z['inv']-x[:,:,18])**2,
           z['basis']-z['forward']+z['spot'],z['premium']-z['forecast']+z['forward']]
    require(np.max(np.abs(err))<1.e-12, 'Incorrect inventory cost, basis or premium')
    label = {k:v for k,v in rec.items() if k not in ('plan','sha256_lf')}
    label.update(archive=digest(home/'audit.json'), equations=len(eq[0]), cost_error=float(np.max(np.abs(err))))
    return anchor, x, z, label, events


def flows(x,z):
    """Rebuild factory exits, distinct from production billed including advance work."""
    i, f, q, c = [z[k] for k in ('inv','physical','q','c')]
    prev, due, old = x[:,:,18], x[:,:,19], x[:,:,5]
    a = .99
    E = z['earmarked']+z['client']
    tests = [i+E-f, E-.25*(.75*c+.25*old)/a,
             due[:,1:]-.75*c[:,:-1]-.25*old[:,:-1], prev[:,1:]-i[:,:-1],
             old[:,1:]-c[:,:-1], a*E[:,:-1]-.25*due[:,1:],
             z['delivered']-q-a*prev+i]
    # Δlog Q from t=2 onward only. Two lagged commitments are observed at t>=1.
    early = old[:,1:]*.75
    late = old[:,:-1]*.25
    entry = f[:,1:]-a*f[:,:-1]
    spot = z['delivered'][:,1:]-E[:,1:]-.75*due[:,1:]
    free = i[:,1:]-a*i[:,:-1]
    advance = E[:,1:]-a*E[:,:-1]
    parts = np.stack([spot,early,late,free,advance],axis=2)
    tests += [entry-free-advance, parts.sum(2)-q[:,1:]]
    error = float(max(abs(v).max() for v in tests))
    require(error<1.e-12 and min(spot.min(),i.min(),E.min())>0,'Physical ledger')
    return parts,error


def contributions(q, stock, parts):
    """14 within-window changes, last month's log stock growth against today's output."""
    diff = np.diff(q[:,1:])
    growth = np.diff(np.log(q[:,1:]))
    slope = np.divide(growth,diff,out=1./q[:,1:-1],where=diff!=0)
    by_component = np.diff(parts,axis=1)*slope[:,:,None]
    np.testing.assert_allclose(by_component.sum(2),growth,atol=1.e-12,rtol=0)
    x = np.diff(np.log(stock[:,:-1]))
    x -= x.mean(1,keepdims=True)
    den = np.linalg.norm(x,axis=1)*np.linalg.norm(growth-growth.mean(1,keepdims=True),axis=1)
    require(den.min()>1.e-12,'Degenerate lags')
    return np.einsum('nt,ntj->nj',x,by_component)/den[:,None]


def profiles(series):
    short = series[:,1:,:].copy()
    lag = short.copy()
    lag[:,:,2] = series[:,:-1,2]
    return dict(full=mj.profiles(series),now=mj.profiles(short),lag=mj.profiles(lag))


def summarize(v,obs):
    lo,hi = obs.min(0),obs.max(0)
    match = (v>=lo)&(v<=hi)
    return dict(median=np.median(v,axis=0).tolist(),minimum=v.min(0).tolist(),maximum=v.max(0).tolist(),
                inside=match.sum(0).tolist(),all_corr=int(match[:,:7].all(1).sum()),
                all_metrics=int(match.all(1).sum()))


def market(z,parts,obs):
    changes, pieces, detail = [],[],[]
    for t in rep.PLAN['starts']:
        sl = slice(t,t+16)
        level = {k:z[k][:,sl] for k in COLS}
        changes.append(mj.model(level,PLAN['share']))
        pieces.append(contributions(level['q'],.5*(level['physical']+level['inv']),parts[:,t:t+15]))
    raw = np.vstack(changes)
    v = profiles(raw)
    splits = np.vstack(pieces)
    np.testing.assert_allclose(splits.sum(1),v['lag'][:,3],atol=1.e-10,rtol=0)
    summary = {k:summarize(m,obs[k]) for k,m in v.items()}
    delta = v['now'][:,6]-v['lag'][:,6]
    summary.update(mean_components=splits.mean(0).tolist(),mean_q_lag=float(v['lag'][:,3].mean()),
                   current_above_lag=int((delta>0).sum()),median_step=float(np.median(delta)))
    for j,vec in enumerate(splits):
        start,path = divmod(j,rep.PLAN['paths'])
        detail.append(dict(start=rep.PLAN['starts'][start],path=path,**dict(zip(PARTS,vec)),
                           **{k+'_'+col:v[k][j,p] for k in v for p,col in enumerate(mj.METRICS)}))
    return summary,detail


def tree(m,f,x,stored):
    """No shadow-value recursion here. Discount terminal gains and ore values directly."""
    n = len(m.eps)
    first = f(x)
    y = m.successors(x,first).reshape(n,m.ns)
    second = f(y)
    w = m.successors(y,second)
    third = f(w.reshape(n*n,m.ns))
    c = a.detail(m,x,first)
    d = a.detail(m,y,second)
    e = a.detail(m,w.reshape(n*n,m.ns),third)
    trials = list(a.branches(m,y,second,w,third,d,e))
    require(len(trials)==16 and len(third['spot'])==256,'Complete tree')
    replay = a.attach(m,first)
    diff = max(float(abs(stored[k]-replay[k][0])) for k in rep.FIELDS)
    close(diff,0.,1.e-12)
    p = m.p

    def weights(j):
        start = first['consumption'][0,j]
        return (p.beta/n*(second['consumption'][:,j]/start)**(-p.gamma[j]),
                (p.beta/n)**2*(third['consumption'][:,j]/start)**(-p.gamma[j]))

    u,v = weights(2)
    ell = m.late
    delta = p.adjustment_c*(first['c'][0]-x[0,5])+(1-ell)*c['prepaid'][0]
    cost = u@((1-ell)*d['gain']-ell*d['prepaid']+p.adjustment_c*(second['c']-y[:,5]))
    delivery = float(delta-cost-ell*(v@e['gain']))
    u,v = weights(1)
    ore = c['pressure'][0]+m.kB*(c['end'][0]+u@d['end'])-v@e['pressure']
    raw = float(max(t['peak'] for t in trials))
    margin = float(min(c['floor'][0],min(t['floor'] for t in trials)))
    settlement = float(max(abs(q['settlement_error']).max() for q in (first,second,third)))
    return dict(delivery=delivery,ore=ore.tolist(),child_residual=raw,
                peak=float(max(abs(delivery),abs(ore).max(),raw)),margin=margin,
                settlement=settlement,reloaded_error=diff)


def numerics(v):
    return (v['failures']==0 and v['max_link']<=rep.PLAN['limit']
            and all(t['peak']<=rep.PLAN['limit'] and t['margin']>0
                    and t['settlement']<=rep.PLAN['settlement'] for t in v['trees']))


def extra(base,root,s,x,z):
    with fit.design(s):
        m,f,_ = proj.load(base,root,s,6)
        require((m.e,m.tau,m.late,m.p.inventory_survival)==(.25,.5,.25,.99), 'Timing')
        i = PLAN['tree_path']
        results = []
        for t in PLAN['trees']:
            row = tree(m,f,x[i,t:t+1],{k:z[k][i,t] for k in rep.FIELDS})
            if s==4:
                report = []
                qty = a.two_step(m,x[i,t:t+1],f,report)
                close(row['delivery'],float(qty[0]),1.e-13)
                np.testing.assert_allclose(row['ore'],report[0]['ore_residuals'],atol=1.e-13,rtol=0)
            results.append(dict(t=t,**row))
    return results


def validate(summary):
    check_hashes(summary,FILES)
    require(summary['plan']==PLAN and summary['metrics']==mj.METRICS and
            summary['components']==list(PARTS) and not summary['selection'],'Plan and definitions')
    require(len(summary['cases'])==3,'All cost designs')
    hashes = set()
    for j,s in enumerate(rep.fit.FACTORS):
        h = summary['cases'][j]
        for degree,key in [(4,'low'),(6,'high')]:
            r = h[key]
            require((s,degree)==(r['factor'],r['order']) and 0<=r['passed_paths']<=16
                    and r['equations']>200 and r['cost_error']<1.e-12 and r['mass_error']<1.e-12
                    and len(r['local_sha256'])==2, 'Archive guard')
            require((r['failures']==0)==(r['passed_paths']==16)==
                    (r['max_error']<=rep.PLAN['limit'] and r['min_margin']>0
                     and r['max_settlement']<=rep.PLAN['settlement']), 'Numerical qualification')
            hashes.add(r['policy'])
        require([t['t'] for t in r['trees']]==PLAN['trees'] and h['numerical']==numerics(r),
                'Independent tree')
        w = h['market']
        close(w['mean_q_lag'],sum(w['mean_components']),1.e-10)
        for k in ['full','now','lag']:
            require(len(w[k]['median'])==len(mj.METRICS) and
                    0<=w[k]['all_metrics']<=w[k]['all_corr']<=32, 'Market coverage')
    require(len(hashes)==6, 'Repeated series')
    return summary


def run(base,root,out):
    private_directory(out)
    obs = profiles(mj.observations(base,base/'夜间推进_20261223')[0][:,:15])
    actual = {key:dict(minimum=v.min(0).tolist(),maximum=v.max(0).tolist(),
                       examples={label:v[mj.LABELS.index(label)].tolist() for label in PLAN['reported']})
              for key,v in obs.items()}
    common, cases, failures, terms = None,[],[],[]
    for s in fit.FACTORS:
        case = {}
        for degree,tag in [(4,'low'),(6,'high')]:
            anchor,x,z,r,bad = archive(base,root,s,degree)
            failures.extend(bad)
            parts,r['mass_error'] = flows(x,z)
            case[tag] = r
            if common is None:
                common = anchor
            np.testing.assert_allclose(np.delete(common,[14,15]),np.delete(anchor,[14,15]),atol=1.e-13,rtol=0)
            if degree==4:
                before = anchor
            else:
                np.testing.assert_allclose(anchor,before,atol=1.e-13,rtol=0)
                r['trees'] = extra(base,root,s,x,z)
                case['numerical'] = numerics(r)
                case['market'],each = market(z,parts,obs)
                terms.extend(dict(factor=s,**row) for row in each)
                print(s,case['numerical'],r['max_error'],r['trees'],case['market']['full']['median'],
                      case['market']['mean_components'],flush=True)
        cases.append(case)
    report = dict(sha256_lf=fingerprints(FILES),plan=PLAN,metrics=mj.METRICS,components=list(PARTS),
                  observations=actual,cases=cases,selection=False)
    tables = {'comparisons.csv':terms}
    if failures:
        tables['failures.csv'] = failures
    return finish(out,validate(report),tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','root','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    report = run(args.base,args.root,args.out)
    if args.publish:
        write_json(OUT,report)
