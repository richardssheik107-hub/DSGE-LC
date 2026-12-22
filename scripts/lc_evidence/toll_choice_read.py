"""Compare matched frozen toll allocations and identify the limits of the ownership ledger."""
import argparse
from pathlib import Path

import numpy as np

from . import price_report as pr, toll_choice_audit as a
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

pc = pr.pc
FILES = list(dict.fromkeys([*a.FILES, *pc.FILES, Path(pr.__file__).resolve(), Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_toll_choice_20261223.json'
PLAN = dict(source=a.PLAN, dates=pc.PLAN['dates'], tags=pc.PLAN['waves'], cases=list(a.tc.CASES),
            timing='Production-date customer fraction shared across tranches in the saved rules.',
            bounds='Flexible only. Permit reallocation between fresh and early at constant T, '
                   'equal all-in prices and no customer-specific constraints. No policy change.',
            scales='Changes of logs, basis log(F/P), centered within paths. Constant mix has no correlation.')
FIELDS = list(dict.fromkeys(pc.KEYS+['charge','fraction','toll','batch_new','committed_own',
              'unassigned','client','earmarked','due_next','fee','U','ds','point_price','advance_price']))
DIRECTIONS = ['pq','ps','now','future','gap','qs','lag']
MATCH = ['spot','q','physical','forward','inv','c','toll','client','active','planned','q_sc','q_mica']


def bounds(t, fresh, early):
    """Client stock H, ordinary processing T-H. Preserve all four nonnegative cells."""
    t, fresh, early = map(np.asarray, (t, fresh, early))
    require(np.all((t>=0)&(fresh>=0)&(early>=0)&(t<=fresh+early)), 'Feasible tranches')
    return np.maximum(0., t-fresh), np.minimum(t, early)


def receipt(t, fresh, early, h, ds, price, fee, discount):
    return (price*(ds+fresh-(t-h))+(price-discount)*(early-h)
            +fee*(t-h)+(fee-discount)*h)


def maximum(x):
    return float(np.max(np.abs(x)))


def audit(m,z):
    t, q, x, p, ds, fee = (z[k] for k in ('toll','q','batch_new','spot','ds','fee'))
    early, fresh = m.e*z['due_next']/m.loss, (1-m.e)*z['due']
    stock, owner = z['physical'], z['client']
    low, high = bounds(t, fresh, early)
    require(np.all((low<=owner)&(owner<=high)&(early>0)&(fresh>0)&(q>x)&(x>t)&(t>0)),
            'Ownership support')
    discount = m.share*z['U']
    target = p*(ds+fresh+early)-discount*early+(fee-p)*t
    check = [q-sum(z['q_'+k] for k in a.ROUTES), stock-z['inv']-owner-z['earmarked'],
             owner-early*t/x, x-fresh-early, q-z['unassigned']-z['committed_own']-t,
             t-z['fraction']*x, stock-z['inv']-early,
             z['point_price']-p-z['fraction']*z['charge'],
             z['advance_price']-z['point_price']+discount-m.charge_store]
    if q.shape[1]>1:
        check.extend([z['due'][:,1:]-z['due_next'][:,:-1],
                      m.loss*early[:,:-1]-m.e*z['due'][:,1:]])
    cash = [receipt(t,fresh,early,h,ds,p,fee,discount)-target for h in (low,owner,high)]
    fixed = not m.flexible
    if fixed:
        check.append(z['fraction']-m.tau)
    else:
        check.append(z['charge'])
    errors = dict(physical=max(map(maximum, check)), cash=max(map(maximum, cash)))
    require(max(errors.values())<1.e-12, 'Stock, timing and revenue')
    share_error = max(maximum(z['q_'+k]/q-w) for k,w in zip(a.ROUTES,m.shares,strict=True))
    width = (high-low)/early
    return dict(error=errors, mix_deviation=maximum(t/q-m.theta), technology_deviation=share_error,
                min_fraction=float((t/x).min()), max_fraction=float((t/x).max()),
                toll_over_output=float(np.mean(t/q)), mean_fraction=float(np.mean(t/x)),
                max_charge=maximum(z['charge']), average_stock_shares=[
                    float(np.mean(z[k]/stock)) for k in ('inv','earmarked','client')],
                alternatives=None if fixed else dict(
                    minimum_width=float(width.min()), maximum_width=float(width.max()),
                    mean_client_range=[float(np.mean(h/stock)) for h in (low,high)],
                    all_zero_to_full=bool(np.all(low==0.) and np.all(high==early))))


def stats(z, dates, constant):
    lo, hi = dates
    def delta(v,n=0):
        return np.log(v[:,lo+n:hi+n]/v[:,lo+n-1:hi+n-1])
    p,q,s = [delta(z[k]) for k in ('spot','q','physical')]
    pm,pp = delta(z['spot'],-1),delta(z['spot'],1)
    b = np.log(z['forward'][:,lo:hi]/z['spot'][:,lo:hi])
    rel = delta(z['q_mica'])-delta(z['q_sc'])
    dev = {k:pr.sd(v) for k,v in dict(p=p,q=q,s=s,b=b,r=rel).items()}
    require(all(dev[k]>1.e-12 for k in ['p','q','s','b']) and
            ((dev['r']<1.e-12) if constant else (dev['r']>1.e-12)), 'Mix variation')
    pairs = dict(pq=(p,q),ps=(p,s),now=(p,b),future=(b,pp),qs=(q,s),lag=(pm,q))
    if not constant:
        pairs.update(relative=(p,rel), relative_q=(q,rel))
    def summarize(i):
        cor = {k:pc.dj.cor(x[i],y[i]) for k,(x,y) in pairs.items()}
        cor['gap'] = cor['now']-cor['future']
        return cor
    single = [summarize(slice(j,j+1)) for j in range(len(p))]
    data = dict(cor=summarize(slice(None)),sd=dev,n=len(p),
                count=int(sum(pc.four(r) for r in single)))
    if not constant:
        base = np.log(np.stack([z[k] for k in pc.KEYS],axis=-1))
        orig,_ = pc.table(base,dates)
        for k,v in data['cor'].items():
            close(v,orig['cor'][k],1.e-10)
        require(data['count']==orig['count'],'Calendar check')
    return data,single


def load(key,root,outrows):
    m, mod = a.tc.Choice(a.tc.CASES[key]), a.driver()
    directory = root/'委外冻结'/key
    policy = root/'委外对照'/key/'order6.npz'
    meta = read(policy.with_suffix('.json'))
    check_hashes(meta,a.tc.FILES)
    rec,series = mod.archive(directory)
    require(meta['order']==6 and meta['case']==a.tc.CASES[key] and key==rec['name']
            and meta['policy_sha256']==rec['policy']==digest(policy),'Degree, design and fingerprints')
    result = dict(policy=rec['policy'], metadata=digest(policy.with_suffix('.json')),
                  archive=digest(directory/'audit.json'), local=rec['local_sha256'],
                  anchor=dict(theta=m.theta,tau=m.tau,capacity_share=m.ded,q=m.c0.q,c=m.c0.commitment),
                  accepted=rec['accepted'], direct=rec['direct'], batches={})
    histories = {}
    for tag,tape in mod.tapes():
        summary = rec['groups'][tag]
        d = result['batches'][tag] = {k:v for k,v in summary.items() if k not in ('descriptive','first')}
        if not rec['accepted']:
            continue
        data = sorted(series[tag],key=lambda r:(r['path'],r['t']))
        d['inputs'] = pr.check_inputs(m,data,tape)
        z = histories[tag] = {k:np.array([r[k] for r in data]).reshape(tape.shape) for k in FIELDS}
        d['allocation'] = audit(m,z)
        if tag=='impact':
            d['impact'] = pc.dj.impact(data,m)
            continue
        d['periods'] = {}
        for label,dates in PLAN['dates'].items():
            item,single = stats(z,dates,key=='same_all_free')
            d['periods'][label] = item
            for j,cor in enumerate(single):
                outrows.append(dict(key=key,batch=tag,window=label,path=j,
                               **{k:cor.get(k,'') for k in pc.STAT}))
    return result,histories


def run(root,out):
    private_directory(out)
    report = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={},pairs={})
    rows,history = [],{}
    for k in PLAN['cases']:
        report['cases'][k],history[k] = load(k,root,rows)
        print(k,flush=True)
    for name in a.tc.tm.qp.NAMES:
        f,r = name+'_free',name+'_fixed'
        if not (history[f] and history[r]):
            continue
        report['pairs'][name] = {}
        for tag in PLAN['tags']:
            left,right = history[f][tag], history[r][tag]
            report['pairs'][name][tag] = {k:maximum(np.log(left[k]/right[k])) for k in MATCH}
    return finish(out,validate(report),{'paths.csv':rows} if rows else {})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['cases'],'Four policies')
    mod,base = a.driver(),v['cases'][PLAN['cases'][0]]['anchor']
    require(len({item['policy'] for item in v['cases'].values()})==len(PLAN['cases']),'Distinct solutions')
    for key,item in v['cases'].items():
        anchor = item['anchor']
        require(all(0.<x<1. for x in anchor.values()),'Interior anchor')
        for k,x in anchor.items():
            close(x,base[k],1.e-11)
        close(anchor['theta'],anchor['capacity_share'],1.e-11)
        require(item['accepted']==mod.passed(dict(groups=item['batches'],direct=item['direct']))
                and list(item['batches'])==PLAN['tags'],'Admission')
        for tag,tape in mod.tapes():
            d = item['batches'][tag]
            require(d['requested']==tape.size==d['passed']+d['failed_rows']+d['after_stop']
                    and ('allocation' in d)==item['accepted'],'History retained')
            if not item['accepted']:
                continue
            r = d['allocation']
            require(d['inputs']<1.e-13 and max(r['error'].values())<1.e-12
                    and 0.<r['min_fraction']<=r['mean_fraction']+1.e-12
                    and r['mean_fraction']-1.e-12<=r['max_fraction']<1.
                    and min(r['average_stock_shares'])>0.,'Allocation')
            close(sum(r['average_stock_shares']),1.,1.e-12)
            if key.endswith('_free'):
                b = r['alternatives']
                require(r['max_charge']<1.e-12 and 0.<b['minimum_width']<=b['maximum_width']<=1.
                        and 0.<=b['mean_client_range'][0]<=r['average_stock_shares'][2]<=
                        b['mean_client_range'][1]<=1.,'Flexibility')
            else:
                require(r['alternatives'] is None,'Fixed allocation')
                for f in ['min_fraction','max_fraction']:
                    close(r[f],anchor['tau'],1.e-12)
            const = key=='same_all_free'
            if const:
                require(max(r['mix_deviation'],r['technology_deviation'])<1.e-12,'Homogeneous technology')
            if tag=='impact':
                for y in d['impact'].values():
                    close(y['due'],0.,1.e-12)
                    close(y['q'],sum(y['q_'+j] for j in a.ROUTES),1.e-12)
                    close(y['inv']+y['earmarked']+y['client'],y['physical'],1.e-12)
                continue
            require(list(d['periods'])==list(PLAN['dates']),'Both calendar windows')
            for s in d['periods'].values():
                c = s['cor']
                require(s['n']==len(tape) and 0<=s['count']<=len(tape) and
                        set(c)==set(DIRECTIONS if const else pc.STAT),'Calendar')
                require(all(abs(x)<=1.+1.e-10 for k,x in c.items() if k!='gap')
                        and (s['sd']['r']<1.e-12)==const,'Correlation')
                close(c['gap'],c['now']-c['future'],1.e-12)
    require(list(v['pairs'])==[name for name in a.tc.tm.qp.NAMES
            if all(v['cases'][name+k]['accepted'] for k in ('_free','_fixed'))],'Matched comparisons')
    for pair in v['pairs'].values():
        require(list(pair)==PLAN['tags'] and all(list(t)==MATCH and min(t.values())>=0. and
                np.isfinite(list(t.values())).all() for t in pair.values()),'Matched values')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.root is None:
        require(args.out is None and not args.publish,'Source')
        validate(read(OUT))
    else:
        data = run(args.root,args.out)
        if args.publish:
            write_json(OUT,data)
