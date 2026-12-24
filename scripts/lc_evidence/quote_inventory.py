"""LC 219. Quote-date inventory timing at fixed source, price and production dates."""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import realized_gap as rg
from .record import (VERIFY, fingerprints, finish, intake, mapped,
                     private_directory, read, require, check_hashes)

lm, mj = rg.lm, rg.mj
FILES = list(dict.fromkeys([*rg.FILES, rg.OUT, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_quote_inventory_20261224.json'
STOCK = ['current', 'previous', 'opening']
LABELS = ['SMM/10', 'SMM/end', 'Mysteel/10', 'Mysteel/end']
METRICS = ['pi', 'qi', 'ib', 'pre', 'close', 'post']
ORIGINS = dict(early=lm.STARTS['early_fixed'], late=lm.STARTS['late_fixed'],
               rolling=lm.STARTS['rolling'])
PLAN = dict(dates=rg.PLAN['lag']['dates'], labels=LABELS, metrics=METRICS, means=STOCK,
            starts=ORIGINS, groups=lm.PLAN['groups'], extra=['prior_tag','buffer_tag'],
            pair_order='After full comparison also inspect current-minus-previous using same source/date.',
            stock='I + .5 E; opening measured after physical survival, before decisions.',
            pre='Previous nominal growth, previous monthly production initial release',
            close='Current nominal growth, previous monthly production initial release',
            post='Current real growth and current three-route production growth',
            weeks='SMM last label strictly before each close; also >=7 calendar days earlier.',
            clock=rg.PLAN['lag']['clock'], common=rg.PLAN['lag']['common'],
            exclusions='Final reports are retrospective. No weekly model or latent publication time.',
            sensitivity='Drop one formed pair at each date in turn. Do not re-chain growth.')
JOINT = dict(price=[0], output=[1], raw=[2], pre=[3], close=[4], post=[5],
             pre_joint=[0,1,3], close_joint=[0,1,4], post_joint=[0,1,5], all=list(range(6)))


def scores(a, stock):
    """One window per row. Compare stock dates using the same quote and monthly controls."""
    require(a.shape[:2] == stock.shape[:2] and a.shape[2] == 6 and
            a.shape[1] in (11,13,14) and np.isfinite(a).all() and np.isfinite(stock).all(),
            'Incomplete timing panel')

    def norm(v):
        size = np.linalg.norm(v, axis=1, keepdims=True)
        require(np.min(size)>1.e-10, 'Flat observation or residual')
        return v/size

    x = a-a.mean(1,keepdims=True)
    y = stock-stock.mean(1,keepdims=True)
    raw = norm(y).swapaxes(1,2)@norm(x[:, :, :3])
    columns = [raw]
    z = np.concatenate([x[:, :, 2:3],y],axis=2)
    for pair in ([3,4], [5,4], [0,1]):
        q, r = np.linalg.qr(x[:, :, pair])
        require(np.linalg.cond(r).max()<1.e8, 'Degenerate price and output controls')
        u = norm(z-q@(q.swapaxes(1,2)@z))
        columns.append(u[:, :, 1:].swapaxes(1,2)@u[:, :, :1])
    return np.concatenate(columns,axis=2)


def quote_tag(weekly, when, gap):
    latest = (date.fromisoformat(when)-timedelta(days=gap)).isoformat()
    labels = [k for k in weekly if k<=latest]
    require(labels and gap>=1, 'No prior label')
    return max(labels)


def collect(base, ref):
    weekly = mapped(intake(base/'第一阶段_产业依据与方程检验/研究复核','lc_inventory.csv'),'date')
    monthly = mapped(mj.bridge.tp.tc.costs.panel(base), 'month')
    unshifted, _, calendar, _ = mj.observations(base, base/'夜间推进_20261223')
    grid = rg.stock_grid(base,calendar)
    lag = ref['observed']['lag']
    keep = rg.common_positions(lag)
    panels, inventories, ledger, reports = [], [], [], {}
    for label in LABELS:
        source, slot = label.split('/')
        f = source.lower()
        idx = mj.LABELS.index(source+'/close/'+slot)
        x = unshifted[idx, :15]
        rows, stocks, ages, summaries = [], [], [], []
        levels = [grid[t,slot] for t in mj.DATES[:16]]
        tags = {gap:[quote_tag(weekly,row['day'],gap) for row in levels] for gap in (1,7)}
        for j in range(2,16):
            old, prev, cur = levels[j-2:j+1]
            m, stamp = cur['month'],cur['day']
            require(PLAN['dates'][j-2] == m and old['day']<prev['day']<stamp, 'Calendar')
            q_prev, q_curr = monthly[prev['month']],monthly[m]
            release = max(old['inventory_at'],prev['inventory_at'])
            late = release >= stamp+' 15:00'
            require(late == (m in lag[slot]['late']) and q_prev['published_at'][:10] < stamp,
                    'Inventory timing mismatch or missing prior production release')
            flash = np.log1p(float(q_prev['first_mom_pct'])/100)
            pre_price = np.log(prev['spot']/old['spot'])
            price = np.log(cur['spot']/prev['spot'])
            near, buffer = [tags[g][j] for g in (1,7)]
            age = (date.fromisoformat(stamp)-date.fromisoformat(near)).days
            ages.append(age)
            summaries.append((late, cur['survey']<stamp,
                              q_curr['published_at']<stamp+' 15:00'))
            v = [np.log(cur[f]/prev[f]), np.log(prev[f]/old[f]), np.log(prev[f])]
            if source == 'SMM':
                for tag in tags.values():
                    require(tag[j-1] < tag[j], 'Overlapping weekly label')
                    v.append(np.log(float(weekly[tag[j]]['smelter_t'])/
                                    float(weekly[tag[j-1]]['smelter_t'])))
            row = [x[j-1,0],x[j-1,1],x[j-1,3],pre_price,flash,price]
            rows.append(row)
            stocks.append(v)
            labels = STOCK+PLAN['extra'] if source=='SMM' else STOCK
            ledger.append(dict(label=label, month=m, quote=stamp, prior_release=release,
                               prior_output=prev['release'], late=late, common=j-2 in keep,
                               current_release=cur['inventory_at'], previous_q_release=q_prev['published_at'],
                               same_q_release=q_curr['published_at'], prior_smm=prev['survey'],
                               current_smm=cur['survey'], tag=near, tag_start=tags[1][j-1],
                               buffer=buffer, buffer_start=tags[7][j-1],
                               **dict(zip(['p','q','b','old_p','flash','nominal_p'],row,strict=True)),
                               **{s:(v[labels.index(s)] if s in labels else '') for s in STOCK+PLAN['extra']}))
        np.testing.assert_allclose(np.array(stocks)[:,:2],np.stack((x[1:,2], x[:-1,2]),1),atol=1.e-12)
        metrics = scores(np.array([rows]),np.array([stocks]))[0]
        common = scores(np.array([rows])[:,keep],np.array([stocks])[:,keep])[0]
        np.testing.assert_allclose(common[:2][:,[2,5]],np.array(lag[slot]['common_views'][source])[:,[0,3]],
                                   atol=2.e-11,rtol=0.)
        baseline = ref['observed']['lag'][slot]['views'][source]
        np.testing.assert_allclose(metrics[:2][:,[2,5]],np.array(baseline)[:,[0,3]],atol=2.e-11,rtol=0.)
        reports[label] = dict(values={s:y.tolist() for s,y in zip(labels,metrics,strict=True)},
                              common_values={s:y.tolist() for s,y in zip(labels,common,strict=True)},
                              age_days=[min(ages),max(ages)], dates=np.sum(summaries,0).tolist(),
                              tag_in_month=sum(r['day'][:7]==t[:7]
                                               for r,t in zip(levels[2:],tags[1][2:],strict=True)))
        panels.append(rows)
        inventories.append(np.array(stocks)[:,:3])
    return np.array(panels),np.array(inventories),reports,ledger


def historical(rows):
    """Opening stock from predetermined states; ending stock independently from the flow."""
    x = np.array([r['x'] for r in rows])
    q, p, i, f = (np.array([r['current'][k] for r in rows]) for k in lm.FIELDS)
    gap = np.array([r['current_gap'] for r in rows])
    e = q-2.97*x[:,18]-4.*gap-i
    opening = .99*x[:,18]+.5*.25*x[:,19]
    stock = i+.5*e
    require(np.min([q,p,i,f,e,opening])>0, 'Positive physical history')
    err = float(np.max(abs(opening[16:]-.99*stock[:-16])))
    require(err < 1.e-11, 'Previous closing stock at opening')
    q,p,i,f,o = [np.log(v.reshape(100,16).T) for v in (q,p,stock,f,opening)]
    dp,dq,di = map(np.diff,(p,q,i))
    lag = np.diff(o)[:,1:]
    np.testing.assert_allclose(lag,di[:,:-1],atol=1.e-11,rtol=0.)
    a = np.stack((dp[:,1:],dq[:,1:],(f-p)[:,2:],dp[:,:-1],dq[:,:-1],dp[:,1:]),2)
    y = np.stack((di[:,1:],lag,o[:,2:]),2)
    return a,y,err


def windows(data):
    return np.stack([data[:,t-20:t-6] for t in ORIGINS['rolling']],1).reshape(-1,14,data.shape[-1])


def counts(sample, market):
    """Loose envelope. Each variable may choose a different source, date and field."""
    within = (sample>=market.min(0)) & (sample<=market.max(0))
    out = {}
    for name, ids in JOINT.items():
        match = within[:,:,ids].all(2)
        out[name] = dict(current=int(match[:,0].sum()), previous=int(match[:,1].sum()),
                         opening=int(match[:,2].sum()), both=int(match[:,:2].all(1).sum()))
    return out


def orders(a, market):
    # Paired follows after examining the marginal overlaps. No cross-survey subtraction.
    u = a[:,0]-a[:,1]
    w = market[:,0]-market[:,1]
    return {k:dict(minimum=float(x.min()), median=float(np.median(x)), maximum=float(x.max()),
                   negative=int((x<0).sum()), inside=int(((x>=z.min())&(x<=z.max())).sum()))
            for k,x,z in zip(METRICS, u.T, w.T, strict=True)}


def cohort(all_values, fail, obs, ref, lag_field='lag'):
    def select(starts):
        return all_values.reshape(16,85,3,len(METRICS))[:,np.array(starts)-20].reshape(-1,3,len(METRICS))
    reports = {}
    for name,starts in ORIGINS.items():
        vals = select(starts)
        med = np.median(vals,axis=0)
        if name != 'rolling':
            np.testing.assert_allclose(med[:2][:,[2,5]],np.array(ref[name][lag_field])[:,[0,3]],atol=1.e-10,rtol=0.)
        reports[name] = dict(n=len(vals), flags=lm.flags(fail,starts), median=med.tolist(),
                             minimum=vals.min(0).tolist(), maximum=vals.max(0).tolist(),
                             counts=counts(vals,obs), order=orders(vals,obs))
    return reports


def sensitivity(a, y, real_a, real_y):
    rows = []
    for j in range(14):
        take = np.arange(14) != j
        u = scores(a[:,take], y[:,take])
        v = scores(real_a[:,take], real_y[:,take])
        h = counts(u,v)
        d = orders(u,v)['post']
        rows.append(dict(order_low=d['minimum'], order_negative=d['negative'],
                         order_upper=float((v[:,0,5]-v[:,1,5]).max()),
                         order_inside=d['inside'],month=PLAN['dates'][j], low_current=float(u[:,0,5].min()),
                         high_market=float(v[:,0,5].max()), matched=h['post']['both'],
                         aligned=h['post_joint']['both'], pre=h['pre']['both'],
                         close=h['close']['both']))
    return rows


def validate(rec):
    check_hashes(rec,FILES)
    ref = rg.validate(read(rg.OUT))
    lag = ref['observed']['lag']
    require(rec['common']==lag['common'], 'Calendar mask')
    require(rec['plan']==PLAN and list(rec['observed'])==LABELS and not rec['ready']
            and list(rec['groups'])==PLAN['groups'], 'Design')
    for key, v in rec['observed'].items():
        y = np.array(list(v['values'].values()))
        require(y.shape==(5 if key.startswith('SMM') else 3,6) and np.max(abs(y))<=1+1.e-11 and
                0<v['age_days'][0]<=v['age_days'][1] and len(v['dates'])==3 and all(0<=j<=14 for j in v['dates']),'Controls and dates')
        source,slot = key.split('/')
        require(v['dates'][0]==len(lag[slot]['late']), 'Late pages')
        sub=np.array(list(v['common_values'].values()))
        require(sub.shape==y.shape and np.max(abs(sub))<=1+1.e-11,'Common scores')
        np.testing.assert_allclose(sub[:2][:,[2,5]],np.array(lag[slot]['common_views'][source])[:,[0,3]],
                                   atol=1.e-10,rtol=0.)
        prior = ref['observed']['lag'][slot]['views'][source]
        np.testing.assert_allclose(y[:2][:,[2,5]], np.asarray(prior)[:,[0,3]], atol=1.e-10, rtol=0.)
    for key, group in rec['groups'].items():
        flags = np.zeros((16,120),bool)
        for j,bad in enumerate(ref['groups'][key]['failures']):
            flags[j,bad]=True
        require(group['opening_error']<1.e-11, 'Opening stock')
        for section,name in [(s,n) for s in (group,group['common']) for n in ORIGINS]:
            starts, obj = ORIGINS[name], section[name]
            require(obj['flags']==lm.flags(flags,starts) and obj['n']==16*len(starts), 'No filtering')
            lo,mid,hi = [np.array(obj[k]) for k in ['minimum','median','maximum']]
            require(lo.shape==mid.shape==hi.shape==(3,6) and (lo<=mid).all() and (mid<=hi).all()
                    and (np.abs([lo,hi])<=1+1.e-11).all(), 'Distributions')
            for order in obj['order'].values():
                require(-2<=order['minimum']<=order['median']<=order['maximum']<=2 and
                        0<=order['negative']<=obj['n'] and 0<=order['inside']<=obj['n'],
                        'Pair ordering')
            for item in obj['counts'].values():
                require(0<=item['both']<=min(item['current'],item['previous']) and
                        max(item.values())<=obj['n'] and item['opening']>=0, 'Window overlap')
    require([v['month'] for v in rec['sensitivity']]==PLAN['dates'], 'All omission positions')
    return rec


def run(base, root, out):
    private_directory(out)
    ref=rg.validate(read(rg.OUT))
    real_a,real_y,obs,ledger=collect(base,ref)
    real=scores(real_a,real_y)
    common=ref['observed']['lag']['common']
    keep=common['positions']
    matched=scores(real_a[:,keep],real_y[:,keep])
    groups, private, all_a, all_y = {}, [], [], []
    for key, source in lm.sources().items():
        rows,fail=lm.source_rows(root,key,source)
        a,y,err=historical(rows)
        x,stock=windows(a),windows(y)
        all_a.append(x)
        all_y.append(stock)
        v=scores(x,stock)
        restricted=cohort(scores(x[:,keep],stock[:,keep]),fail,matched,ref['groups'][key],'common_lag')
        groups[key] = dict(opening_error=err, common=restricted, **cohort(v,fail,real,ref['groups'][key]))
        for n, vals in enumerate(v):
            j,k = divmod(n,85)
            private.append(dict(group=key,path=j,start=k+20,failed=bool(fail[j,k+20:k+36].any()),
                                **{s+'_'+field:val for s,vector in zip(STOCK,vals,strict=True)
                                   for field,val in zip(METRICS,vector,strict=True)}))
    checks=sensitivity(np.concatenate(all_a),np.concatenate(all_y),real_a,real_y)
    result=dict(plan=PLAN,sha256_lf=fingerprints(FILES),observed=obs,groups=groups,common=common,
                sensitivity=checks,ready=False)
    finish(out,validate(result),{'observations.csv':ledger, 'windows.csv':private})


if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    for field in ('base','root','out'):
        cmd.add_argument('--'+field, type=Path, required=True)
    args=cmd.parse_args()
    run(args.base,args.root,args.out)
