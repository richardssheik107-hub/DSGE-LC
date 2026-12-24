"""Measure G6 target adjustment vs storage on frozen paths. No repricing or estimation."""
import argparse
from pathlib import Path
import numpy as np

from . import long_market as lm, feed_audit as fa
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require)

SRC = ROOT/'references/lc_evidence_storage_scale_20261224.json'
OUT = VERIFY/'lc_evidence_storage_scale_20261224.json'
FILES = list(dict.fromkeys([*lm.FILES, lm.OUT, Path(fa.__file__), SRC, Path(__file__).resolve()]))
PLAN = dict(first=20, split=60, last=119, groups=['paired', 'fresh', 'additional'],
            paths=16, review=[20, 59, 60, 119], quantiles=[0., .5, .95, 1.],
            scope="No clipping. All 48 paths from the same opening, including failures. "
                  "Current marginal amounts only, no structural counterfactual.")


def coefficients(m):
    return dict(P=m.c0.spot, Q=m.c0.q, I=m.c0.inventory, factor=m.factor,
                linear=m.p.storage_linear, quadratic=m.p.storage_quadratic)


def ledger(c, prior, inv, spot, q):
    """Units of final good. The target is last month's stock before physical survival."""
    prior, inv, spot, q = np.broadcast_arrays(prior, inv, spot, q)
    require(all(np.isfinite(a).all() and np.min(a)>0 for a in (prior, inv, spot, q)), "Levels")
    rate = c['factor']*c['P']/c['Q']
    change = inv-prior
    A = rate*change
    H = c['linear']+c['quadratic']*inv
    phi = .5*A*change
    G = c['linear']*inv+.5*c['quadratic']*inv**2
    # Average per adjusted unit is defined by its continuous extension at zero.
    return dict(change=change, A=A, H=H, phi=phi, G=G, target_move=abs(change)/c['Q'],
                marginal=abs(A)/spot, average=abs(A)/spot/2., carry=H/spot,
                adjustment_per_output=phi/(spot*q), storage_per_output=G/(spot*q))


def summary(rec, failed, price):
    require(len(failed)==len(rec['A']) and len(failed)>0, "Complete slice")
    def q(v):
        return np.quantile(v, PLAN['quantiles']).tolist()
    return dict(n=len(failed), bad=int(failed.sum()), positive=int((rec['A']>0).sum()),
                negative=int((rec['A']<0).sum()), movement=q(rec['target_move']),
                marginal=q(rec['marginal']), average=q(rec['average']), carry=q(rec['carry']),
                adjustment_per_output=q(rec['adjustment_per_output']),
                storage_per_output=q(rec['storage_per_output']),
                marginal_gt_handling=int((rec['marginal']>price['entry']/price['spot']).sum()),
                average_gt_handling=int((rec['average']>price['entry']/price['spot']).sum()),
                carry_gt_rent=int((rec['carry']>price['daily']*price['days']/price['spot']).sum()),
                total_cost_ratio=float(rec['phi'].sum()/rec['G'].sum()))


def anchor(c, price):
    g = (c['linear']+c['quadratic']*c['I'])/c['P']
    unit = price['spot']
    rental = price['daily']*price['days']/unit
    return dict(carry=g, carry_ratio=g/rental, comparable_per_unit=g*unit,
                linear_alone=c['linear']/c['P'], equivalent_days=g*unit/price['daily'],
                marginal_entry_threshold=price['entry']/(unit*c['factor']),
                average_entry_threshold=2*price['entry']/(unit*c['factor']))


def validate(record):
    check_hashes(record, FILES)
    price = read(SRC)['case']
    checked = lm.validate(read(lm.OUT))
    require(record['plan']==PLAN and record['price']==price and not record['estimated'], 'Scope')
    co = record['model']
    require((co['factor'],co['linear'],co['quadratic'])==(4.,.02,.05)
            and record['anchor']==anchor(co,price), 'Current model')
    require(list(record['groups'])==PLAN['groups'] and set(record['local_sha256'])=={'charges.csv'},
            'Archive')
    for key, rows in record['groups'].items():
        require(rows['failures']==checked['groups'][key]['failures']
                and 0<=rows['check']<1.e-10, 'Original paths')
    for key, rows in [*record['groups'].items(), ('pool',record['pool'])]:
        for k, n in [('early',640),('late',960)]:
            r = rows[k]
            fails = (sum(len(x) for x in rows['failures']) if key!='pool' else 12)
            require(r['n']==n*(3 if key=='pool' else 1) and r['bad']==(0 if k=='early' else fails)
                    and 0<=r['average_gt_handling']<=r['marginal_gt_handling']<=r['n']
                    and 0<=r['carry_gt_rent']<=r['n']
                    and 0<=r['positive']+r['negative']<=r['n'], 'Counts')
            for name in ('movement','marginal','average','carry','adjustment_per_output',
                         'storage_per_output'):
                v = r[name]
                require(len(v)==4 and sorted(v)==v and v[0]>=0 and np.isfinite(v).all(), 'Quantiles')
            np.testing.assert_allclose(2*np.array(r['average']), r['marginal'], rtol=1.e-12)
    for k in ('early','late'):
        for field in ('n','bad','positive','negative','average_gt_handling','marginal_gt_handling',
                      'carry_gt_rent'):
            require(sum(g[k][field] for g in record['groups'].values())==record['pool'][k][field],
                    'Pool')
    return record


def run(base, root, ref, out):
    src=read(SRC)
    require(digest(ref)==src['sha256'], 'Source PDF')
    private_directory(out)
    sources=lm.sources()
    price=src['case']
    m,f=lm.lr.cn.c.load(base/'夜间推进_20261223',lm.mj.main.ROLES['reference'])
    policy=lm.lr.probe.load(m,f,root/'远期拓展A')
    fit=read(root/'宽域A/fit.json')
    require(fit['terminal']==digest(root/'远期拓展A/fit.json') and
            digest(root/'宽域A/fit.json')==sources['paired']['fit'], 'Frozen continuation')
    co=coefficients(m)
    rec=dict(plan=PLAN, model=co, anchor=anchor(co,price), price=price, sha256_lf=fingerprints(FILES),
             estimated=False, groups={}, pool={})
    rows=[]
    pools={'early': [], 'late': []}
    for key in PLAN['groups']:
        data, bad=lm.source_rows(root,key,sources[key])
        x=np.array([r['x'] for r in data])
        levels={k:np.array([r['current'][k] for r in data]) for k in ('inv','spot','q')}
        errors=[np.max(abs(x[16:,18]-levels['inv'][:-16]))]
        cost=ledger(co,x[:,18],**levels)
        for t in PLAN['review']:
            j=slice((t-20)*16,(t-19)*16)
            v=policy(x[j])
            for k in levels:
                errors.append(np.max(abs(v[k]-levels[k][j])))
            for k, col in [('adjust_deriv','A'),('adjustment','phi'),('storage','G')]:
                errors.append(np.max(abs(v[k]-cost[col][j])))
        failed=bad[:,20:].T.ravel()
        group=rec['groups'][key]=dict(check=float(max(errors)),
                                      failures=[np.flatnonzero(b).tolist() for b in bad])
        for i, err in enumerate(failed):
            rows.append(dict(group=key, t=i//16+20, path=i%16, failed=int(err), prior=x[i,18],
                             **{k:v[i] for k,v in {**levels,**cost}.items()}))
        for label, j in [('early',slice(0,640)),('late',slice(640,1600))]:
            sample={k:v[j] for k,v in cost.items()}
            group[label]=summary(sample,failed[j],price)
            pools[label].append((sample,failed[j]))
        print(key,group['check'],group['early']['marginal'],flush=True)
    for label, data in pools.items():
        pooled={k:np.concatenate([s[k] for s,_ in data]) for k in data[0][0]}
        rec['pool'][label]=summary(pooled,np.concatenate([y for _,y in data]),price)
    validate(finish(out,rec,{'charges.csv':rows}))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ['base','root','ref','out']:
        ap.add_argument('--'+arg, type=Path, required=True)
    args=ap.parse_args()
    run(args.base,args.root,args.ref,args.out)
