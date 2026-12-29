"""V2 observation and portfolio checks. Preserve archived addresses in one pass."""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_v2_reference as ref, dispatch_v2_signal as signal, dispatch_v2_prints as prints,
               dispatch_v2_legs as legs, dispatch_v2_strip as strip)
from .record import ROOT,VERIFY,read,digest,require,fingerprints

REG = [ROOT/f'references/lc_evidence_dispatch_v2_{n}_20261229.json' for n in ('signal','strip')]
PUBLIC = [VERIFY/f.name for f in REG]
FILES = list(dict.fromkeys([*ref.FILES,ref.PUBLIC,*signal.FILES,*prints.FILES,*strip.FILES,*legs.FILES,
                            *REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_v2_checks.py']))
TOL,EPS,DAYS = ref.T,ref.ROUND,ref.DAYS
CASES = ('output','convex','subsets','unconditional','full')
N = {d:512 if d=='2026-03' else 64 for d in DAYS}
canonical = ref.canonical


def signature():
    a,b = map(read,REG)
    require((a['id'],b['id'])==(817,818) and EPS==a['identity']==signal.EPS and TOL==b['tolerance']==strip.TOL
            and sum(N.values())==a['targets']==b['targets']==1856 and len(DAYS)==22,'Registered V2 cases')
    ref.verify(read(ref.PUBLIC))
    return canonical(fingerprints(FILES))


def cells(q,w,box):
    flags = signal.test_cells(q,w,*box)
    require(set(flags)==set(CASES) and all(z.dtype==np.bool_ and z.shape==q.shape for z in flags.values()),
            'One classification per actual branch')
    for weak,strong in [('output','convex'),('convex','subsets'),('subsets','unconditional'),('subsets','full')]:
        require(not (flags[strong]&~flags[weak]).any(),'Nested outer bounds')
    return flags


def production(data,mask,expanded):
    groups = dict(all=DAYS,early=[d for d in DAYS if mask[d][0]],joint=[d for d in DAYS if mask[d][1]],
                  unchanged=[d for d in DAYS if d not in expanded])
    require(set(data)==set(DAYS)==set(mask) and all(not j or e for e,j in mask.values())
            and list(map(len,groups.values()))==[22,8,6,20],'No dates lost or moved')
    answer = {}
    for key,months in groups.items():
        report = dict(n=len(months),addresses=sum(N[d] for d in months))
        for k in CASES:
            flags = [data[d][k] for d in months]
            require(all(a.size==N[d] and a.shape[1]==8 and a.dtype==np.bool_
                        for d,a in zip(months,flags,strict=True)),'Every original realization')
            report[k] = dict(dates=sum(int(f.any()) for f in flags),
                             parents=sum(int(f.any(1).sum()) for f in flags),
                             hits=sum(int(f.sum()) for f in flags),
                             share=float(np.mean([f.mean() for f in flags])))
        answer[key] = report
    return answer


def robust(z):
    """Allow a one-tolerance error on every owner's normalized price comparison."""
    lo,hi = z['H']-TOL,z['H']+TOL
    for name in ('I','D'):
        half = np.abs(z['d1_'+name])+TOL
        lo = np.maximum(lo,z['far_'+name]-half)
        hi = np.minimum(hi,z['far_'+name]+half)
    return lo-hi


def owner_check(z):
    flags = {k:z[k].astype(bool) for k in strip.FLAGS}
    flags['separated'] = robust(z)>0.
    require(set(z)==set(strip.FIELDS) and np.isfinite(np.stack(list(z.values()))).all()
            and all(np.isin(z[k],[0.,1.]).all() for k in strip.FLAGS)
            and not flags['out_F'].any()
            and not ((flags['separated']|flags['same_out'])&~flags['any_out']).any(),
            'Held financial price and two industrial owners')
    for i,s in (('I',-1.),('D',1.)):
        require(np.array_equal(flags['out_'+i],z['kkt_'+i]>TOL)
                and np.array_equal(flags['same_out_'+i],z['same_'+i]>TOL)
                and not (flags['same_out_'+i]&~flags['out_'+i]).any()
                and np.allclose(z['same_'+i],s*(z['d2_'+i]-z['d1_'+i]),rtol=0.,atol=EPS),
                'Same direction is one feasible corner')
    return flags


def quote(x,y):
    require(x.shape==y.shape and x.ndim==1 and len(x)>=2 and np.isfinite([x,y]).all(),
            'Common dated log cross-contract quotes')
    diff = (x-y)**2-y*y
    np.testing.assert_allclose(diff,x*(x-2.*y),atol=EPS,rtol=0.)
    leave = (diff.sum()-diff)/(len(x)-1.)
    return dict(n=len(x),slope=float(x.mean()),observed=float(y.mean()),mae=float(abs(x-y).mean()),
                mae_zero=float(abs(y).mean()),mse=float(((x-y)**2).mean()),mse_zero=float((y*y).mean()),
                mse_change=float(diff.mean()),leave_one=[float(leave.min()),float(leave.max())],
                wins=int((diff < -EPS).sum()),ties=int((abs(diff)<=EPS).sum()),
                sign=int(((x>EPS)&(y>EPS)|(x< -EPS)&(y< -EPS)).sum()))


def portfolio(records,market):
    require(set(records)==set(market)==set(DAYS) and all(z['F'].shape==(N[d],) for d,z in records.items()),
            'Common complete history')
    checks = {d:owner_check(z) for d,z in records.items()}
    counts = {}
    for k in (*strip.FLAGS,'separated'):
        arrays = [checks[d][k] for d in DAYS]
        counts[k] = dict(addresses=sum(int(a.sum()) for a in arrays),dates=sum(int(a.any()) for a in arrays),
                         every=sum(int(a.all()) for a in arrays),share=float(np.mean([a.mean() for a in arrays])))
    peaks = {k:max(float(z[k].max()) for z in records.values()) for k in
             ('near_error','fold_error','vertex_error','vertex_I','vertex_D','kkt_I','kkt_D','same_I','same_D')}
    margin = min(float(z['collateral_slack'].min()) for z in records.values())
    target = np.array([records[d]['log_strip'].mean() for d in DAYS])
    inside = np.array([market[d]['bracket'] for d in DAYS],dtype=bool)
    require(inside.sum()==12 and margin>0.,'Archived dates and slack')
    results = {}
    for mark in ('close','settle'):
        y = np.array([market[d][mark] for d in DAYS])
        results[mark] = dict(all=quote(target,y),bracket=quote(target[inside],y[inside]))
    return dict(flags=counts,peak=peaks,collateral_min=margin,quote=results)


def extract(study,lab,edition):
    base = ref.book(lab,edition)
    require(canonical([base[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Full #816 replay')
    seq = ref.signed.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',edition,0,1)
    pieces = {}
    for d,k,j,t,(x,v),seal,_,key in seq:
        require((d,k) not in pieces and base[d,k]['inputs']['seal']==canonical(seal)
                and base[d,k]['checks'][0]['sign']==key['sign'],'Exact full-tree parent')
        old = t.s
        try:
            t.s = x[0][0].copy()
            with ref.control.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
                q,w = signal.extract(t,x,v,j)
                prices = strip.extract(t,x,v,j)
                require(q.shape==w.shape==(8**(j-1),8) and prices['F'].size==q.size,
                        'Same parent children and target handles')
                pieces[d,k] = dict(q=q,w=w,**prices)
        finally:
            t.s = old
    require(tuple(pieces)==ref.PAIRS,'Every archived D target')
    return {d:{name:np.concatenate([pieces[d,k][name] for k in range(8)])
               for name in ('q','w',*strip.FIELDS)} for d in DAYS}


def compute(lab,edition):
    study = lab.parent.parent
    tag = signature()
    home = ref.private(lab)/'observation'
    home.mkdir(parents=True,exist_ok=True)
    boxes,masks,proof1 = prints.load(study,lab,edition)
    market,proof2 = legs.load(study,lab,edition)
    raw = extract(study,lab,edition)
    flags = {d:cells(z['q'],z['w'],boxes[d]) for d,z in raw.items()}
    portfolio_data = {d:{k:z[k] for k in strip.FIELDS} for d,z in raw.items()}
    outcomes = [production(flags,masks,proof1['scope']['expanded_target']),portfolio(portfolio_data,market)]
    payload = {f'{d}_{k}':v for d in DAYS for k,v in {**raw[d],**flags[d]}.items()}
    panel = home/f'addresses{edition}.npz'
    if not panel.exists():
        with panel.open('xb') as f:
            np.savez(f,**payload)
    with np.load(panel,allow_pickle=False) as archive:
        require(archive.files==list(payload) and all(np.array_equal(archive[k],u) for k,u in payload.items()),
                'Same complete calendar arrays')
    targets = {d:dict(box=boxes[d],visible=masks[d],quotes=market[d]) for d in DAYS}
    file = home/f'targets{edition}.json'
    ref.seal(file,targets)
    require(tag==signature(),'Stable observation tests')
    commons = [dict(id=817+i,code=tag,inputs=proof,addresses=digest(panel),observations=digest(file),
                    result=outcomes[i]) for i,proof in enumerate((proof1,proof2))]
    ref.seal(home/f'archive{edition}.json',commons)
    if edition=='B':
        require(commons==read(home/'archiveA.json'),'Independent archives, identical classifications')
    return commons


def verify(commons):
    a,b = commons
    require((a['id'],b['id'])==(817,818) and a['code']==b['code']==signature()
            and all(a[k]==b[k] and len(bytes.fromhex(a[k]))==32 for k in ('addresses','observations')),
            'Versioned full D comparison')
    for name,n in zip(('all','early','joint','unchanged'),(22,8,6,20),strict=True):
        s = a['result'][name]
        require(s['n']==n and s['addresses']%8==0 and 64*n<=s['addresses']<=1856
                and all(0<=s[k]['dates']<=min(n,s[k]['parents']) and
                        s[k]['parents']<=s[k]['hits']<=s['addresses'] and 0<=s[k]['share']<=1.
                        for k in CASES),'Complete observation groups')
        for key in ('dates','parents','hits','share'):
            require(s['output'][key]>=s['convex'][key]>=s['subsets'][key]
                    >=max(s['full'][key],s['unconditional'][key]),'Information group ordering')
    z = b['result']
    f = z['flags']
    require(a['result']['all']['addresses']==1856 and z['collateral_min']>0
            and all(0<=z['peak'][k]<=TOL for k in ('near_error','fold_error','vertex_error'))
            and all(0<=r['every']<=r['dates']<=min(22,r['addresses']) and r['addresses']<=1856
                    and 0<=r['share']<=1. for r in f.values()) and f['out_F']['addresses']==0,
            'Original pricing, owners and signs')
    for k in ('dates','addresses','share'):
        require(f['any_out'][k]>=max(f[v][k] for v in ('out_I','out_D','same_out','separated')),
                'Union of both industrial KKT checks')
    for pair in z['quote'].values():
        for k,n in (('all',22),('bracket',12)):
            r = pair[k]
            require(r['n']==n and abs(r['mse']-r['mse_zero']-r['mse_change'])<=EPS
                    and r['leave_one'][0]-EPS<=r['mse_change']<=r['leave_one'][1]+EPS,
                    'Date coverage and squared error')
    return [a['result']['all'][k]['dates'] for k in CASES],f['any_out'],f['separated']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda v:Path(v).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),
            'Reopen two editions before release')
    data = compute(a.lab,a.edition) if a.lab else list(map(read,PUBLIC))
    print(verify(data))
    if a.publish:
        for out,item in zip(PUBLIC,data,strict=True):
            ref.seal(out,item)
