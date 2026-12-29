"""#803. Validate the entire signed pilot before any market comparison."""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_pool_trial as fit, dispatch_pool_metrics as score,
               dispatch_buffer_metrics as fields)
from .record import ROOT,read,digest,require,fingerprints


FILES = list(dict.fromkeys([*fit.FILES,*score.FILES,*fields.FILES,Path(__file__).resolve()]))
PUBLIC = ROOT/'docs/validation'/fit.pre.REG.name
DAYS = fit.DAYS
BASE = tuple(fields.FIELDS)
ADDED = ('opening_output','spot_level','futures','Espot','basis_level','appreciation','reserve',
         'prior_reserve','old_order','plan_level','raw_output','raw_stock','raw_gate',
         'raw_flex','raw_picked','raw_order','raw_free','raw_reserve','raw_held','raw_plan',
         'receipt_share','marginal_f','marginal_L','cons_D','U','charge','price_f')
COLS = BASE+ADDED
C = {k:i for i,k in enumerate(COLS)}
store = fit.old.store
canonical = fit.canonical
T = fit.T


def validate_set(book):
    n = len(DAYS)*8
    keys = [(d,k) for d in DAYS for k in range(8)]
    require(set(keys)==set(book) and len(book)==n,'No dropped month or branch')
    accepted = 0
    signed = 0
    edges = 0
    worst = 0.
    for addr in keys:
        a = book[addr]
        require((a['input']['date'],a['input']['pair'])==addr,'Signed address')
        if a['passed']:
            signed += len(a['checks'])
            require(a['achieved']==1. and len(a['checks'])==2 and
                    a['checks'][0]['sign']==1+a['checks'][1]['sign'],'Both signed roots')
            for row in a['checks']:
                require(row['passed'] and row['limit']<=T and row['branches']==9360 and
                        not row['failed'] and not row['bad'] and min(row['minima'].values())>0.
                        and max(row['maxima'].values())<=T,'Positive audited solution')
                worst = max(worst,row['limit'],max(row['maxima'].values()))
                edges += row['branches']
            accepted += 1
    return dict(pairs=n,accepted=accepted,signed=signed,edges=edges,peak=worst)


def ledger(home,stamp):
    receipts,proofs = {},{}
    for d in DAYS:
        for k in range(8):
            out = fit.path_for(home,d,k)
            file = out/'verify.json'
            a = read(file)
            info = a['input']
            require(all(info[h]==v for h,v in stamp.items()) and a['solve']==digest(out/'solve.json'),
                    'Frozen trial and ledger')
            sol,point = fit.load(out,info,a['passed'])
            require(sol['achieved']==a['achieved'],'Same technology end')
            if a['achieved']==1.:
                require(point[1]==a['policy'],'Attempted complete candidate')
            receipts[d,k] = a
            proofs[f'{d}_{k}'] = dict(policy=a.get('policy'),review=digest(file),
                        control=info['control'],levels=len(sol['levels']),achieved=sol['achieved'],
                        passed=a['passed'])
    return receipts,proofs,validate_set(receipts)


def details(t,X,V,j):
    out = fields.fields(t,X,V,j)
    a,b,c = [t.allocation(X[k],V[k]) for k in (j-1,j,j+1)]
    q0 = np.repeat(a['q'],8)
    q = b['q']
    f = b['forward']
    p = b['spot']
    value = c['spot'].reshape(-1,8)@t.prob
    premium = value-f
    locked = b['client']+b['earmarked']
    old = np.repeat(a['client']+a['earmarked'],8)
    prev = np.repeat(a['c'],8)
    plan = np.repeat(a['planned'],8)
    gate = b['gate_out']
    if hasattr(t,'alpha'):
        mf,ml = b['pool_marginal_f'],b['pool_marginal_l']
    else:
        mf,ml = b['flex_price'],t.m.p.alpha_c*b['pb']*b['yb']/b['picked']
    rec = np.column_stack((q0,p,f,value,f-p,value-p,locked/q0,old/q0,prev/q0,plan/q0,
                         q,b['plant_stock'],gate,b['ds'],b['picked'],b['c'],b['inv'],locked,b['held'],
                         plan,b['ds']/gate,mf,ml,b['consumption'][:,2],b['U'],b['charge'],b['flex_price']))
    y = np.column_stack((out,rec))
    require(y.shape==(len(out),len(COLS)) and np.isfinite(y).all() and
            np.min(np.column_stack((b['ds'],b['picked'],gate,ml,mf)))>0.,'Full interior comparison')
    fields.same(y[:,C['free']]+y[:,C['held']]+y[:,C['reserve']],y[:,C['plant_stock']],
                'Do not reassign paid material or toll processing')
    fields.same(y[:,C['prev_free']]+y[:,C['prior_held']]+y[:,C['prior_reserve']],
                y[:,C['prev_plant_stock']],'All opening stocks in the same unit')
    fields.same(y[:,C['plan']]+y[:,C['execution']],y[:,1],'Two production margins')
    fields.same(y[:,C['premium']],premium,'Risk compensation in model levels')
    fields.same(value-p-premium,f-p,'Quoted carry and its two parts')
    return y


def extract(lab,edition,home,receipts):
    data = fields.forecast.load(lab.parent.parent,edition)
    pieces = {}
    study = lab.parent.parent
    source = fit.pre.base.inputs.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',edition,0,1)
    for d,k,j,core,(x,v),seal,_,key in source:
        if d not in DAYS:
            continue
        entry = receipts[d,k]
        info = entry['input']
        require((d,k) not in pieces and info['control']==canonical(seal)
                and j==info['layer']==key['layer'] and
                [r['sign'] for r in entry['checks']]==[key['sign'],key['sign']-1],
                'One paired opening with its signed original layer')
        _,selected = fit.load(fit.path_for(home,d,k),info,True)
        X,V = fit.read_policy(*selected)
        state = core.s
        try:
            core.s = x[0][0].copy()
            with fit.pre.base.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
                with fit.model.installed(core,1.) as t:
                    fields.same(x[0],X[0],'No replacement opening')
                    pieces[d,k] = details(core,x,v,j),details(t,X,V,j)
        finally:
            core.s = state
    require(set(pieces)==set(receipts),'Complete private panel')
    a,b = [[np.vstack([pieces[d,k][arm] for k in range(8)]) for d in DAYS] for arm in range(2)]
    y,raw = [],{}
    for m,d in enumerate(DAYS):
        idx = data['dates'].index(d)
        y.append(data['actual'][idx])
        fields.same(a[m][:,:4],data['branches'][idx],'Reproduce every original #733 branch')
        fields.same(a[m][:,C['plan']],data['branch_plan'][idx],'D announcements not substituted')
        raw[f'old{m}'],raw[f'new{m}'] = a[m],b[m]
    result = score.compare(np.asarray(y),[x[:,:4] for x in a],[x[:,:4] for x in b])
    path = home/f'pair_values{edition}.npz'
    if not path.exists():
        with path.open('xb') as f:
            np.savez(f,**raw)
    with np.load(path,allow_pickle=False) as saved:
        require(tuple(saved.files)==tuple(raw) and all(np.array_equal(saved[k],v) for k,v in raw.items()),
                'No omitted or revised fields')
    gap = {}
    for k in ADDED+('premium','execution','plan','plant_change','held','free','gate','picked','flex','orders'):
        gap[k] = [float(np.mean(v[:,C[k]]-u[:,C[k]])) for u,v in zip(a,b,strict=True)]
    summary = dict(summary=result['summary'],change=result['change'],gates=result['gates'],
                   retained=sum(map(len,a)),effect={k:float(np.mean(v)) for k,v in gap.items()})
    brief = dict(scores=result,fields=list(COLS),paired=gap,seal=data['sha256'],values=digest(path))
    return brief,summary


def compute(lab,edition):
    code = canonical(fingerprints(FILES))
    home,stamp = fit.ready(lab)
    require(len(COLS)==len(C) and score.DAYS==DAYS and score.MARKET==fields.forecast.MARKET,
            'Exact measurement design')
    entries,ledger_body,sample = ledger(home,stamp)
    summary = dict(id=803,source=code,coverage=sample,
                level_count=sum(x['levels'] for x in ledger_body.values()),score=None,eligible=False)
    body = dict(ledger=ledger_body,detail=None)
    if sample['accepted']==sample['pairs']:
        body['detail'],summary['score'] = extract(lab,edition,home,entries)
        summary['eligible'] = summary['score']['gates']['score_go_forward']
    frozen = fit.plain(body)
    file = home/f'comparison{edition}.json'
    store(file,frozen)
    if edition=='B':
        require(read(home/'comparisonA.json')==frozen,'Independent data and forecast replication')
    summary['private'] = digest(file)
    require(code==canonical(fingerprints(FILES)),'Fixed market data mapping')
    return fit.plain(summary)


def verify(r):
    require(r['id']==803 and r['source']==canonical(fingerprints(FILES)) and len(bytes.fromhex(r['private']))==32,
            'Stable public score and ledger')
    c = r['coverage']
    n = c['accepted']
    require(c['pairs']==40 and 0<=n<=40 and 40<=r['level_count']<=40*fit.LEVELS
            and c['signed']==2*n and c['edges']==2*n*9360 and 0.<=c['peak']<=T,'Every assigned tree')
    if n<40:
        require(r['score'] is None and not r['eligible'],'No scoring incomplete trials')
    else:
        q = r['score']
        require(q['retained']==768 and set(q['summary'])=={'d','pool'},'All evaluation addresses')
        for k in ('d','pool'):
            a = q['summary'][k]
            require(len(a['mae'])==len(a['direction'])==4 and a['energy']>=0. and
                    all(0<=a['joint_close']<=a['joint_sign']<=v<=5 for v in a['direction']),
                    'Feasible scores')
        v = q['gates']
        require(len(v)==9 and r['eligible']==v['score_go_forward']==all(x for k,x in v.items()
                if k!='score_go_forward'),'Intersection of all prespecified requirements')
        for key in ('energy','mae'):
            fields.same(q['change'][key],np.subtract(q['summary']['pool'][key],q['summary']['d'][key]),
                        'Monthly change in loss')
        z = q['effect']
        fields.same(z['appreciation']-z['premium'],z['basis_level'],'Model repricing decomposition')
        fields.same(z['raw_gate'],z['raw_flex']+z['raw_picked'],'Physical dispatch')
        fields.same(z['raw_stock'],z['raw_free']+z['raw_held']+z['raw_reserve'],'One stock bridge')
    return c,r['eligible']


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require((args.lab is None)==(args.edition is None) and (not args.publish or args.edition=='B'),
            'Paired private verification before public release')
    result = compute(args.lab,args.edition) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        store(PUBLIC,result)
