"""#780. Nonlinear information audit at the three prespecified openings."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_quote_open as case
from .record import ROOT, read, write_json, digest, fingerprints, require


FILES = list(dict.fromkeys([*case.FILES, Path(__file__).resolve()]))
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_quote_open_20261229.json'
DAYS = case.DAYS
canonical = case.canonical
metrics = case.metrics
save = case.direct.retained


def screening(y,old,new,tangent):
    require(y.shape==(3,4) and old.shape==new.shape==tangent.shape==(3,5)
            and np.isfinite(y).all() and np.isfinite([old,new,tangent]).all(),'Same three logged controls')
    direction = np.sign(old[:,:4])!=np.sign(new[:,:4])
    material = abs(new[:,:4]-old[:,:4])>=.01
    first = np.sign(old[:,:4])!=np.sign(tangent[:,:4])
    large = abs(tangent[:,:4]-old[:,:4])>=.01
    error = new-tangent
    return dict(changed_sign=direction.sum(0).tolist(),large=material.sum(0).tolist(),
                difference=bool(np.any(direction|material)),
                tangent_disagreements=int((direction!=first).sum()+(large!=material).sum()),
                tangent_max_abs=abs(error).max(0).tolist(),
                average_change=(new-old).mean(0).tolist(),
                output_hits=[int((np.sign(a[:,1])==np.sign(y[:,1])).sum()) for a in (old,new,tangent)])


def read_all(path,code,proposals):
    book = {}
    for d in DAYS:
        for k in range(8):
            p = path/d/f'pair{k}'
            approval = read(p/'verify.json')
            entry = read(p/'registration.json')
            info = entry['origin']
            require(approval['input']==entry and entry['source']==code and
                    approval['trial']==digest(p/'trial.json') and entry['delta']==proposals[d][1] and
                    (info['day'],info['pair'],info['arm'],info['rule'])==(d,k,'both','i1_near'),
                    'Signed A solve, proposed information set and B replay')
            trial = read(p/'trial.json')
            tests = approval['checks']
            if 'sha' in trial:
                require(trial['sha']==digest(p/'tree.npz'),'Unchanged final controls')
            ok = trial['numerical'] and len(tests)==2 and all(t['passed'] and t['branches']==9360
                          and t['limit']<=1.e-8 for t in tests)
            require(ok==approval['passed'] and (not ok or
                    [r['sign'] for r in tests]==[2*k+1,2*k]),'All collateral signs and no partial credit')
            book[d,k] = (entry,trial,approval,digest(p/'verify.json'))
    return book


def compare(lab,edition,receipts,proposals,candidate):
    path = lab/'quote780'
    study = lab.parent.parent
    ordered = case.direct.pilot.inputs.stream(study/'交付与存量_20261226',
                       study/'交付与货权_20261227',edition,0,1)
    arms = {}
    for d,k,j,t,(x,v),seal,_,key in ordered:
        if d not in DAYS:
            continue
        entry,trial,_,_ = receipts[d,k]
        require(seal==entry['origin'] and j==entry['layer'] and (d,k) not in arms,'D pair alignment')
        X,V = case.original.load(path/d/f'pair{k}'/'tree.npz',trial['sha'])
        temp = t.s
        try:
            with case.original.model.installed(t,'both'):
                t.s = x[0][0].copy()
                controls = metrics.fields(t,x,v,j)
                t.s,updated = case.revised(t,x,key,proposals[d])
                require(np.array_equal(t.s,X[0][0]) and updated['delta']==entry['delta'],
                        'Exactly one intervention')
                actual = metrics.fields(t,X,V,j)
                metrics.same(actual[:,[0,1,2,3,5]],trial['result']['target'],'Same direct trial metrics')
                arms[d,k] = controls,actual
        finally:
            t.s = temp
    require(set(arms)==set(receipts),'All pairs')
    old,new = [[np.concatenate([arms[d,k][b] for k in range(8)]) for d in DAYS] for b in range(2)]
    src = metrics.forecast.load(study,edition)
    y = np.array([src['actual'][src['dates'].index(d)] for d in DAYS])
    details = {}
    for d,i,Y,O,N in zip(DAYS,range(3),y,old,new,strict=True):
        s = src['dates'].index(d)
        metrics.same(O[:,:4],src['branches'][s],'Original market addresses')
        metrics.same(O[:,5],src['branch_plan'][s],'Original branch plan')
        for v in O,N:
            metrics.same(v[:,5]+v[:,6],v[:,1],'Plan plus execution')
        candidate[f'old{i}'],candidate[f'new{i}'] = O,N
        details[d] = dict(old=metrics._point(O,Y),quote=metrics._point(N,Y),
                          observed=Y.tolist(),plan=float(src['plan'][s]))
    mean,exact = [np.array([x.mean(0) for x in rows]) for rows in (old,new)]
    with np.load(lab/'effect779'/f'panel{edition}.npz',allow_pickle=False) as a:
        indices = [case.effect.DAYS.index(d) for d in DAYS]
        tangent = a['quote'][indices]
        five = [0,1,2,3,5]
        metrics.same(a['D'][indices],mean[:,five],'Original tangent reference')
        metrics.same(a['truth'][indices],y,'Original tangent outcome')
    summary = screening(y,mean[:,five],exact[:,five],tangent)
    for name,X in (('old',mean),('quote',exact)):
        scores = [v[name] for v in details.values()]
        summary[name] = dict(joint=sum(r['joint_sign'] for r in scores),
                             close=sum(r['joint_close'] for r in scores),
                             direction=(np.sign(X[:,:4])==np.sign(y)).sum(0).tolist(),
                             rmse=np.sqrt(((X[:,:4]-y)**2).mean(0)).tolist(),
                             energy=float(np.mean([r['energy'] for r in scores])),
                             plan_execution_premium=X[:,[5,6,4]].mean(0).tolist())
    details['tangent'] = tangent.tolist()
    details['fields'] = list(metrics.FIELDS)
    return summary,details


def verify(body):
    require(body['id']==780 and body['source']==canonical(fingerprints(FILES))
            and 0<=body['accepted']<=body['pairs']==24 and len(bytes.fromhex(body['archive']))==32,
            'Signed private checks and complete dates')
    if body['accepted']<24:
        require(body['summary'] is None,'No incomplete group evaluation')
    else:
        m = body['summary']
        require(body['edges']==449280 and body['limit']<=1.e-8 and
                m['difference']==(sum(m['changed_sign']+m['large'])>0) and
                m['output_hits'][:2]==[m[k]['direction'][1] for k in ('old','quote')],
                'Materiality on the original whole pilot only')
        for k in ('old','quote'):
            q = m[k]
            require(0<=q['close']<=q['joint']<=min(q['direction']) and max(q['direction'])<=3
                    and len(q['direction'])==len(q['rmse'])==4 and
                    np.isfinite(q['rmse']+[q['energy']]).all(),'Matched pilot scores')
    return dict(pairs=body['accepted'],limit=body['limit'],changed=body['summary'] and body['summary']['difference'])


def run(lab,edition,publish):
    source = canonical(fingerprints(FILES))
    path = lab/'quote780'
    require(path.resolve()==path and not path.is_relative_to(ROOT) and
            (not publish or edition=='B'),'Only private scores from signed inputs')
    proposals = case.inputs(lab,edition)
    book = read_all(path,case.signature(),proposals)
    valid = [r for r in book.values() if r[2]['passed']]
    out = dict(id=780,source=source,pairs=len(book),accepted=len(valid),
               edges=sum(v['branches'] for r in valid for v in r[2]['checks']),
               limit=max((v['limit'] for r in valid for v in r[2]['checks']),default=None),
               switches=sum(bool(r[1]['result']['faces']) for r in valid),summary=None)
    details = {d+'.'+str(k):r[-1] for (d,k),r in book.items()}
    if len(valid)==24:
        cells = {}
        out['summary'],details['comparison'] = compare(lab,edition,book,proposals,cells)
        p = path/f'measures{edition}.npz'
        if not p.exists():
            with p.open('xb') as f:
                np.savez(f,**cells)
        with np.load(p,allow_pickle=False) as a:
            require(set(a.files)==set(cells) and all(np.array_equal(v,a[k]) for k,v in cells.items()),
                    'Original and new outcomes unchanged')
        details['addresses'] = digest(p)
    file = path/f'details{edition}.json'
    save(file,details)
    out['archive'] = digest(file)
    print(verify(out))
    save(path/f'summary{edition}.json',out)
    if edition=='B':
        require(read(path/'summaryA.json')==out and digest(path/'detailsA.json')==out['archive'],
                'Both editions agree exactly')
    if publish:
        save(PUBLIC,out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    if args.lab is None:
        require(not args.edition and not args.publish,'Portable checks')
        print(verify(read(PUBLIC)))
    else:
        run(**vars(args))
