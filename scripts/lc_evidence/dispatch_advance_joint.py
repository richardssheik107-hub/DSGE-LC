"""#665. Anticipated versus unanticipated rights on the same 1,856 addresses."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_advance_release as release, dispatch_advance_ledger as ledger,
               dispatch_advance_compare as compare, dispatch_advance_stock as stock,
               dispatch_capacity_release as capacity)
from .record import ROOT, read, require, write_json, fingerprints, private_directory, digest

REG=ROOT/'references/lc_evidence_dispatch_advance_joint_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_advance_joint_20261228.json'
FILES=list(dict.fromkeys([*release.FILES,release.PUBLIC,*compare.FILES,*ledger.FILES,*stock.FILES,
                          *capacity.FILES,REG,Path(__file__).resolve()]))
joint=capacity.joint
trace=joint.trace
KEYS=compare.KEYS
EXTRA=compare.EXTRA
NAMES=KEYS+EXTRA
DAYS=release.DAYS
hash_object=release.source.hash_object
EPS=trace.EPS


def signature():
    return hash_object(fingerprints(FILES))


def complete(module,root):
    ref=read(module.PUBLIC)
    module.verify(ref)
    rows=module.review(root)
    require(release.tally(rows)==ref['summary'] and ref['summary']['passed']==176,
            'No partial panel or replacement of cases')
    return rows


def impact(changes):
    """Model-only contrasts, using the benchmark parent for all levels."""
    require(len(changes)==22 and all(x.shape in ((64,len(KEYS)),(512,len(KEYS))) and np.isfinite(x).all()
                                    for x in changes),'One response per address')
    out=joint.impact([x[:,:len(joint.KEYS)] for x in changes])
    for name,a,b in (('all',0,8),('low',0,4),('high',4,8)):
        mean=np.stack([x.reshape(-1,8,len(KEYS))[:,a:b].mean((0,1)) for x in changes])
        for k,y in (('mean',mean.mean(0)),('positive',(mean>EPS).sum(0)),('negative',(mean< -EPS).sum(0))):
            out[name][k].update(dict(zip(compare.PREV,y[-len(compare.PREV):].tolist(),strict=True)))
        z=out[name]['mean']
        out[name]['prices']=dict(spot_growth=z['logspot']-z['prev_logspot'],
                futures_level=z['logspot']+z['logbasis'],prev_futures_level=z['prev_logspot']+z['prev_logbasis'],
                futures_growth=z['logspot']+z['logbasis']-z['prev_logspot']-z['prev_logbasis'])
    return out


def surprise(panel):
    # S has literally the original parents.
    return [np.column_stack((a,np.zeros((len(a),len(compare.PREV))))) for a in panel['change']]


def difference(a,b):
    require(len(a)==len(b)==22 and all(x.shape==y.shape for x,y in zip(a,b,strict=True)),
            'Identical original addresses')
    return [x-y for x,y in zip(a,b,strict=True)]


def matched(base,root,old,instances,reader):
    """Reader returns original outcome, candidate outcome and all paired changes."""
    output={k:[] for k in ('market','response',*EXTRA)}
    worst=0.
    for i,day in enumerate(DAYS):
        block=[]
        for k in range(8):
            d,p,j,t,x,v,prob,tree=next(instances)
            require(d==day and k==p and prob.j==j and tree is not None,'Ordered A family')
            a,b,table=reader(d,k,j,t,x,v,prob,*tree)
            require(tuple(table)==NAMES and a.shape==b.shape==(8**j,4),'All accounting rows')
            worst=max(worst,max(ledger.audit(table).values()))
            block.append((a,b,np.column_stack([table[name] for name in KEYS]),*(table[k] for k in EXTRA)))
        before,*rest=[np.concatenate(z) for z in zip(*block,strict=True)]
        trace.same(before,old['old'][i])
        for key,z in zip(output,rest,strict=True):
            output[key].append(z)
        trace.same(output['old_ratio'][-1],old['stock'][i])
    require(next(instances,None) is None and worst<=1.e-10,'Complete signed ledger')
    return output,worst


def persist(root,num,data,body):
    directory=root/f'joint{num}'
    path=directory/'panel.npz'
    values={f'{k}_{i}':v for k,seq in data.items() for i,v in enumerate(seq)}
    if not directory.exists():
        with (private_directory(directory)/'panel.npz').open('xb') as f:
            np.savez_compressed(f,**values)
        write_json(directory/'receipt.json',dict(digest=digest(path),report=body))
    require(read(directory/'receipt.json')==dict(digest=digest(path),report=body),'Immutable private panel')
    with np.load(path,allow_pickle=False) as stored:
        require(set(stored.files)==set(values),'Complete private keys')
        for k,v in values.items():
            np.testing.assert_array_equal(stored[k],v)


def panel(root,num,body):
    path=root/f'joint{num}/panel.npz'
    require(read(path.parent/'receipt.json')==dict(digest=digest(path),report=body),'Registered private panel')
    with np.load(path,allow_pickle=False) as stored:
        require(len(stored.files)==22*(2+len(EXTRA)),'Original monthly arrays')
        return {k:[stored[k+'_'+str(i)] for i in range(22)] for k in ('market','response',*EXTRA)}


def evaluate(base,truth,old,candidate):
    real=joint.stock._survey(base,truth)[:,0]
    return dict(market=joint.market.evaluate(base,truth,old['old'],candidate['market']),
                assessment=joint.assessment(truth,candidate['market']),
                physical=stock.evaluate(real,candidate['old_ratio'],candidate['new_ratio']))


def project(base,root):
    stamp=signature()
    rows=complete(release,root)
    old=capacity.panel(root)
    truth,_=trace.load(root)
    exercised=[]
    def reader(d,k,j,t,x,v,prob,X,V):
        # Classify in physical units, before normalizing the reported contrast.
        actual=prob.allocation(X[j],V[j])['defer']
        exercised.append(int((actual>1.e-8).sum()))
        return compare.paths(prob,x,v,X,V)
    data,worst=matched(base,root,old,release.stream(base,root,rows),reader)
    advance=data['response']
    extra=difference(advance,surprise(old))
    require(sum(exercised)==sum(read(release.PUBLIC)['summary']['choice'][k]
            for k in ('interior','upper')),'Physical and optimizer exercise agree')
    body=dict(id=665,source=stamp,worst=worst,A_minus_D=impact(advance),
              A_minus_S=impact(extra),**evaluate(base,truth,old,data))
    verify(body)
    persist(root,665,data,body)
    return body


def check(body):
    hits=body['market']['conditional_means']['full']['direction_hits']
    ref=read(joint.PUBLIC)['market']['conditional_means']['full']['direction_hits']
    y=body['assessment']
    require(hits['reference']==ref['reference'] and 0.<=body['worst']<=1.e-10 and
            body['physical']['all']['n']==22 and body['physical']['build']['n']==11 and
            y['pq_sign'] in (-1,0,1) and 0<=y['builds']<=22-y['draws']<=22
            and 0<=y['same_sign_close']<=hits['candidate']['all']<=22,'Exact original benchmark')


def reconcile(total,left,right):
    for g in ('all','low','high'):
        fields=total[g]['mean']
        for k,z in fields.items():
            require(abs(z-left[g]['mean'][k]-right[g]['mean'][k])<=1.e-10,'Paired level decomposition')
        require(abs(fields['gate']-fields['flex']-fields['picked'])<=1.e-10 and
                abs(fields['q']-fields['gate']-fields['stock_change']-fields['loss'])<=1.e-10,
                'Original factory flow and stock-loss reconciliation')


def verify(body):
    parent=read(release.PUBLIC)
    release.verify(parent)
    earlier=read(joint.PUBLIC)
    joint.verify(earlier)
    require(body['id']==read(REG)['id']==665 and body['source']==signature()
            and parent['summary']['passed']==176,'Signed anticipation panel')
    check(body)
    short={g:{'mean':dict(v['mean'],**dict.fromkeys(compare.PREV,0.))}
           for g,v in earlier['impact'].items()}
    reconcile(body['A_minus_D'],body['A_minus_S'],short)
    return hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
