"""#785. Matched demand timing pilot, numerical decisions before market comparisons."""
import argparse
from math import fsum
from pathlib import Path

import numpy as np

from . import dispatch_split_demand as case, dispatch_split_siblings as siblings
from . import dispatch_error_support as match
from .record import ROOT, read, write_json, digest, fingerprints, require


FILES = list(dict.fromkeys([*case.FILES,*match.FILES,Path(siblings.__file__).resolve(), Path(__file__).resolve()]))
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_split_demand_20261229.json'
DAYS = case.DAYS
canonical = case.canonical
metrics = case.metrics
save = case.direct.retained


def support(a,y,original):
    def mean(z):
        return np.array([fsum(c)/len(c) for c in z[:,:4].T])
    center = mean(a)
    raw = y-center
    dev = a[:,:4]-center
    control = y-mean(original)
    positive = bool((raw[[0,3]]>0.).all())
    result = dict(observed_pp=positive,positive_branches=int((dev[:,[0,3]]>0.).all(1).sum()))
    for name,b in (('strict',0.),('relaxed',.01)):
        signs = match.matches(dev,raw,b)
        fixed = match.matches(dev,control,b)
        result[name] = dict(pb=bool(signs[:,[0,3]].all(1).any()),
                            four=bool(signs.all(1).any()),
                            reference=bool(fixed[:,[0,3]].all(1).any()))
    return result


def criteria(r):
    require(set(r)==set(DAYS),'Entire exploratory roster')
    old,new = [np.array([r[d][a]['strict']['pb'] for d in DAYS],dtype=bool)
               for a in ('old','new')]
    gains,losses = int((~old&new).sum()),int((old&~new).sum())
    focus = 0
    for d in case.FOCUS:
        o,n = r[d]['old'],r[d]['new']
        require(o['observed_pp'] and not o['strict']['pb'] and o['positive_branches']==0,
                'Four original positive gaps')
        focus += int(n['observed_pp'] and n['strict']['pb'] and n['strict']['reference']
                     and n['positive_branches']>0)
    summary = dict(gained_positive=focus,gains=gains,losses=losses)
    for name in ('old','new'):
        scores = [r[d][name] for d in DAYS]
        point = [s['score'] for s in scores]
        x = np.array([list(s['mean'][k] for k in metrics.FIELDS) for s in point])
        truth = np.array([r[d]['observed'] for d in DAYS])
        plan = np.array([r[d]['plan'] for d in DAYS])
        summary[name] = dict(joint=sum(s['joint_sign'] for s in point),
                       close=sum(s['joint_close'] for s in point),
                       direction=(np.sign(x[:,:4])==np.sign(truth)).sum(0).tolist(),
                       rmse=np.sqrt(((x[:,:4]-truth)**2).mean(0)).tolist(),
                       energy=fsum(s['energy'] for s in point)/len(DAYS),
                       mean={k:float(x[:,metrics.INDEX[k]].mean()) for k in metrics.FIELDS},
                       rising_stock=int((x[:,2]>0.).sum()),
                       announced_plan_error=float(np.sqrt(((x[:,5]-plan)**2).mean())),
                       execution_error=float(np.sqrt(((x[:,6]-truth[:,1]+plan)**2).mean())),
                       **{z:{a:sum(s[z][a] for s in scores) for a in ('pb','four','reference')}
                          for z in ('strict','relaxed')})
    summary['gates'] = gates(summary)
    summary['eligible'] = all(summary['gates'].values())
    return summary


def gates(s):
    a,b = s['old'],s['new']
    return dict(positive=s['gained_positive']>=3,
                more=s['gains']>s['losses'],
                support=b['strict']['four']>=a['strict']['four'],
                energy=b['energy']<=a['energy'] or b['energy']-a['energy']<1.e-10,
                direction=b['joint']>=a['joint'])


def panel(t,x,v,j):
    return np.column_stack((metrics.fields(t,x,v,j),t.allocation(x[j],v[j])['forward']))


def read_all(path,code,witness):
    book = {}
    for d in DAYS:
        for k in range(8):
            p = path/d/f'pair{k}'
            approval = read(p/'verify.json')
            entry = read(p/'registration.json')
            info = entry['origin']
            require(approval['input']==entry and entry['source']==code and
                    approval['trial']==digest(p/'trial.json') and entry['prior']==witness and entry['id']==785 and entry['layer']==1 and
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


def compare(lab,edition,receipts,witness,candidate):
    path = lab/'split785'
    study = lab.parent.parent
    ordered = case.direct.pilot.inputs.stream(study/'交付与存量_20261226',
                       study/'交付与货权_20261227',edition,0,1)
    arms = {}
    for d,k,j,t,(x,v),seal,_,key in ordered:
        if d not in DAYS:
            continue
        entry,trial,_,_ = receipts[d,k]
        require(seal==entry['origin'] and j==entry['layer'] and (d,k) not in arms,'D pair alignment')
        X,V = case.direct.original.load(path/d/f'pair{k}'/'tree.npz',trial['sha'])
        temp = t.s
        try:
            with case.direct.original.model.installed(t,'both'):
                t.s = x[0][0].copy()
                controls = panel(t,x,v,j)
                with case.treatment(t,x[0][0],key) as opening:
                    require(np.array_equal(opening,X[0][0]),'One signed demand intervention')
                    actual = panel(t,X,V,j)
                metrics.same(actual[:,[0,1,2,3,5]],trial['result']['target'],'Same direct trial metrics')
                arms[d,k] = controls,actual
        finally:
            t.s = temp
    require(set(arms)==set(receipts),'All pairs')
    old,new = [[np.concatenate([arms[d,k][b] for k in range(8)]) for d in DAYS] for b in range(2)]
    src = metrics.forecast.load(study,edition)
    y = np.array([src['actual'][src['dates'].index(d)] for d in DAYS])
    details = {}
    for d,i,Y,O,N in zip(DAYS,range(len(DAYS)),y,old,new,strict=True):
        s = src['dates'].index(d)
        metrics.same(O[:,:4],src['branches'][s],'Original market addresses')
        metrics.same(O[:,5],src['branch_plan'][s],'Original branch plan')
        for v in O,N:
            metrics.same(v[:,5]+v[:,6],v[:,1],'Plan plus execution')
        candidate[f'old{i}'],candidate[f'new{i}'] = O,N
        details[d] = dict(old=dict(score=metrics._point(O[:,:-1],Y),**support(O,Y,O)),
                          new=dict(score=metrics._point(N[:,:-1],Y),**support(N,Y,O)),
                          observed=Y.tolist(),plan=float(src['plan'][s]))
    summary = criteria(details)
    summary['sibling_decomposition'] = siblings.calculate(np.array(old),np.array(new))
    details['fields'] = [*metrics.FIELDS,'forward']
    return summary,details


def verify(body):
    require(body['id']==785 and body['source']==canonical(fingerprints(FILES))
            and 0<=body['accepted']<=body['pairs']==48 and len(bytes.fromhex(body['archive']))==32,
            'Signed private checks and complete dates')
    if body['accepted']<48:
        require(body['summary'] is None,'No partial score')
    else:
        m = body['summary']
        require(body['edges']==898560 and 0<=body['limit']<=1.e-8 and
                m['gates']==gates(m) and m['eligible']==all(m['gates'].values()) and
                m['new']['strict']['pb']-m['old']['strict']['pb']==m['gains']-m['losses']
                and 0<=m['gained_positive']<=min(m['gains'],4)
                and m['sibling_decomposition']['all']['pairs']==192,'Full six-opening pilot')
        for k in ('old','new'):
            q = m[k]
            require(0<=q['close']<=q['joint']<=min(q['direction']) and max(q['direction'])<=6
                    and len(q['direction'])==len(q['rmse'])==4 and 0<=q['rising_stock']<=6
                    and np.isfinite(q['rmse']+[q['energy'],*q['mean'].values()]).all()
                    and all(0<=q[a]['four']<=q[a]['pb']<=6 for a in ('strict','relaxed'))
                    and all(q['strict'][s]<=q['relaxed'][s] for s in ('pb','four','reference')),
                    'Complete matched market diagnostics')
    return dict(pairs=body['accepted'],limit=body['limit'],eligible=body['summary'] and body['summary']['eligible'])


def run(lab,edition,publish):
    source = canonical(fingerprints(FILES))
    path = lab/'split785'
    require(path.resolve()==path and not path.is_relative_to(ROOT) and
            (not publish or edition=='B'),'Only private scores from signed inputs')
    witness = case.ready(lab,edition)
    book = read_all(path,case.signature(),witness)
    valid = [r for r in book.values() if r[2]['passed']]
    out = dict(id=785,source=source,pairs=len(book),accepted=len(valid),
               edges=sum(v['branches'] for r in valid for v in r[2]['checks']),
               limit=max((v['limit'] for r in valid for v in r[2]['checks']),default=None),
               switches=sum(bool(r[1]['result']['faces']) for r in valid),summary=None)
    details = {d+'.'+str(k):r[-1] for (d,k),r in book.items()}
    if len(valid)==48:
        cells = {}
        out['summary'],details['comparison'] = compare(lab,edition,book,witness,cells)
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
