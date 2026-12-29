"""#804. Pair the prior-contract forecast and the current quote at distinct horizons."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_pool_finance as f,dispatch_pool_terminal as terminal
from .record import ROOT,read,digest,require,fingerprints


REG = terminal.REG
PUBLIC = ROOT/'docs/validation'/REG.name
FILES = list(dict.fromkeys([*f.FILES,*terminal.FILES,Path(__file__).resolve()]))
fit = f.fit
DAYS = fit.DAYS
T = f.T
calendar = f.trial.fields.forecast


def combine(pairs):
    result = {}
    for key in pairs[0]:
        if key=='regret':
            result[key] = float(max(a[key] for a in pairs))
        else:
            result[key] = np.concatenate([v[key] for v in pairs])
    return result


def aggregate(items):
    """Each date gets one vote. Do not double-count the 512-address month."""
    x = items[0]
    if isinstance(x,dict):
        return {k:aggregate([a[k] for a in items]) for k in x}
    return float(np.mean(items))


def collapse(items):
    r = aggregate([a['terms'] for a in items])
    def restore(a):
        if isinstance(a,dict):
            if 'square' in a:
                a.update(rms=float(np.sqrt(a['square'])))
            for v in a.values():
                restore(v)
    restore(r)
    result = {k:np.sum([q[k] for q in items],axis=0).tolist()
              for k in ('points','active_d','active_p','transitions')}
    result.update(terms=r,worst=max(q['worst'] for q in items))
    return result


def shift(k):
    return np.log(k['avg']/k['P'])-np.log(k['avg']/k['F'])


def examine(month,d,p,truth,prior):
    u,v = d[1],p[1]
    a,b = d[0],p[0]
    for first,second in ((a,u),(b,v)):
        f.close(np.log(second['P']/np.repeat(first['P'],8)).reshape(-1,8).mean(1),first['m'],
                'Earlier quote and target day align')
    errors = [float(truth[0]-k['m'].mean()) for k in (a,b)]
    for which,k in zip(('d','pool'),(d,p),strict=True):
        f.close(k[0]['m'].mean(),prior[which]['mean'][0],'Same first moment as #803')
        f.close(k[1]['b'].mean(),prior[which]['mean'][3],'Same basis as #803')
        f.close(shift(k[1]),k[1]['b'],'Real spot denominator')
    out = f.decompose(u,v,truth[3])
    out['previous'] = dict(month=month,errors=errors,shift=[float(x['b'].mean()) for x in (a,b)])
    return out


def compute(lab,edition):
    code = fit.canonical(fingerprints(FILES))
    pub = read(f.trial.PUBLIC)
    f.trial.verify(pub)
    home,stamp = fit.ready(lab)
    record,_,roster = f.trial.ledger(home,stamp)
    require(roster==pub['coverage'] and roster['accepted']==40,'No use before full validation')
    report = home/f'comparison{edition}.json'
    require(digest(report)==pub['private'],'Unmodified #803 score and portfolio')
    booked = read(report)['detail']['scores']
    study = lab.parent.parent
    data = calendar.load(study,edition)
    end,sign = terminal.load(lab,edition)
    source = fit.pre.base.inputs.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',edition,0,1)
    rows = {}
    for d,k,j,core,(x,v),seal,_,key in source:
        if d not in DAYS:
            continue
        entry = record[d,k]
        require(fit.canonical(seal)==entry['input']['control'] and j==entry['input']['layer']
                and (d,k) not in rows,'Same physical parent and time')
        _,selected = fit.load(fit.path_for(home,d,k),entry['input'],True)
        X,V = fit.read_policy(*selected)
        original = core.s
        try:
            core.s = x[0][0].copy()
            with fit.pre.base.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
                with fit.model.installed(core,0.) as old,fit.model.installed(core,1.) as new:
                    rows[d,k] = (f.signed(old,x,v,key,j),f.signed(new,X,V,key,j))
        finally:
            core.s = original
    require(rows.keys()==record.keys(),'Entire pilot')
    results,U,V,arrays = {},{},{},{}
    for i,d in enumerate(DAYS):
        panels = [[combine([rows[d,k][a][j] for k in range(8)]) for j in range(2)] for a in range(2)]
        observed = data['actual'][data['dates'].index(d)]
        results[d] = examine(d,*panels,observed,booked['months'][d])
        U[d],V[d] = results[d]['previous']['errors']
        results[d]['terminal'] = terminal.compare(end[d],U[d],V[d])
        for h,items in enumerate(panels):
            for j,node in enumerate(items):
                arrays.update({f'{i}_{h}_{j}_{name}':np.asarray(val) for name,val in node.items()})
    folder = lab/'pricing804'
    require(not folder.is_relative_to(ROOT) and folder.resolve()==folder,'Private pricing panel')
    folder.mkdir(exist_ok=True)
    points = folder/f'prices{edition}.npz'
    if not points.exists():
        with points.open('xb') as stream:
            np.savez(stream,**arrays)
    with np.load(points,allow_pickle=False) as saved:
        require(tuple(saved.files)==tuple(arrays) and all(np.array_equal(saved[k],a)
                for k,a in arrays.items()),'Every earlier and current price address')
    detail = folder/f'pricing{edition}.json'
    fit.old.store(detail,fit.plain(dict(months=results,points=digest(points),panel=pub['private'],terminal=sign)))
    if edition=='B':
        require(digest(folder/'pricingA.json')==digest(detail),'Same real data, both signs and versions')
    scores = collapse(list(results.values()))
    require(code==fit.canonical(fingerprints(FILES)),'Fixed quote accounting')
    return fit.plain(dict(id=804,source=code,archive=digest(detail),
                          pilot=scores,terminal=terminal.summary(end,U,V)))


def verify(r):
    f.trial.verify(read(f.trial.PUBLIC))
    q = r['pilot']
    require(r['id']==804 and len(bytes.fromhex(r['archive']))==32 and
            r['source']==fit.canonical(fingerprints(FILES)) and q['points']==768 and
            0.<=q['worst']<=T,'All original positions at both signs')
    for k in ('active_d','active_p','transitions'):
        require(len(q[k])==3 and all(0<=v<=q['points'] for v in q[k]),'Position census')
    a = q['terms']
    for k in ('mean_error','branch_error','mean'):
        x,y = [sum(v[k] for v in a[arm].values()) for arm in ('pricing','wedge')]
        f.close(x,y,'Consistent signed accounting')
        if k=='mean':
            f.close(x,a['b'][k],'Basis change')
    endpoints = r['terminal']['coverage']
    require(endpoints['spot']==sum(endpoints[t] for t in ('reconstructed','range_only','missing'))==5
            and endpoints['official']==0,'Common endpoint coverage')
    return q['points'],endpoints,q['transitions']


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require((args.lab is None)==(args.edition is None) and (not args.publish or args.edition=='B'),
            'Full paired financial audit before release')
    r = compute(args.lab,args.edition) if args.lab else read(PUBLIC)
    print(verify(r))
    if args.publish:
        fit.old.store(PUBLIC,r)
