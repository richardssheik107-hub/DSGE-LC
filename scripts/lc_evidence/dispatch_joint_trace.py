"""#656. Same-branch spreads and production/contract/dispatch at two horizons."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_joint_distance as distance, dispatch_joint_flow as flow
from .record import ROOT, read, write_json, digest, fingerprints, require, private_directory

old = distance.screen
market, dist = old.market,old.dist
REG = ROOT/'references/lc_evidence_dispatch_joint_trace_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_joint_trace_20261228.json'
FILES = list(dict.fromkeys([*distance.FILES,*flow.FILES,old.PUBLIC,REG,Path(__file__).resolve()]))
EPS = 1.e-10
FIELDS = ('q','batch','unassigned','due','picked','flex','loss','stock','free_end',
          'dq_spod','dq_mica','dq_brine','q_growth','c','c_prev','c_prev2','planned_prev')
MEASURES = ('q','batch','unassigned','due','picked','flex','loss','stock','free_end','c',
            'planned','q_sc','q_mica','q_salt','level','logspot','logbasis')


def stamp():
    return dist.clock.timing.prior.hash_object(fingerprints(FILES))


def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=EPS)


def paired(values):
    """Target innovations are (---, --+, -+-, -++, +--, +-+, ++-, +++)."""
    require(values.ndim==2 and len(values)%8==0 and len(values)>0 and np.isfinite(values).all(),
            'Complete original histories')
    z = values.reshape(-1,8,values.shape[1])
    return (z[:,4:]-z[:,:4]).mean((0,1))


def next_flows(t,X,V,j):
    a,b,c = (t.allocation(X[i],V[i]) for i in (j-1,j,j+1))
    unit = np.repeat(a['q'],8)

    def at(z,previous,scale):
        q = z['q']
        return np.column_stack([*[x/scale for x in (q,z['batch_new'],z['unassigned'],z['due'],
                z['picked'],z['ds'],(1.-t.m.loss)*previous,z['plant_stock']-previous,z['inv'],
                z['c'],z['planned'],z['q_sc'],z['q_mica'],z['q_salt'],z['plant_stock'])],
                np.log(z['spot']),np.log(z['forward']/z['spot'])])
    current = at(b,np.repeat(a['plant_stock'],8),unit)
    future = at(c,np.repeat(b['plant_stock'],8),np.repeat(unit,8))
    following = future.reshape(len(current),8,-1).mean(1)
    u,w = [dict(zip(MEASURES,batch.T,strict=True)) for batch in (current,following)]
    same(w['due'],.75*u['c']+.25*np.repeat(a['c'],8)/unit)
    same(w['picked'],w['due']-t.m.pickup_r*u['c']+t.m.loss*b['held']/unit)
    same(w['level'],u['level']+w['stock'])
    return current,following


def identities(d,e,r):
    for x in (d,e):
        same(x['q'],x['q_sc']+x['q_mica']+x['q_salt'])
        same(x['q'],x['batch']+x['unassigned'])
        same(x['stock'],x['q']-x['picked']-x['flex']-x['loss'])
    same([d[k] for k in ('due','picked','loss')],0.)
    same(d['level'],d['stock'])
    same(e['level'],e['stock']+d['level'])
    same(e['due'],.75*d['c'])
    same(e['picked'],(.75-r)*d['c'])


def reduce_contrasts(changes,r):
    require(changes.shape==(22,2,len(MEASURES)) and np.isfinite(changes).all(),'Two horizons')
    summary = []
    for j in (0,1):
        values = changes[:,j,:]
        summary.append(dict(average=dict(zip(MEASURES,values.mean(0).tolist(),strict=True)),
                            positive=dict(zip(MEASURES,(values>EPS).sum(0).tolist(),strict=True)),
                            negative=dict(zip(MEASURES,(values< -EPS).sum(0).tolist(),strict=True))))
    for a,b in changes:
        identities(dict(zip(MEASURES,a)),dict(zip(MEASURES,b)),r)
    return summary


def inputs(base,root,rule):
    panels = {arm:{day:[] for day in market.DATES} for arm in dist.clock.ARMS}
    for d,k,j,t,first,second in dist.clock.inputs.generate(base,root,rule):
        for arm,tree in zip(dist.clock.ARMS,(first,second),strict=True):
            with market.model.installed(t,arm):
                X,V = tree
                signs,_ = dist.clock.path.extract(t,k,j,X,V)
                y,f = market.path(t,X,V,j)
                current,following = next_flows(t,X,V,j)
                same(paired(y[0]),signs[1]-signs[0])
                rows = flow.extract(t,X,V,j)
                same(rows['q'],np.exp(y[0][:,1]))
                same([rows[a] for a in ('stock','flex','picked','loss')],
                     [f[a] for a in ('physical','flexible','picked','loss')])
                same(paired(np.column_stack([rows[z] for z in ('c_prev','c_prev2','planned_prev')])),0.)
                same(current[:,:9],np.column_stack([rows[z] for z in MEASURES[:9]]))
                require(len(panels[arm][d])==k and t.m.pickup_r==(0. if arm=='identity' else .09375),
                        'All opening pairs and actual delivery timing')
                panels[arm][d].append((y[0],np.column_stack([rows[name] for name in FIELDS]),
                                       current,following))
    return panels


def metrics(rows,truth):
    samples=[]
    impulse=[]
    private=[]
    for d in market.DATES:
        require(len(rows[d])==8,'All matched pairs')
        y,b,c,e = [np.concatenate(p) for p in zip(*rows[d],strict=True)]
        require(y.shape in ((64,4),(512,4)),'Full original target support')
        samples.append(y)
        impulse.append([paired(c),paired(e)])
        private.append(np.column_stack((y,b,c,e)))
    return distance.evaluate(samples,truth),np.asarray(impulse),private


def project(base,root):
    require(not root.resolve().is_relative_to(ROOT),'Private outside the repository')
    earlier = read(old.PUBLIC)
    old.verify(earlier)
    start = stamp()
    a,b = [market.old.score.seq.market.panel(base.parent,ed) for ed in ('A','B')]
    truth = market.market.observed(a,market.DATES,'steel')
    np.testing.assert_array_equal(truth,market.market.observed(b,market.DATES,'steel'))
    archive = dict(truth=truth,dates=np.asarray(market.DATES))
    results = {}
    for rule in dist.pool.RULES:
        for arm,rows in inputs(base,root,rule).items():
            key = arm+'_'+rule
            data,changes,private = metrics(rows,truth)
            data['mechanism'] = reduce_contrasts(changes,0. if arm=='identity' else .09375)
            results[key] = data
            for i,table in enumerate(private):
                archive[key+'_'+str(i)] = table
        print('reconciled',rule,flush=True)
    require(start==stamp(),'Stable sources')
    report=dict(id=656,sha256_lf=start,series=results)
    verify(report)
    folder = root/'joint656'
    path = folder/'panel.npz'
    if not folder.exists():
        with (private_directory(folder)/'panel.npz').open('xb') as file:
            np.savez_compressed(file,**archive)
        write_json(folder/'summary.json',dict(digest=digest(path),report=report))
    require(read(folder/'summary.json')==dict(digest=digest(path),report=report),'Immutable archive')
    with np.load(path,allow_pickle=False) as saved:
        require(set(archive)==set(saved.files),'Complete archive')
        for key,x in archive.items():
            np.testing.assert_array_equal(x,saved[key])
    return report


def load(root):
    path = root/'joint656/panel.npz'
    receipt = read(path.parent/'summary.json')
    ref = read(PUBLIC)
    verify(ref)
    require(receipt==dict(digest=digest(path),report=ref),'Signed private rows')
    with np.load(path,allow_pickle=False) as f:
        require(tuple(f['dates'])==tuple(market.DATES),'Same ordering')
        truth = f['truth']
        series = {key:[f[key+'_'+str(i)] for i in range(22)] for key in ref['series']}
    for key,rows in series.items():
        saved = ref['series'][key]
        require(distance.evaluate([z[:,:4] for z in rows],truth)==
                {n:d for n,d in saved.items() if n!='mechanism'},'Recover same observations and matches')
    return truth,series


def verify(body):
    earlier = read(old.PUBLIC)
    old.verify(earlier)
    require(body['id']==656 and body['sha256_lf']==stamp() and set(body['series'])==set(earlier['series']),
            'Registered scope')
    for key,entry in body['series'].items():
        ref = earlier['series'][key]['all']['support']
        require(entry['n']==22 and entry['band']==old.BAND==.01,'Same comparison')
        for mode in distance.MODES:
            u=entry[mode]
            table=u['distance']
            for label,ix in zip(('P','Q','PQ','PQB'),(1,2,3,7),strict=True):
                item=table[label]
                require(0<=item['hit']<=item['available']<=22 and
                        item['hit']+item['outside']==item['available']==22-item['no_sign'] and
                        (mode!='same_sign' or (item['hit']==ref[2][ix] and item['available']==ref[0][ix])),
                        'Signed coordinate and joint opportunities')
            for counts in u['conditional'].values():
                require(sum(counts.values())==22 and counts['hit']==table['PQ']['hit'],'Every date included')
            require(0<=u['marginal_both_no_joint_sign']<=u['marginal_both_without_joint']
                    <=min(table[z]['hit'] for z in ('P','Q'))-table['PQ']['hit'],'Separate matches')
        for row in entry['mechanism']:
            for k in MEASURES:
                require(np.isfinite(row['average'][k]) and
                        0<=row['positive'][k]<=22-row['negative'][k]<=22,'Signed flows')
        first,second=entry['mechanism']
        identities(first['average'],second['average'],0. if key.startswith('identity_') else .09375)
    return dist.clock.timing.prior.hash_object(body)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--private',type=Path)
    cli.add_argument('--base',type=Path)
    cli.add_argument('--publish',action='store_true')
    a=cli.parse_args()
    require(bool(a.private)==bool(a.base),'Both archives')
    result=project(a.base,a.private) if a.private else None
    if a.publish:
        require(result is not None,'Private rebuild')
        if not PUBLIC.exists():
            write_json(PUBLIC,result)
    ref=read(PUBLIC)
    if result is not None:
        require(ref==result,'Same replay')
    print('Verified signal and delivery histories' if result else 'Portable checks',verify(ref))
