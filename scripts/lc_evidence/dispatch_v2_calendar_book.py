"""#819. A zero second-maturity portfolio across the full signed D decision tree."""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_v2_checks as near, dispatch_v2_book_rows as rows,
               dispatch_v2_calendar_loss as losses)
from .record import ROOT, VERIFY, read, require, digest, fingerprints

ref = near.ref
REG = ROOT/'references/lc_evidence_dispatch_v2_calendar_book_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*near.FILES,*near.PUBLIC,*rows.FILES,*losses.FILES,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_v2_calendar_book.py',
                            ROOT/'tests/test_lc_dispatch_v2_calendar_loss.py']))
TOL,EPS = ref.T,ref.ROUND


def signature():
    q = read(REG)
    require((q['id'],q['source'],q['root_signs'],q['targets'])==(819,818,352,1856)
            and q['tolerance']==TOL==rows.TOL and q['identity']==EPS==rows.EPS,'Same scope')
    near.verify(list(map(read,near.PUBLIC)))
    return ref.canonical(fingerprints(FILES))


def matrix(z,names,n):
    require(z.keys()==set(names),'Known table schema')
    a = np.column_stack([z[k] for k in names])
    require(a.shape==(n,len(names)) and np.isfinite(a).all(),'Full real panel')
    return a


def root(t,x,v,key,j):
    frozen = ref.original.freeze(t,x[0],key)
    out = []
    old = t.s
    try:
        for side,opening in enumerate(frozen['starts']):
            t.s = opening.copy()
            rebuilt = ref.control.arrival.b.states(t,v)
            for a,(layer,baseline) in enumerate(zip(rebuilt,x,strict=True)):
                gap = baseline-layer
                gap[:,3] -= side*2*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**a
                ref.control.arrival.rr.close(gap,0.,ref.control.arrival.b.K['state'])
            book,sample = rows.extract(t,rebuilt,v,j)
            out.append((matrix(book,rows.BOOK,73),matrix(sample,rows.TARGET,8**j)))
    finally:
        t.s = old
    # Keep both signed roots in portfolio counts, only one #818 market sample.
    np.testing.assert_allclose(out[0][1],out[1][1],rtol=0.,atol=EPS)
    return np.stack([z[0] for z in out]),out[0][1]


def fetch(lab,edition):
    prior = ref.book(lab,edition)
    require(ref.canonical([prior[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],
            'Economic gates and closure checked by #816')
    study = lab.parent.parent
    data = {}
    seq = ref.signed.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',edition,0,1)
    for d,k,j,t,(x,v),seal,_,key in seq:
        require(prior[d,k]['inputs']['seal']==ref.canonical(seal) and (d,k) not in data,
                'Same original opening and controls')
        saved = t.s
        try:
            t.s = x[0][0].copy()
            with ref.control.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
                data[d,k] = root(t,x,v,key,j)
        finally:
            t.s = saved
        if k==7:
            print(edition,d,flush=True)
    require(tuple(data)==ref.PAIRS,'All signed roots in original order')
    book = np.stack([data[k][0] for k in ref.PAIRS])
    markets = {d:np.concatenate([data[d,k][1] for k in range(8)]) for d in ref.DAYS}
    return book,markets


def certify(book):
    require(book.shape==(176,2,73,len(rows.BOOK)) and np.isfinite(book).all(),'All signed histories')
    z = dict(zip(rows.BOOK,book.reshape(-1,len(rows.BOOK)).T,strict=True))
    days = np.tile(np.repeat(np.arange(3),[1,8,64]),352)
    require(np.array_equal(z['layer'],days) and all(np.isin(z[k],[0.,1.]).all() for k in rows.FLAGS),
            'Only layers 0 through 2 can issue a second maturity')
    outcomes = {}
    for i in rows.OWNERS:
        h,l,d1,d2 = (z[k] for k in ('h_'+i,'limit','d1_'+i,'d2_'+i))
        require(l.min()>0 and abs(z['h_far_'+i]).max()==0.,'No new nonzero holdings')
        g = np.maximum(abs(d1),abs(d2))-h*d1/l
        np.testing.assert_allclose(g,z['kkt_'+i],rtol=0.,atol=EPS)
        np.testing.assert_allclose(l*g,z['vertex_'+i],rtol=0.,atol=EPS)
        # Match the registered tests on the two separately computed columns.
        outcomes[i] = (abs(z['kkt_'+i])>TOL)|(abs(z['vertex_'+i])>TOL)
        require(np.array_equal(z['support_out_'+i],outcomes[i]),'Owner and support slope')
    require(np.array_equal(z['owner_out'],np.logical_or.reduce(list(outcomes.values())))
            and np.array_equal(z['eligible_F'],abs(z['h_F'])<z['limit']-TOL),'Portfolio census')
    result = []
    for i in range(3):
        take = days==i
        counts = {k:int(z[k][take].sum()) for k in rows.FLAGS}
        limits = {k:float(abs(z[k][take]).max()) for k in rows.ERRORS}
        slack = min(float(z[k][take].min()) for k in ('collateral_slack','child_slack'))
        kkt = {i:float(abs(z['kkt_'+i][take]).max()) for i in rows.OWNERS}
        margin = {i:float((abs(z['d1_'+i][take])-abs(z['d2_'+i][take])).min()) for i in ('I','D')}
        result.append(dict(n=int(take.sum()),counts=counts,errors=limits,slack=slack,
                           normalized=kkt,near_advantage=margin))
    return result


def passed(results):
    require(len(results)==3 and [r['n'] for r in results]==[352,2816,22528],'Signed issue dates')
    return all(r['counts']['eligible_F']==r['n'] and r['counts']['owner_out']==0 and
               r['slack']>0. and max(r['errors'].values())<=TOL and
               max(r['normalized'].values())<=TOL for r in results)


def market(lab,edition,sample):
    folder = ref.private(lab)/'observation'
    panel,targets = folder/f'addresses{edition}.npz',folder/f'targets{edition}.json'
    previous = read(near.PUBLIC[1])
    require(digest(panel)==previous['addresses'] and digest(targets)==previous['observations']
            and tuple(sample)==tuple(losses.DATES)==ref.DAYS,'Exact #818 calendars')
    observed = read(targets)
    with np.load(panel,allow_pickle=False) as saved:
        levels = {}
        for d,a in sample.items():
            z = dict(zip(rows.TARGET,a.T,strict=True))
            for key in ('P','F','H','log_strip'):
                np.testing.assert_allclose(z[key],saved[d+'_'+key],rtol=0.,atol=EPS)
            levels[d] = {k:float(z[k].mean()) for k in ('log_strip','near_risk','expectation','far_risk')}
    slope = np.array([levels[d]['log_strip'] for d in ref.DAYS])
    terms = {k:float(np.mean([z[k] for z in levels.values()])) for k in levels[ref.DAYS[0]]}
    result = {}
    for mark in ('close','settle'):
        data = np.array([observed[d]['quotes'][mark] for d in ref.DAYS])
        compare = losses.compare(slope,data)
        prev = previous['result']['quote'][mark]['all']
        orig = compare['all_22']['rules']['model']
        require(max(abs(orig[k]-prev[k]) for k in ('mse','mae'))<=EPS,'Recover original close and settle')
        result[mark] = compare
    return dict(terms=terms,loss=result)


def compute(lab,edition):
    code = signature()
    home = ref.private(lab)/'calendar'
    home.mkdir(parents=True,exist_ok=True)
    book,sample = fetch(lab,edition)
    stats = certify(book)
    data = dict(book=book,**sample)
    file = home/f'{edition}.npz'
    if not file.exists():
        with file.open('xb') as f:
            np.savez(f,**data)
    with np.load(file,allow_pickle=False) as stored:
        require(stored.files==list(data) and all(np.array_equal(stored[k],v) for k,v in data.items()),
                'Recorded controls and terminal settlements')
    y = market(lab,edition,sample)
    report = dict(id=819,code=code,reference=read(ref.PUBLIC)['reference'],private=digest(file),
                  layers=stats,passed=passed(stats),edges=16*sum(v['n'] for v in stats),**y)
    require(signature()==code,'Unchanged sources')
    ref.seal(home/f'{edition}.json',report)
    if edition=='B':
        require(read(home/'A.json')==report,'Both archives identical')
    return report


def verify(q):
    require(q['id']==819 and q['code']==signature() and q['reference']==read(ref.PUBLIC)['reference']
            and len(bytes.fromhex(q['private']))==32 and q['passed']==passed(q['layers'])
            and q['edges']==411136,'Full finite decision tree')
    for r in q['layers']:
        require(set(r['counts'])==set(rows.FLAGS) and set(r['errors'])==set(rows.ERRORS)
                and all(0<=k<=r['n'] for k in r['counts'].values())
                and all(0.<=k<np.inf for k in r['errors'].values()),'Retain all counts')
    t = q['terms']
    require(abs(sum(t[k] for k in ('near_risk','expectation','far_risk'))-t['log_strip'])<=EPS,
            'Date means and book decomposition')
    for mark in ('close','settle'):
        x = q['loss'][mark]
        for key,n in (('all_22',22),('last_14',14)):
            items = x[key]['rules']
            require(x[key]['n']==n and x['retrospective'] and 'model' in items,'Registered scoring scope')
            for row in items.values():
                c = row['centered']
                require(0<=row['model_wins']<=n and 0<=row['direction_hits']<=n
                        and abs(row['mse']-items['model']['mse']-row['model_mse_gain'])<=EPS
                        and abs(row['mse']-c['squared_mean_error']-c['centered_mse'])<=EPS
                        and abs(c['centered_mse']-c['observed_variance']-c['prediction_variance']
                                +2*c['covariance'])<=EPS,'Paired loss identities')
    return q['passed'],[x['counts']['owner_out'] for x in q['layers']],q['terms']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda v:Path(v).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),
            'Two editions followed by release')
    result = compute(a.lab,a.edition) if a.lab else read(PUBLIC)
    print(verify(result))
    if a.publish:
        ref.seal(PUBLIC,result)
