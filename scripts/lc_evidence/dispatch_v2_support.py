"""#820. Separate lattice misses, level and normalized execution on #817/#755."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_v2_checks as checks, dispatch_plan_support as room
from .record import ROOT,VERIFY,read,digest,fingerprints,require

REG = ROOT/'references/lc_evidence_dispatch_v2_support_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*checks.FILES,*checks.PUBLIC,*room.FILES,room.PUBLIC,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_v2_support.py']))
DAYS,EPS = checks.DAYS,checks.EPS
GROUPS = ('hit','between','high','low','across')


def signature():
    s = read(REG)
    require(s['id']==820 and s['source']==817 and s['identity']==EPS and tuple(room.DAYS)==DAYS,
            'Original D, no new targets')
    return checks.canonical(fingerprints(FILES))


def distance(lo,hi,left,right):
    """Signed log distance of [left,right] from closed [lo,hi]."""
    return np.maximum(np.log(left/hi),0.)-np.maximum(np.log(lo/right),0.)


def ranges(q,h,box,output):
    """Relax only to a single parent's range. No interpolated simulated values."""
    n = len(h)
    hlo,hhi,ylo,yhi,blo,bhi = box
    require(q.shape==output.shape==(n,8) and q.min()>0 and np.isfinite(q).all() and h.shape==(n,)
            and output.dtype==np.bool_ and 0<hlo<=hhi and 0<ylo<=yhi and 0<blo<=bhi,
            'Eight realizations, positive plans and one print box')
    lo,hi = q.min(1),q.max(1)
    require((h>=lo-checks.TOL).all() and (h<=hi+checks.TOL).all(),'Original plan in sibling range')
    left = np.maximum(blo,ylo/(hi+EPS))
    right = np.minimum(bhi,yhi/(lo-EPS))
    exact = ((np.maximum(blo,ylo/(q+EPS)) <= np.minimum(bhi,yhi/(q-EPS))))
    require(np.array_equal(exact,output),'Recover #817 exact production hits')
    outside = distance(lo,hi,ylo/bhi,yhi/blo)
    if output.any():
        group = 'hit'
    elif (left<=right).any():
        group = 'between'
    elif (outside>0).all():
        group = 'high'
    elif (outside<0).all():
        group = 'low'
    else:
        group = 'across'
    require(group!='hit' or (left<=right).any(),'An actual branch always belongs to its parent hull')
    # H, Y share B even if both outcomes are independently relaxed.
    common = np.maximum(left,hlo/(hi+EPS))<=np.minimum(right,hhi/(lo-EPS))
    original = (hlo/bhi<=h+EPS)&(hhi/blo>=h-EPS)
    # If a single common positive scale aligns model plan and bulletin, it
    # cancels from Y/H. Applying the same calendar factor also cancels.
    execution = q/h[:,None]
    low,high = execution.min(1),execution.max(1)
    remainder = distance(low,high,ylo/hhi,yhi/hlo)
    shifted = (low-EPS<=yhi/hlo)&(high+EPS>=ylo/hhi)
    point = (execution-EPS<=yhi/hlo)&(execution+EPS>=ylo/hhi)
    require(not (point.any(1)&~shifted).any(),'Signed execution sits inside range')
    return dict(group=group,common=int(common.sum()),actual=int((left<=right).sum()),
                unchanged_plan=int(original.sum()),shifted=int(shifted.sum()),point=int(point.any(1).sum()),
                gap=float(abs(outside).min()),gap_grid=float(abs(distance(q,q,ylo/bhi,yhi/blo)).min()),
                plan_gap=float(abs(distance(h,h,hlo/bhi,hhi/blo)).min()),
                execution_gap=float(abs(remainder).min()),remainder_side=int(
                    1 if (remainder>0).all() else -1 if (remainder<0).all() else 0))


def summarize(data,subset):
    picked = [data[d] for d in subset]
    seq = [r for r in picked if not r['actual']]
    counts = {k:sum(r['group']==k for r in picked) for k in GROUPS}
    levels = ('unchanged_plan','shifted','point','available','installed','joint','joint_installed')
    lookup = lambda rows,k:sum(r[k]>0 for r in rows)
    return dict(n=len(subset),classification=counts,both=lookup(picked,'common'),
                outside=len(seq),outside_hits={k:lookup(seq,k) for k in levels},
                gap_all=float(np.mean([r['gap_grid'] for r in picked])),
                gap_outside={k:float(np.mean([r[k] for r in seq])) if seq else None
                             for k in ('gap','plan_gap','execution_gap')})


def compute(lab,edition):
    code = signature()
    exposure = checks.ref.private(lab)/'observation'
    signed = read(checks.PUBLIC[0])
    checks.verify(list(map(read,checks.PUBLIC)))
    panel = exposure/f'addresses{edition}.npz'
    observed = exposure/f'targets{edition}.json'
    prior = lab/'plan755'/f'{edition}.npz'
    require(digest(panel)==signed['addresses'] and digest(observed)==signed['observations'],
            'Immutable private addresses and print intervals')
    with np.load(prior,allow_pickle=False) as file:
        ledger = dict(file)
    require(room.summarize(ledger)==read(room.PUBLIC),'Original capacity and plan ledger')
    again = room.support(*(ledger[k] for k in ('w','low','high','observed')))
    for z,k in zip(again,('pass_q','pass_joint'),strict=True):
        require(np.array_equal(z,ledger[k]),'Original eligibility on each branch')
    boxes = read(observed)
    events = {}
    with np.load(panel,allow_pickle=False) as saved:
        for d in DAYS:
            ix = ledger['day']==d
            n = checks.N[d]//64
            require(np.array_equal(ledger['pair'][ix],np.repeat(np.arange(8),n))
                    and np.array_equal(ledger['parent'][ix],np.tile(np.arange(n),8)),'Ordered siblings')
            q,w = saved[d+'_q'],saved[d+'_w']
            for x,y in ((q,'q_base'),(w,'w')):
                np.testing.assert_allclose(x,ledger[y][ix],rtol=0.,atol=EPS)
            obs = ledger['observed'][ix]
            require((obs==obs[0]).all(),'Same publication across original starts')
            b,h,y,db,dh,dy = obs[0]
            np.testing.assert_allclose(boxes[d]['box'],[h-dh,h+dh,y-dy,y+dy,b-db,b+db],rtol=0.,atol=EPS)
            r = ranges(q,ledger['h_base'][ix],boxes[d]['box'],saved[d+'_output'])
            for name,k,field in (('available',0,'pass_q'),('installed',1,'pass_q'),
                                 ('joint',0,'pass_joint'),('joint_installed',1,'pass_joint')):
                r[name] = int(ledger[field][ix,k].sum())
            events[d] = r
    expanded = signed['inputs']['scope']['expanded_target']
    groups = dict(all=DAYS,unchanged=[d for d in DAYS if d not in expanded],
                  early=[d for d in DAYS if boxes[d]['visible'][0]],joint=[d for d in DAYS if boxes[d]['visible'][1]])
    report = {k:summarize(events,v) for k,v in groups.items()}
    for k,row in report.items():
        require(row['classification']['hit']==signed['result'][k]['output']['dates'],'Same #817 hits')
    require(code==signature(),'Fixed sources')
    file = exposure/f'parent_support{edition}.json'
    checks.ref.seal(file,events)
    if edition=='B':
        require(events==read(exposure/'parent_supportA.json') and digest(prior)==digest(lab/'plan755/A.npz'),
                'Two archival versions')
    tags = dict(physical=digest(prior),decisions=digest(file))
    failures = {d:{k:r[k] for k in ('group','remainder_side','unchanged_plan','shifted','point',
                                    'available','installed','joint','joint_installed')}
                for d,r in events.items() if not r['actual']}
    return dict(id=820,code=code,source=tags,groups=report,exceptions=failures)


def verify(d):
    require(d['id']==820 and d['code']==signature()
            and all(len(bytes.fromhex(v))==32 for v in d['source'].values()),'Reference input digests')
    for key,n in (('all',22),('unchanged',20),('early',8),('joint',6)):
        row = d['groups'][key]
        c = row['classification']
        require(row['n']==n==sum(c.values()) and c['high']+c['low']+c['across']==row['outside']
                and 0<=row['both']<=n-row['outside'] and row['gap_all']>=0.
                and c['hit']==read(checks.PUBLIC[0])['result'][key]['output']['dates'],'Original groups')
    a = d['groups']['all']
    require(a['outside']==len(d['exceptions']) and d['exceptions'].keys()<=set(DAYS),'Every outside month')
    for k,v in a['outside_hits'].items():
        require(v==sum(r[k]>0 for r in d['exceptions'].values()),'Every failure retained')
    return a


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda value:Path(value).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'Both inputs')
    result = compute(a.lab,a.edition) if a.lab else read(PUBLIC)
    print(verify(result))
    if a.publish:
        checks.ref.seal(PUBLIC,result)
