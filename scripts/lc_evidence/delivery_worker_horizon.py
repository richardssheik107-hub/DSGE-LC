"""#593. Audit all #592 attempts and test whether former terminal limits persist."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import delivery_worker_fifth as run, delivery_worker_fifth_verify as test
from .record import ROOT, read, digest, require, fingerprints, check_hashes

REG = ROOT/'references/lc_evidence_delivery_worker_horizon_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_horizon_20261226.json'
FILES = list(dict.fromkeys([*run.FILES,*test.FILES,REG,Path(__file__).resolve()]))
STATUS = ('accepted','numerical','other_checks')
BIND = ('before_four','at_four','at_five','retained_at_four')
GROUPS = ('terminal_binding','control')
g,w = run.g,run.w


def status(a,checks):
    if 'failure' in a:
        require(checks==[] and 'artifact' not in a, 'No residual claim after an exception')
        return 'numerical'
    trace = a['trace']
    sign = a['key']['sign']
    require(len(trace) in range(1,run.P['iterations']+2) and
            a['limit']==trace[-1]['limit'] and len(checks)==2 and
            [s['sign'] for s in checks]==[sign,sign-1], 'Original #592 signed pair')
    require(len(trace)==run.P['iterations']+1 or a['limit']<=run.P['internal'],
            'Original fifth-step stopping rule')
    for j,r in enumerate(trace):
        require(len(r['raw'])==len(r['score'])==6 and r['limit']==max(*r['raw'],*r['score'])
                and all(np.isfinite(y) and y>=0 for y in (*r['raw'],*r['score']))
                and (j+1==len(trace) or r['limit']>run.P['internal'])
                and 0<=r['step']<=1. and (r['alpha'] in [2.**-k for k in range(11)]
                if j else r['alpha']==r['step']==0.), 'Original trace limits and steps')
    for s in checks:
        z,r = s['scan'],s['margins']
        require(z['branches']==test.BRANCHES==74896 and len(r)==6 and
                all(x['month']==j and x['n']==x['worker_nodes']==8**j and
                    x['worker_kind']==('multiplier' if j<5 else 'absorption')
                    for j,x in enumerate(r)) and
                z['worker_dynamic_binding']==sum(x['worker_binding'] for x in r[:5]) and
                z['worker_leaf_binding']==r[5]['worker_binding'], 'Full five-step support')
        ok = (s['limit']<=w.RAW and not z['bad'] and not z['failed']
              and all(not x[k] for x in r for k in g.FLAGS))
        require(s['passed']==ok and (not ok or (z['minimum']>0 and
                all(0<=z[k]<=g.threshold(k) for k in g.SCANS))), 'Fifth-step original conditions')
    if max(a['limit'],*(s['limit'] for s in checks))>w.RAW:
        return 'numerical'
    return 'accepted' if all(s['passed'] for s in checks) else 'other_checks'


def indicator(t,x,v):
    return np.abs(w.kkt.slack(t,t.allocation(x,v)))<=w.RAW


def evidence(base,index):
    p = base/'终端后移592'/f'slot{index}'
    a,stamp = g.receipt(p/'audit.json')
    b,_ = g.receipt(p/'review.json')
    t,meta,v = run.prepare(base,index,'B')
    require(all(a[k]==z for k,z in meta.items()) and b['source']==stamp and
            (p/'five.npz').is_file()==('artifact' in a), 'Same old source, proposal, review and decisions')
    check_hashes(b,test.FILES)
    if 'artifact' in a:
        require(digest(p/'five.npz')==a['artifact'],'Saved five-step controls')
    tag = status(a,b['checks'])
    if tag!='accepted':
        return tag, None
    past = t.state(v)
    was = indicator(t,past[4],v[4])
    require(bool(was.any())==(index%2==0),'Reproduce matched original debt status')
    with np.load(p/'five.npz',allow_pickle=False) as f:
        now = indicator(t,f['x4'],f['v4'])
    require(all(int(now.sum())==s['margins'][4]['worker_binding'] for s in b['checks']),
            'Independent former-terminal level binding count')
    limits = [a['limit'],*(s['limit'] for s in b['checks'])]
    return tag, dict(before_four=int(any(z['worker_binding'] for s in b['checks'] for z in s['margins'][:4])),
                     at_four=int(now.any()),at_five=int(any(s['margins'][5]['worker_binding'] for s in b['checks'])),
                     retained_at_four=int((now & was).any()),peak=max(limits))


def summarize(rows):
    require(len(rows)==4 and all(k in STATUS and (r is not None)==(k=='accepted') for k,r in rows),
            'Exactly four selected attempts per arm')
    passed = [r for k,r in rows if k=='accepted']
    return dict(attempts=4,**{k:sum(z==k for z,r in rows) for k in STATUS},
                **{name:sum(r[name] for r in passed) for name in BIND},
                audited_accepted_edges=len(passed)*2*test.BRANCHES,
                max_accepted_limit=max((r['peak'] for r in passed),default=None))


def validate_group(z,name):
    n = z['accepted']
    require(set(z)=={'attempts',*STATUS,*BIND,'audited_accepted_edges','max_accepted_limit'}
            and all(type(z[k]) is int and 0<=z[k]<=4 for k in (*STATUS,'attempts'))
            and z['attempts']==sum(z[k] for k in STATUS)==4 and
            all(type(z[k]) is int and 0<=z[k]<=n for k in BIND) and
            z['retained_at_four']<=z['at_four'] and (name!=GROUPS[1] or not z['retained_at_four'])
            and z['audited_accepted_edges']==n*149792,'No omitted depth or decision cases')
    limit = z['max_accepted_limit']
    require((type(limit) in (int,float) and 0<=limit<=w.RAW) if n else limit is None,
            'No inference from failed trees')


def portable(q):
    check_hashes(q,FILES)
    g.portable(read(g.PUBLIC))
    require(set(q)=={'id','groups','sha256_lf'} and q['id']==read(REG)['id']==593 and
            set(q['groups'])==set(GROUPS),'Both prior terminal strata')
    for name,z in q['groups'].items():
        validate_group(z,name)


def release(base):
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT), 'Private archive')
    proof = fingerprints(FILES)
    rows = [evidence(base,j) for j in range(8)]
    q = dict(id=593,sha256_lf=proof,groups={k:summarize(rows[j::2]) for j,k in enumerate(GROUPS)})
    portable(q)
    return q


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'Authorized archive or portable check required')
    q = release(args.base) if args.base else read(PUBLIC)
    portable(q)
    if args.check:
        g.same(q,read(PUBLIC))
        print('Verified #593','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
