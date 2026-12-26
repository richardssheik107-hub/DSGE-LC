"""#478. Production-vintage bounds at every eligible two-age calendar split."""
import argparse
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import live_route_split as old
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, months,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_delivery_calendar_20261226.json'
require(digest(DOC,True)=='efa7fe0973b7c75aaadf60259ee4a6fe38d46679bdcc9f490e7ff1ebfe51bbc0',
        'Fixed comparison before calendar sweep')
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*old.FILES,old.OUT,DOC,Path(__file__).resolve(),
                             ROOT/'tests/test_lc_delivery_calendar.py']))
BIRTH = months('2024-07','2026-06')
DATES = [s for s in BIRTH[1:] if s!='2025-04']
POS = np.array([BIRTH.index(s) for s in DATES])
STARTS = [s for s in BIRTH if 4<=sum(t<s for t in DATES)<=len(DATES)-4]
PRIOR = '2025-10'
ROUTES = P['routes']
DIRECTIONS = P['directions']
DESIGNS = list(product(P['sources'],P['groups'],P['scopes']))
STATE = ['possible','excluded','open']
EPS = P['positive_lower_months']
T = P['tonne_tolerance']
TRIALS = 8*23*(1+16*5*3)
HEAD = ['source','group','scope','start','route','direction','omitted']


def pin():
    require(digest(old.OUT,True)==P['pins']['live_route_split'] and
            digest(old.split.OUT,True)==P['pins']['live_vintage_split'],'Parent receipts')
    old.validate(read(old.OUT))
    require(STARTS==months('2024-12','2026-03') and DATES==old.split.src.DATES and
            old.ROUTES==ROUTES and list(old.DIR)==DIRECTIONS and
            (EPS,T)==(old.split.EPS,old.split.T) and len(DESIGNS)==8,'No change to the panel or cutoffs')


def scenarios():
    yield '','fixed',''
    yield from product(STARTS,[*ROUTES,'all'],DIRECTIONS)


def mapping(start,route):
    """Which schedules apply to each production vintage and route?"""
    start_at = BIRTH.index(start) if start else len(BIRTH)
    require((not start and route=='fixed') or (start in STARTS and route in [*ROUTES,'all']),
            'Authorized lot switch')
    changed = [i for i,k in enumerate(ROUTES) if route in (k,'all')]
    index = np.tile(np.arange(4),(len(BIRTH),1))
    for j,r in enumerate(changed):
        index[start_at:,r] = 4+j
    return index,changed


def contributions(x,pos,schedules):
    """Two cohorts only. The two-duration share also includes the birth month."""
    require(x.shape==schedules.shape and pos.min()>=1 and pos.max()<len(x),'Observed production')
    v = np.zeros((len(pos),schedules.max()+1,2))
    t = np.arange(len(pos))[:,None]
    v[t,schedules[pos],0] = x[pos]
    v[t,schedules[pos],1] = x[pos]
    v[t,schedules[pos-1],1] += x[pos-1]
    return v.reshape(len(pos),-1)


def structure(changed,direction):
    """Shares x,y imply s(0)=x+y and s(1)=y. No shared equality rows are needed."""
    count = 4+len(changed)
    A = np.zeros((count,2*count+1))
    A[:,:-1] = np.repeat(np.eye(count),2,axis=1)
    if not changed or direction=='free':
        return A,np.ones(count)
    require(direction in ('down','up'),'Known movement')
    change = []
    for k,r in enumerate(changed):
        row = A[4+k]-A[r]
        age = row.copy()
        age[::2] = 0.
        change.extend([row,age])
    return np.vstack([A,np.array(change)*(1 if direction=='down' else -1)]),np.r_[np.ones(count),np.zeros(len(change))]


def system(data,cap,start,route,direction):
    low,high,volume,lower,upper,pos = data
    schedules,changed = mapping(start,route)
    a,b = [contributions(x,pos,schedules) for x in (lower,upper)]
    slope,rhs = structure(changed,direction)
    A = np.vstack([np.column_stack([a,np.zeros(len(pos))]),
                   np.column_stack([-b,-volume]),slope])
    return A,np.r_[high,cap*volume-low,rhs]


def solve(A,b,keep,volume):
    """Minimize extra coverage. Use nonnegative dual prices in the stored certificate."""
    m = np.arange(len(A))
    idx = np.r_[m[:len(keep)][keep],m[len(keep):2*len(keep)][keep],m[2*len(keep):]]
    a,rhs,q = A[idx],b[idx],volume[keep]
    n = len(q)
    unit = np.zeros(a.shape[1])
    unit[-1] = 1.
    scale = np.maximum(1.,abs(a).max(1))
    result = linprog(unit,A_ub=a/scale[:,None],b_ub=rhs/scale,method='highs-ds',
                     bounds=(0.,None),options=dict(threads=1,primal_feasibility_tolerance=1.e-10,
                                                    dual_feasibility_tolerance=1.e-10))
    require(result.success,'No certified LP result')
    x = np.maximum(result.x,0.)
    x[-1] = 0.
    activity = a@x-rhs
    gap = activity[n:2*n]
    upper = float(max(0.,np.max(gap/q)))
    x[-1] = upper
    require((a@x-rhs).max()<=T and activity[2*n:].max()<=1.e-8,'Unscaled share and tonne constraints')
    prices = np.maximum(-result.ineqlin.marginals/scale,0.)
    cap = np.ones(len(x))
    cap[-1] = max(0.,np.max(-rhs[n:2*n]/q))
    loss = np.maximum(0.,-a.T@prices-unit)@cap
    lower = float(max(0.,-rhs@prices-loss-P['dual_roundoff']))
    require(-1.e-9<=upper-lower<EPS,'Raw primal vs corrected dual')
    status = 'excluded' if lower>EPS else ('possible' if gap.max()<=T else 'open')
    return dict(status=status,upper=upper,lower=lower,
                duration=json.dumps(x[:-1].tolist()),prices=json.dumps(prices.tolist()))


def reference(study,v):
    def values(folder,module):
        f = study/'实据校核_20261225'/(folder+v)/'bounds.csv'
        return rows(f,read(module.OUT)['local_sha256'][f.name])
    cases = {}
    for folder,module,origin in [('同源周转',old.split.steel,'steel'),('同窗周转',old.split.paired,'direct')]:
        for row in values(folder,module):
            if row['mode']=='routes' and int(row['h'])==2:
                cases[origin,row['group'],row['scope'],'','fixed','',row['dropped']] = row
    for row in values('分期留存核',old.split):
        if row['mode']=='routes' and int(row['h'])==2 and row['step']=='joint':
            cases[row['source'],row['group'],row['scope'],PRIOR,'all','free',''] = row
    for row in values('分线时变',old):
        cases[row['source'],row['group'],row['scope'],PRIOR,row['route'],row['direction'],''] = row
    require(len(cases)==288,'184 fixed, 8 unrestricted and 96 single-change controls')
    return cases


def compare(item,ref):
    require(item['status']==ref['status'] and abs(item['upper']-float(ref['upper']))<EPS and
            item['lower']<=float(ref['upper'])+1.e-9 and float(ref['lower'])<=item['upper']+1.e-9,
            'Preceding calendar controls')


def compute(study,version):
    pin()
    before = reference(study,version)
    ledger = []
    for source,group,scope,mode,data,cap,_ in old.split.scenarios(study,version):
        if mode!='routes':
            continue
        require(np.array_equal(data[-1],POS),'Retain true calendar')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*threads.*')
            for start,route,direction in scenarios():
                a,b = system(data,cap,start,route,direction)
                for i,omit in enumerate(['',*DATES]):
                    result = solve(a,b,np.arange(22)!=i-1,data[2])
                    key = (source,group,scope,start,route,direction,omit)
                    if key in before:
                        compare(result,before.pop(key))
                    ledger.append({**dict(zip(HEAD,key,strict=True)),**result})
        print('Certified',version,source,group,scope,len(ledger),flush=True)
    require(not before and len(ledger)==TRIALS,'All prespecified cases')
    return ledger



def arrays(ledger):
    """Organize all tests by pre-fixed design, including every inventory omission."""
    known = list(scenarios())
    for row,(design,setting,omit) in zip(ledger,product(DESIGNS,known,['',*DATES]),strict=True):
        require(tuple(row[k] for k in HEAD)==(*design,*setting,omit),'Unique observation alignment')
    state = np.array([STATE.index(z['status']) for z in ledger]).reshape(8,-1,23)
    lo = np.array([float(z['lower']) for z in ledger]).reshape(state.shape)
    hi = np.array([float(z['upper']) for z in ledger]).reshape(state.shape)
    require(np.isfinite(lo+hi).all() and (lo>=0.).all() and np.all(hi-lo>=-1.e-9) and
            np.all(hi-lo<EPS) and np.array_equal(lo>EPS,state==1),'Numerical verdicts')
    require(np.all(lo[:,:,1:]<=hi[:,:,:1]+EPS) and
            not np.any((state[:,:,:1]==0)&(state[:,:,1:]==1)),'Omissions relax the problem')
    shape = (8,16,5,3,23)
    c,l,h = [x[:,1:].reshape(shape) for x in (state,lo,hi)]
    def compare_pair(less,more,left,right):
        require(np.all(left<=right+EPS) and not np.any((less==1)&(more==0)),'Nested scope')
    compare_pair(c, state[:,0,None,None,None,:],l,hi[:,0,None,None,None,:])
    compare_pair(c[:,:,4:,:,:],c[:,:,:4,:,:],l[:,:,4:,:,:],h[:,:,:4,:,:])
    compare_pair(c[:,:,:,2:,:],c[:,:,:,:2,:],l[:,:,:,2:,:],h[:,:,:,:2,:])
    for j,(origin,g,s) in enumerate(DESIGNS):
        for target in [(origin,'all',s),(origin,g,'band')]:
            i = DESIGNS.index(target)
            compare_pair(state[i],state[j],lo[i],hi[j])
    return state[:,0,:],c,l,h


def classify(x):
    return [int((x==k).sum()) for k in range(3)]


def fragile(x):
    """Condition omission counts on excluding the original, never on its size."""
    orig = x[...,0]
    flips = (x[...,1:][orig==1]==0)
    count = flips.sum(1)
    return dict(full=classify(orig),deleted=classify(x[...,1:]),
                reversed=int(count.sum()),any_reversal=int((count>0).sum()),
                one_only=int((count==1).sum()),most=int(count.max(initial=0)),
                omissions_with_reversals=int(flips.any(0).sum()),peak_by_omission=int(flips.sum(0).max(initial=0)))


def options(single,many):
    """Distinguish interchangeable routes from a need to move multiple schedules."""
    possible = (single==0).sum(-1)
    excluded = (single==1).all(-1)
    multiple_only = int((excluded&(many==0)).sum())
    ruled = int((many==1).sum())
    one,more = int((possible==1).sum()),int((possible>=2).sum())
    return [one,more,multiple_only,ruled,int(many.size-one-more-multiple_only-ruled)]


def movements(x):
    v = np.moveaxis(x,-2,-1)
    n = (v==0).sum(-1)
    return dict(any=int((n>0).sum()),several=int((n>=2).sum()),
                only=((v==0)&(n[...,None]==1)).sum(tuple(range(v.ndim-1))).tolist(),
                replacement=((v==1)&(n[...,None]>0)).sum(tuple(range(v.ndim-1))).tolist())


def aggregate(ledger):
    fixed,c,l,h = arrays(ledger)
    origin = STARTS.index(PRIOR)
    case = c[:,:,:4,:,0]
    mult = c[:,:,4,:,0]
    by_start = {}
    for j,t in enumerate(STARTS):
        d = {}
        for k,tag in enumerate(DIRECTIONS):
            z,a = case[:,j,:,k],mult[:,j,k]
            n = (z==0).sum(0)
            d[tag] = dict(routes=n.tolist(),all_routes=int((a==0).sum()),roles=options(z,a),
                          full=classify(z),omitted=classify(c[:,j,:4,k,1:]))
        by_start[t] = dict(early=int(sum(u<t for u in DATES)),late=int(sum(u>=t for u in DATES)),tests=d)
    parts = {}
    for k,tag in enumerate(DIRECTIONS):
        z = c[:,:,:4,k,:]
        v = z[:,:,:,0]
        anchor = v[:,origin:origin+1,:]
        scoped = {}
        for axis,name in enumerate(('source','group','scope')):
            for key in sorted(set(t[axis] for t in DESIGNS)):
                scoped[key] = classify(v[[t[axis]==key for t in DESIGNS]])
        parts[tag] = dict(single=fragile(z),all_routes=fragile(c[:,:,4,k,:]),
                         by_route=[fragile(z[:,:,i,:]) for i in range(4)],by_dimension=scoped,
                         same_design=options(v,mult[:,:,k]),alternatives=movements(z[...,:1]),
                         if_omitted=movements(z[...,1:]),
                         robust_dates=(v==0).all(0).sum(0).tolist(),
                         date_with_any=int((v==0).any(2).all(0).sum()),
                         matched_changes=[int(((v==a)&(anchor==b)).sum())
                                          for a,b in product(range(2),repeat=2)],
                         tiny_exclusions=int(((v==1)&(h[:,:,:4,k,0]*30<.1)).sum()))
    def signs(x):
        down,up,any_change = np.moveaxis(x,-2,0)
        return dict(up_only=int(((down==1)&(up==0)).sum()),
                    down_only=int(((down==0)&(up==1)).sum()),
                    either=int(((down==0)&(up==0)).sum()),
                    opposite_ages_required=int(((down==1)&(up==1)&(any_change==0)).sum()),
                    excluded=int((any_change==1).sum()),undecided=int((x==2).any(-2).sum()))
    return dict(count=TRIALS,controls=288,fixed=fragile(fixed),starts=by_start,summary=parts,
                directions=signs(c[:,:,:4,:,:1]),deleted_directions=signs(c[:,:,:4,:,1:]))


def validate(c):
    pin()
    check_hashes(c,FILES)
    require(set(c)=={'sha256_lf','local_sha256','count','controls','fixed','starts','summary',
                     'directions','deleted_directions'} and c['count']==TRIALS==44344 and c['controls']==288
            and set(c['local_sha256'])=={'bounds.csv'} and
            len(c['local_sha256']['bounds.csv'])==64 and list(c['starts'])==STARTS
            and list(c['summary'])==DIRECTIONS,'Complete aggregate record')
    def tally(x,n):
        require(len(x)==3 and sum(x)==n and all(type(u) is int and 0<=u<=n for u in x),'Complete accounting')
    def checks(x,n):
        tally(x['full'],n)
        tally(x['deleted'],22*n)
        require(set(x)=={'full','deleted','reversed','any_reversal','one_only','most',
                         'omissions_with_reversals','peak_by_omission'} and
                0<=x['one_only']<=x['any_reversal']<=min(x['full'][1],x['reversed']) and
                x['reversed']<=x['deleted'][0] and 0<=x['most']<=22 and
                0<=x['omissions_with_reversals']<=22 and 0<=x['peak_by_omission']<=n,'Deletion counts')
    checks(c['fixed'],8)
    for j,tag in enumerate(DIRECTIONS):
        p = c['summary'][tag]
        checks(p['single'],512)
        checks(p['all_routes'],128)
        require(len(p['by_route'])==4 and sum(p['same_design'])==128 and
                sum(p['matched_changes'])<=512 and 0<=p['tiny_exclusions']<=p['single']['full'][1],
                'Cross-setting comparisons')
        for route in p['by_route']:
            checks(route,128)
        for part in p['by_dimension'].values():
            tally(part,256)
        for start,item in c['starts'].items():
            t = item['tests'][tag]
            tally(t['full'],32)
            tally(t['omitted'],704)
            require(item['early']==sum(z<start for z in DATES) and item['late']==22-item['early']
                    and 4<=item['late']<=18 and len(t['routes'])==4 and sum(t['routes'])==t['full'][0]
                    and len(t['roles'])==5 and sum(t['roles'])==8 and 0<=t['all_routes']<=8
                    and all(0<=a<=t['all_routes'] for a in t['routes']),'Calendar composition')
        for a,b in [('full','full'),('omitted','deleted')]:
            totals = np.array([s['tests'][tag][a] for s in c['starts'].values()]).sum(0)
            require(np.array_equal(totals,p['single'][b]) and
                    np.array_equal(totals,np.array([z[b] for z in p['by_route']]).sum(0)),
                    'Calendar matches route total')
        prior = [sum(a['route']==r and a['status'][j]=='possible' for a in read(old.OUT)['cases'])
                 for r in ROUTES]
        require(c['starts'][PRIOR]['tests'][tag]['routes']==prior,'Previous single-route findings')
    for key,num in [('directions',512),('deleted_directions',11264)]:
        if not c[key]['undecided']:
            require(sum(c[key].values())==num,'All mutually exclusive direction comparisons')
    return c


def run(study,v,dest):
    require(not dest.resolve().is_relative_to(ROOT),'Use a private destination')
    ledger = compute(study,v)
    result = dict(sha256_lf=fingerprints(FILES),**aggregate(ledger))
    return validate(finish(private_directory(dest),result,{'bounds.csv':ledger}))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    c = run(args.study,args.version,args.dest)
    if args.public:
        write_json(OUT,c)
    elif OUT.exists():
        require(c==read(OUT),'Fresh comparison and release agree')
    print(args.version,c['count'],c['directions'],c['deleted_directions'])
