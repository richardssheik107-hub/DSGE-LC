"""Common transition versus random fluctuations in the B stock experiment."""
import argparse
from pathlib import Path

import numpy as np

from . import carry_suffix_check as suffix, lead_test_paths as linear
from .record import HERE, VERIFY, digest, check_hashes, finish, fingerprints, private_directory, read, require, write_json

SPEC = HERE/'transition_split_scope.json'
PLAN = read(SPEC)
FILES = list(dict.fromkeys([*suffix.FILES,suffix.OUT,*linear.FILES,linear.OUT,SPEC,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_transition_split_20261220.json'
path,ra = suffix.path,suffix.ra


def histories(folder,idx):
    result = np.full((7,12,256,69,2),np.nan)
    code = digest(Path(path.__file__))
    for mode,arm,g,pair,group,tape in path.jobs(idx['rules']):
        if mode!='strata':
            continue
        prefix = idx['cases'][f'{arm}_{pair}']
        _,a,st = ra.block(folder,idx['parts'],mode,arm,g,group,tape,code,prefix)
        require(st['failed']==0,'Failed strata cannot be used')
        z = ra.au.table(a)
        ix = slice(group*6,group*6+6)
        require(np.isnan(result[arm,ix,pair]).all(),'Duplicate cell')
        for j,k in enumerate(('P','Q')):
            result[arm,ix,pair,:3,j] = prefix['levels'][k]
            result[arm,ix,pair,3:,j] = z[k].reshape(tape.shape)
    require(np.isfinite(result).all() and np.all(result>0),'Balanced positive measurements')
    return result


def products(changes):
    """Time-centered path Gram, plus all ordered cross-panel products."""
    m,n,t,k = changes.shape
    require(m>=3 and n>0 and k==2 and t>=2 and np.isfinite(changes).all(),'Shape')
    x = changes-changes.mean(axis=2,keepdims=True)
    s = x.mean(axis=1)
    own = np.einsum('mnti,mntj->mij',x,x)/(n*(t-1))
    pair = np.einsum('mti,ltj->mlij',s,s)/(t-1)
    return own,pair


def components(own,pair):
    m = len(own)
    require(m>=2 and pair.shape==(m,m,2,2),'Cross panels')
    masks = ~np.eye(m,dtype=bool)
    total = own.mean(axis=0)
    transition = pair[masks].mean(axis=0)
    noise = total-transition
    # Half the product matrix of the differences of two independent histories.
    alt = (own[:,None]+own[None,:]-pair-pair.swapaxes(-2,-1))[masks].mean(axis=0)/2
    require(np.max(abs(alt-noise))<1e-15 and np.min(np.diag(total))>0 and
            np.min(np.diag(noise))>0,'Variance or identity')
    scale = np.sqrt(total[0,0]*total[1,1])
    d = {}
    for name,a in [('total',total),('common',transition),('scatter',noise)]:
        d[name] = float(a[0,1]/scale)
        d[name+'_cov'] = float(a[0,1])
        d[name+'_p'] = float(a[0,0])
        d[name+'_q'] = float(a[1,1])
    d['scatter_corr'] = float(noise[0,1]/np.sqrt(noise[0,0]*noise[1,1]))
    return d


def jackknife(own,pair):
    m = len(own)
    require(m>=3,'Jackknife needs at least three independent panels')
    point = components(own,pair)
    leave = []
    for i in range(m):
        keep = np.arange(m)!=i
        leave.append(components(own[keep],pair[keep][:,keep]))
    return point,leave


def se(rows,key):
    x = np.array([r[key] for r in rows])
    return float(x.std(ddof=0)*np.sqrt(len(x)-1))


def joint_windows(levels,targets):
    """Use the same two calendars as 35b, omitting only the change across windows."""
    pair = []
    variances = []
    values = np.log(levels.reshape(-1,69,2))
    for lo,hi in [(0,34),(34,69)]:
        x = values[:,lo:hi]
        pair.append(linear.metrics(x))
        variances.append(np.var(np.diff(x,axis=1),axis=1,ddof=1))
    flags = linear.flags(pair,targets)
    r = (targets[1]['sd'][1]/targets[0]['sd'][1])**2
    ratio = variances[1][:,1]/variances[0][:,1]
    flags['contraction'] = ratio<=r
    flags['wide_contraction'] = flags['wide'] & flags['contraction']
    flags['all'] = flags['wide_timing'] & flags['contraction']
    flags['amplitude'] = np.all(variances[1]>=np.square(targets[1]['sd']),axis=1)
    # The opposite sign pattern is informative about the direction of the transition.
    flags['reverse'] = (pair[0][:,0]>0) & (pair[1][:,0]<0)
    return dict(early=float(np.median(pair[0][:,0])),late=float(np.median(pair[1][:,0])),
                variance_ratio=float(np.median(ratio)),ratio_target=r,
                sd_price=float(np.median(np.sqrt(variances[1][:,0]))),
                sd_output=float(np.median(np.sqrt(variances[1][:,1]))),
                counts={k:int(q.sum()) for k,q in flags.items()})


def evaluate(values,ref):
    table,detail = [],[]
    for lo,hi in PLAN['windows']:
        for arm,levels in enumerate(values):
            d = np.diff(np.log(levels[:,:,lo:hi+1]),axis=2)
            point,leave = jackknife(*products(d))
            if arm==0:
                first,subsets = point,leave
            for row,baseline in zip([point]+leave,[first]+subsets,strict=True):
                for k in ('total_cov','common_cov','scatter_cov','scatter_corr'):
                    row['change_'+k] = row[k]-baseline[k]
            c = np.moveaxis(d.reshape(-1,hi-lo,2),-1,0)
            med = np.median(ra.corr(*c))
            require(abs(point['total_cov']-ra.cov(*c).mean())<1e-15 and
                    abs(point['total_cov']/point['total_q']-next(
                        w['ratio'] for w in ref['main'][arm]['windows'] if (w['lo'],w['hi'])==(lo,hi)))<1e-10,
                    'Same levels and covariance convention')
            case = dict(arm=arm,ratio=PLAN['arms'][arm],lo=lo,hi=hi)
            table.append(dict(**case,median=float(med),**point,
                              mcse={k:se(leave,k) for k in point},min_scatter=min(u['scatter_corr'] for u in leave),
                              max_scatter=max(u['scatter_corr'] for u in leave)))
            detail.extend(dict(**case,omit=j,**u) for j,u in enumerate(leave))
    return table,detail


def validate(v):
    check_hashes(v,FILES)
    ref = suffix.validate(read(suffix.OUT))
    require(ref['grid']==PLAN['arms'] and all(r['random'] for r in ref['main'])
            and v['signature']==ref['signature'] and v['policy']==ref['policy'] and
            v['stress_failed']==ref['failed'] and v['reps']==PLAN['reps']==12,'Unchanged panel')
    require(len(v['rows'])==42 and {(q['lo'],q['hi'],q['arm']) for q in v['rows']}==
            {(lo,hi,arm) for lo,hi in PLAN['windows'] for arm in range(7)},'Windows')
    for row in v['rows']:
        refrow = ref['main'][row['arm']]
        a = next(x for x in refrow['windows'] if (x['lo'],x['hi'])==(row['lo'],row['hi']))
        require(abs(row['median']-a['median'])<1e-12 and a['n']==3072 and row['ratio']==refrow['ratio']
                and abs(row['total_cov']/row['total_q']-a['ratio'])<1e-10,'Original comparison')
        for k in ('','_cov','_p','_q'):
            require(abs(row['total'+k]-row['common'+k]-row['scatter'+k])<1e-13,'Additivity')
        for k in ('total','scatter'):
            require(min(row[k+u] for u in ('_p','_q'))>0,'Nondegenerate')
        scale = np.sqrt(row['total_p']*row['total_q'])
        for k in ('total','common','scatter'):
            require(abs(row[k]-row[k+'_cov']/scale)<1e-12,'Common normalization')
        require(abs(row['scatter_corr'])<=1+1e-12 and abs(row['total'])<=1+1e-12 and
                abs(row['scatter_corr']-row['scatter_cov']/np.sqrt(row['scatter_p']*row['scatter_q']))<1e-12
                and all(np.isfinite(y) and y>=0 for y in row['mcse'].values()),'Scales and MCSE')
        other = next(r for r in v['rows'] if r['lo']==row['lo'] and r['hi']==row['hi'] and r['arm']==0)
        for k in ('total_cov','common_cov','scatter_cov','scatter_corr'):
            require(abs(row['change_'+k]-(row[k]-other[k]))<1e-15,'Matched difference')
    require(len(v['joint'])==7,'Paired windows')
    targets = read(linear.OUT)['summary']['targets']
    for j,z in enumerate(v['joint']):
        late = next(row for row in v['rows'] if row['lo']==34 and row['arm']==j)
        c = z['counts']
        require(abs(z['late']-late['median'])<1e-12 and z['arm']==j and z['ratio']==PLAN['arms'][j]
                and abs(z['ratio_target']-(targets[1]['sd'][1]/targets[0]['sd'][1])**2)<1e-15,
                'Same market and simulation window')
        require(all(0<=y<=3072 for y in c.values()) and c['all']<=c['wide_timing']<=c['wide']<=c['switch']
                and c['all']<=c['wide_contraction']<=min(c['wide'],c['contraction'])
                and c['wide']<=c['late_at_least']<=c['late_positive'] and c['switch']+c['reverse']<=3072,
                'Nested event counts')
    return v


def run(folder,out):
    sig = fingerprints(FILES)
    ref = suffix.validate(read(suffix.OUT))
    require(digest(folder/'index.json')==ref['signature'] and all(x['random'] for x in ref['main']),
            'Entire random panel required')
    idx = read(folder/'index.json')
    check_hashes(idx,path.FILES)
    a = histories(folder,idx)
    table,leaves = evaluate(a,ref)
    targets = read(linear.OUT)['summary']['targets']
    joint = [dict(arm=i,ratio=PLAN['arms'][i],**joint_windows(levels,targets)) for i,levels in enumerate(a)]
    record = validate(dict(sha256_lf=sig,joint=joint,signature=ref['signature'],policy=ref['policy'],
                           stress_failed=ref['failed'],reps=len(a[0]),rows=table))
    flattened = [{**{k:v for k,v in row.items() if k!='mcse'},**{'se_'+k:v for k,v in row['mcse'].items()}}
                 for row in table]
    counts = [{**{k:v for k,v in row.items() if k!='counts'},**row['counts']} for row in joint]
    return finish(private_directory(out),record,{'split.csv':flattened,'jackknife.csv':leaves,'joint.csv':counts})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--publish',action='store_true')
    args = vars(p.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Archive and result folders')
        rec = run(**args)
        if publish:
            write_json(OUT,rec)
    else:
        require(not publish,'Public check only')
        rec = validate(read(OUT))
    print([(r['ratio'],r['total'],r['common'],r['scatter_corr']) for r in rec['rows'] if r['lo']==0 and r['hi']==34])
