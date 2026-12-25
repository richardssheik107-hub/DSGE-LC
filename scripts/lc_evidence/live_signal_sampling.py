"""#423. Exact suffix filter and pure-signal resampling diagnostics, no economic decisions."""
import argparse
from pathlib import Path
import numpy as np

from . import live_replay_data as data
from .record import (ROOT,VERIFY,read,rows,require,digest,private_directory,finish,
                     write_json,fingerprints,check_hashes,months)

DOC = ROOT/'references/lc_evidence_live_signal_sampling_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
TOL = P['tolerance']
ORIGINAL = ROOT/'references/lc_evidence_live_filter_20261225.json'
F = read(ORIGINAL)
FILTER = VERIFY/ORIGINAL.name
REV = VERIFY/'lc_evidence_live_revision_20261225.json'
FILES = list(dict.fromkeys([DOC,ORIGINAL,FILTER,REV,*data.FILES,
         Path(__file__).resolve(),Path(__file__).with_name('live_filter.py')]))
DIGITS = np.arange(8)
# Radix eight; the low digit is newest.
CODES = np.arange(512)
A,M,J = [(2*((CODES//b)%2)-1).astype(float) for b in (4,2,1)]
A1,M1,J1 = [v[CODES//8] for v in (A,M,J)]
A2 = A[CODES//64]
BASIS = np.column_stack([A,M,J,A*M,A*J,M*J,A*M*J,A1,M1,J1,A*A1,(2*A+A1)/4,A2])
FEATURES = 'A M J AM AJ MJ AMJ prior_A prior_M prior_J A_prior queued prior2_A'.split()
METHODS = ('history','stratified','latest')


def law(obs, scale, sd):
    """Every mass is relative; months 1 and 2 carry cost information only."""
    require(obs.shape==(16,2) and np.isfinite(obs).all() and min(*scale,*sd)>0., 'Original calendar')
    za = (scale[0]*(A+2*A1+A2)/4-obs[:,0,None])/sd[0]
    za[:2] = 0.
    zm = (scale[1]*M-obs[:,1,None])/sd[1]
    d = -.5*(za**2+zm**2)
    w = np.exp(d-d.max(1,keepdims=True))
    require(w.min()>0., 'Positive finite weights')
    return w


def exact(lik):
    """Exact marginal over last min(k,3) letters, summing out older history before prediction."""
    answer = []
    p = np.ones(1)
    for r in lik:
        mass = np.repeat(p,8)*r[:8*len(p)]
        full = np.zeros(512)
        full[:len(mass)] = mass/mass.sum()
        answer.append(full)
        p = full.reshape(8,64).sum(0) if len(mass)==512 else full[:len(mass)]
    return np.stack(answer)


def enumerate_check(obs,scale,sd,truth):
    """Independent entire binary demand histories; scalar cost posterior and fair construction."""
    cp = 1./(1.+np.exp(-2.*scale[1]*obs[:,1]/sd[1]**2))
    peak = 0.
    for k in range(1,17):
        bits = (np.arange(2**k)[:,None] >> np.arange(k-1,-1,-1))&1
        sign = 2.*bits-1.
        y = (sign[:,2:]+2.*sign[:,1:-1]+sign[:,:-2])*scale[0]/4.
        residual = (y-obs[2:k,0])/sd[0]
        w = np.exp(-.5*(residual**2).sum(1))
        l = min(k,3)
        key = bits[:,-l:]@(2**np.arange(l-1,-1,-1))
        q = np.bincount(key,w/w.sum(),minlength=2**l)
        v = np.arange(8**l)
        demand = np.zeros_like(v)
        factors = np.ones_like(v,dtype=float)
        for j in range(l):
            digit = v//(8**j)%8
            demand += (digit//4)*(2**j)
            factors *= .5*np.where(digit&2,cp[k-j-1],1.-cp[k-j-1])
        expected = q[demand]*factors
        peak = max(peak,float(np.max(abs(truth[k-1,v]-expected))))
        require(abs(truth[k-1].sum()-1.)<TOL and not truth[k-1,8**l:].any(), 'Suffix support')
    require(peak<TOL, 'Direct enumeration and suffix recursion disagree')
    return peak


def draw(paths,weights,offsets,kind):
    """Batched sampling. Each merged prefix occupies its first row; duplicates have zero weight."""
    require(kind in METHODS and paths.shape==weights.shape and paths.shape[1]%8==0,
            'Balanced siblings')
    batch,count = paths.shape
    n = count//8
    require(offsets.shape==(batch,n if kind=='stratified' else 1) and
            (offsets>=0).all() and (offsets<1.).all() and (weights>=0.).all() and
            np.max(abs(weights.sum(1)-1))<TOL, 'Valid strata')
    if kind=='latest':
        paths, weights = (v.reshape(batch,n,8).transpose(0,2,1).reshape(batch,count)
                          for v in (paths,weights))
    edge = np.cumsum(weights,axis=1)
    np.clip(edge,0.,1.,out=edge)
    edge[:,-1] = 1.
    grid = (np.arange(n)+offsets)/n
    ix = np.stack([np.searchsorted(e,u,side='right') for e,u in zip(edge,grid,strict=True)])
    require(np.take_along_axis(weights,ix,axis=1).min()>0., 'Positive selected mass')
    return np.sort(np.take_along_axis(paths,ix,axis=1),axis=1)


def suffix(keys,weights):
    k = (keys%512)+512*np.arange(len(keys))[:,None]
    return np.bincount(k.ravel(),weights.ravel(),minlength=len(keys)*512).reshape(-1,512)


def metrics(sample,reference):
    diff = sample-reference
    err = diff@BASIS
    tv = np.stack([abs(diff.reshape(len(diff),-1,k).sum(1)).sum(1)*.5 for k in (8,64,512)],axis=1)
    return np.column_stack([err,tv])


def simulate(lik,truth,n,seeds,kind,trace=False,stop=None):
    """Keep whole histories for order and multiplicity, and use suffixes for the signal law only."""
    require(stop is None or 1<=stop<=15, 'Original failure time')
    b = len(seeds)
    dim = n if kind=='stratified' else 1
    offsets = np.stack([np.random.default_rng(seed).random((15,dim)) for seed in seeds])
    paths = np.zeros((b,n),dtype=np.int64)
    records, book = [],[]
    for k in range(16):
        # Multiplicity of each distinct prefix on its first occurrence.
        first = np.column_stack([np.ones(b,dtype=bool),np.diff(paths,axis=1)!=0])
        starts = np.where(first,np.arange(n),n)
        end = np.minimum.accumulate(starts[:,::-1],axis=1)[:,::-1]
        count = np.where(first,np.diff(end,axis=1,append=n),0)
        require(np.all(count.sum(1)==n),'Merge conservation')
        children = (8*paths[:,:,None]+DIGITS).reshape(b,n*8)
        probs = np.repeat(count,8,axis=1)*lik[k,children%512]
        probs /= probs.sum(1,keepdims=True)
        before = suffix(children,probs)
        pre = metrics(before,truth[k])
        if trace:
            require(b==1, 'Single archived trace')
            line = dict(parents=int(first.sum()),ess=float(1./(probs[0]@probs[0])),
                        pre=pre[0],choices={})
            book.append(line)
        if k==15:
            break
        paths = draw(children,probs,offsets[:,k],kind)
        after = suffix(paths,np.full(paths.shape,1./n))
        post = metrics(after,truth[k])
        jump = metrics(after,before)
        letters = after.reshape(b,64,8).sum(1)
        nj = letters[:,::2].sum(1)
        extra = np.stack([(letters>0).sum(1),(nj==0.)|(nj==1.),letters.max(1),(nj<=.25)|(nj>=.75)],axis=1)
        records.append(np.column_stack((pre,post,jump,extra)))
        if trace:
            code,num = np.unique(paths[0],return_counts=True)
            line['choices'] = {format(x,f'0{k+1}o'):int(q) for x,q in zip(code,num,strict=True)}
        if k+1==stop:
            break
    return np.stack(records,axis=1),book


def aggregate(v):
    """Equal seed/date weights on draw months 2..15 or the explicitly truncated prefix."""
    z = v[:,1:]
    require(z.shape[1]>=2, 'Two complete lag windows')
    out = {}
    for j,name in enumerate(('pre','post','draw')):
        part = z[:,:,16*j:16*(j+1)]
        for h,feature in enumerate(FEATURES):
            out[name+'_'+feature] = np.sqrt(np.mean(part[:,int(h==12):,h]**2,axis=1))
        for l in (1,2,3):
            out[f'{name}_tv{l}'] = part[:,int(l==3):,12+l].mean(1)
    for k,label in enumerate(('letters','unanimous_J','max_mass','skew_J')):
        out[label] = z[:,:,48+k].mean(1)
    return out


def pooled(measures):
    rms = {s+'_'+x for s in ('pre','post','draw') for x in FEATURES}
    return {k:float(np.sqrt(np.mean(v**2)) if k in rms else v.mean()) for k,v in measures.items()}


def private_record(row):
    names = [stage+'_'+label for stage in ('pre','post','draw')
             for label in FEATURES+['tv1','tv2','tv3']]+['letters','unanimous_J','max_mass','skew_J']
    return dict(zip(names,row,strict=True))

def inputs(study,version):
    levels,demand,cost = data.source(study,second=version=='B')
    panel = data.combine(levels,data.residuals(demand,cost))
    require([v['month'] for v in panel]==months('2024-05','2025-09'), 'Panel dates')
    obs = np.asarray([[v['material_622'],v['composite']] for v in panel[1:]])
    d = data.certificate('live_demand')
    m = data.certificate('emp_costscale')['settings']['composite']['sigma']
    [p] = [x for x in d['comparisons'] if x['mode']=='calendar' and x['start']=='2020-01'
           and x['name']=='material_622']
    scale,sd = (d['scales']['material_622'],m),(p['residual_sd'],m)
    root = study/'实据校核_20261225'
    division = 5 if version=='A' else 4
    archive = root/('双标尺'+version)/str(6%division)/'p006.json'
    rec = read(archive)
    require(rec['id']==6 and rec['ok'] and rec['artifact']==digest(archive.with_suffix('.npz')),
            'Case 6 metadata and original witness')
    require(rec['settings']==[0,'none','composite','material_622'] and
            rec['volatility'][:2]==list(scale) and abs(p['sigma']-scale[0])<TOL, 'Case 6 scales')
    src = root/('信息截止复核'+version)
    require(read(src/'audit.json')==read(FILTER), 'Certified upstream')
    return src,obs,scale,sd


def archived(src,lik,truth):
    cases,details,final = [],[],[]
    cert = read(FILTER)
    earlier = read(REV)
    require(earlier['sha256_lf'][FILTER.relative_to(ROOT).as_posix()]==digest(FILTER,True),
            'Frozen chronological filter and revision evidence')
    for c in cert['cases']:
        i = c['index']
        folder = src/f'c{i}'
        stuff = {k:rows(folder/k,v) for k,v in c['local_sha256'].items() if k!='forecast.csv'}
        for j,r in enumerate(c['panels']):
            n,seed = F['designs'][j]
            require([n,seed]==[r['size'],r['seed']] and r['trial']==j,'Archived design')
            end = r['failure'] or 15
            trace = [x for x in stuff['filter.csv'] if int(x['trial'])==j]
            chosen = [x for x in stuff['prefix.csv'] if int(x['trial'])==j]
            prev = earlier['cases'][i]['trials'][j]
            require(r['failure']==prev['stop'] and len(chosen)==prev['paths'] and
                    r['complete']==prev['complete'] and len(trace)==r['decision_months'] and
                    all(1<=int(x['step'])<=end for x in chosen),'Registered #420 support')
            v,book = simulate(lik,truth,n,[seed],'history',True,r['failure'])
            require(len(book)==len(trace) and v.shape[1]==end,'No extrapolation on interrupted traces')
            tags = dict(case=i,trial=j)
            err = 0.
            for k,line in enumerate(trace,1):
                prior = book[k-1]
                err = max(err,abs(float(line['ess'])-prior['ess']))
                require(int(line['step'])==k and int(line['parents'])==prior['parents'] and err<TOL,
                        'Calendar, parent count and ESS')
                if k==16:
                    final.append(dict(**tags,**dict(zip(FEATURES+['tv1','tv2','tv3'],prior['pre'],strict=True))))
                    continue
                take = [x for x in chosen if int(x['step'])==k]
                rejected = [x for x in take if int(x['failed'])]
                require(prior['choices']=={x['path']:int(x['particles']) for x in take} and
                        len(take)==len(prior['choices'])==int(line['selected']) and
                        len(rejected)==int(line['rejected']) and bool(rejected)==(r['failure']==k) and
                        sum(int(x['particles']) for x in rejected)==int(line['lost']), 'Full particle archive')
                details.append(dict(**tags,step=k,failed=int(bool(rejected)),**private_record(v[0,k-1])))
            cases.append(dict(**tags,n=n,seed=seed,stop=r['failure'],draws=end,comparable=end-1,
                              prefixes=len(chosen),ess_error=err,metrics=pooled(aggregate(v[:,:end]))))
    require(len(cases)==6 and len(final)==3, 'All scheduled attempts and September checks')
    return cases,details,final


def monte_carlo(lik,truth):
    result,tab = [],[]
    seeds = range(P['first_seed'],P['first_seed']+P['repeats'])
    for n in P['sizes']:
        for method in METHODS:
            v,_ = simulate(lik,truth,n,seeds,method)
            measures = aggregate(v)
            if method=='history':
                original = measures
            summary = pooled(measures)
            dispersion = {}
            for key in ('post_tv1','post_tv2','post_tv3','post_A','post_M','post_J','post_queued',
                        'post_A_prior','post_prior_A','post_AM','post_AJ','post_MJ','unanimous_J'):
                vals,base = measures[key],original[key]
                dispersion[key] = dict(q=np.quantile(vals,[.1,.5,.9]).tolist(),
                                       better=int(sum(vals<base-TOL)),worse=int(sum(vals>base+TOL)))
            result.append(dict(size=n,method=method,stats=summary,dispersion=dispersion))
            for j,seed in enumerate(seeds):
                tab.append(dict(size=n,method=method,seed=seed,**{k:a[j] for k,a in measures.items()}))
            print(n,method,'tv1/tv2/pipeline/J/unanimity',
                  *(round(summary[k],4) for k in ('post_tv1','post_tv2','post_queued','post_J','unanimous_J')),
                  flush=True)
    return result,tab


def validate(obj):
    check_hashes(obj,FILES)
    require(obj['id']==423 and obj['matched'] and obj['seeds']==P['repeats'] and
            obj['exact_error']<TOL and tuple(P['methods'])==METHODS,'Fixed design')
    require([(p['size'],p['method']) for p in obj['simulation']]==
            [(n,m) for n in P['sizes'] for m in METHODS], 'Full grid')
    for p in obj['simulation']:
        x = p['stats']
        require(x['pre_J']<TOL and abs(x['draw_J']-x['post_J'])<TOL and
                1<=x['letters']<=8 and 0<=x['unanimous_J']<=1 and
                all(0<=x[f'{h}_tv{j}']<=1.+TOL for h in ('pre','post','draw') for j in range(1,4)) and
                all(np.isfinite(y) and y>=0. for y in x.values()), 'Feasible probabilities and residuals')
    for trial,r in zip(obj['archive'],[a for c in read(FILTER)['cases'] for a in c['panels']],strict=True):
        require(trial['stop']==r['failure'] and trial['draws']==(r['failure'] or 15) and
                trial['comparable']==trial['draws']-1 and trial['seed']==r['seed'] and
                trial['n']==r['size'] and trial['ess_error']<TOL, 'Archive limits')
    return obj


def run(study,dest,version,match,publish):
    require(not dest.resolve().is_relative_to(ROOT) and not dest.exists(),'New private directory')
    require(tuple(P['methods'])==METHODS and version in ['A','B'],'Precommitted design')
    require((version=='B')==bool(match) and (not publish or match),'Independent B review')
    src,obs,scale,sd = inputs(study,version)
    lik = law(obs,scale,sd)
    truth = exact(lik)
    peak = enumerate_check(obs,scale,sd,truth)
    archive,trace,tail = archived(src,lik,truth)
    grid,tab = monte_carlo(lik,truth)
    ref = [dict(step=k+1,suffix=format(i,f'0{min(k+1,3)}o'),weight=p)
           for k,w in enumerate(truth) for i,p in enumerate(w) if p>0.]
    result = dict(id=423,sha256_lf=fingerprints(FILES),archive=archive,simulation=grid,
                  exact_error=peak,seeds=P['repeats'])
    private_directory(dest)
    saved = finish(dest,result,{'exact.csv':ref,'archive.csv':trace,'last.csv':tail,'repeats.csv':tab})
    if match:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==saved and
                all(digest(match/k)==v for k,v in saved['local_sha256'].items()), 'A/B differ')
        final = validate(dict(**saved,matched=True))
        if publish:
            write_json(OUT,final)
    return saved


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    run(args.study,args.dest,args.version,args.match,args.public)
