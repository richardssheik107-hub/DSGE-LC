"""Validate all D branches, then separate predictable and unanticipated production changes."""
import argparse
from pathlib import Path

import numpy as np

from . import outlook_d as work, outlook_endpoints as endpoints
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,require,
                     rows,write_json)


OUT = VERIFY/'lc_evidence_outlook_d_matched_20261220.json'
FILES = list(dict.fromkeys([*work.FILES,*endpoints.FILES,endpoints.OUT,Path(__file__).resolve()]))
T = work.T
# Same zero gate used by the original decomposition. Only the last bit can distinguish
# masks 7 and 15. First verify all collateral pairs on the frozen branch, then suppress
# meaningless sign counts, keeping the actual numerical scores for both.
ZERO = 1e-10
NO_REMAINDER = (7,15)
WINDOW = slice(work.PLAN['bounds'][0]-3,work.PLAN['bounds'][1]-3+1)
INNOVATIONS = slice(WINDOW.start+1,WINDOW.stop)


def support(home=None):
    """Use only dates on the real panel. Simulated shocks and calendar values are never fitted."""
    prior = endpoints.prior
    actual = read(prior.OUT)
    survey = prior.validate(actual)
    combined = endpoints.validate(read(endpoints.OUT))
    active = prior.ACTIVE
    s,e = work.PLAN['bounds']
    require(prior.target.DATES[0]=='2020-01' and prior.target.DATES[s+1:e+1]==active
            and len(active)==T==29 and [x['month'] for x in survey['sources'][:T]]==active,
            'Do not shift the reporting month')
    selected = [r['month'] for r in survey['sources'][:T] if r['split']]
    require(selected==read(endpoints.clock.OUT)['cases'][0]['dates'] and len(selected)==25,'Release calendar')
    panels = {}
    for tag,dates in [('all',active),('split',selected)]:
        info = survey['stats'][tag]
        values = {key:info[key] for key in ('actual','plan','news')}
        close(values['actual'],values['plan']+values['news'],1e-10)
        require(combined['panels'][tag]['n']==info['n']==len(dates),'Matching support')
        panels[tag] = dict(dates=dates,indices=[active.index(t) for t in dates],**values)
    if home is not None:
        original = rows(home/'核算/clock.csv',actual['local_sha256']['clock.csv'])
        joint = rows(home/'双端归属/comparison.csv',combined['local_sha256']['comparison.csv'])
        require([r['month'] for r in original]==prior.DATES,'Complete release clock')
        usable = [r for r in original if r['status'] in ('point','range')]
        subset = [r for r in usable if int(r['early'])>0 and int(r['late'])>0
                  and r['released_after']=='True']
        require([r['month'] for r in usable]==active and [r['month'] for r in subset]==selected
                and [r['month'] for r in joint]==selected,'Double-checked date mask')
        for r,c in zip(subset,joint,strict=True):
            close(float(c['survey']),.5*(float(r['low'])+float(r['high'])),1e-12)
            close(float(c['actual']),float(r['actual_pct']),1e-12)
        for tag,records in [('all',usable),('split',subset)]:
            checked = prior.score(records)
            for key in ('actual','plan','news'):
                close(checked[key],panels[tag][key],1e-11)
    return panels


def angles(x,y,f):
    """Same centered denominator for each set of announced innovations within each history."""
    require(x.shape==y.shape and x.ndim==2 and f.shape==(len(x),16,x.shape[1]),'Panel dimensions')
    p = x-x.mean(axis=1,keepdims=True)
    q = y-y.mean(axis=1,keepdims=True)
    pred = f-f.mean(axis=-1,keepdims=True)
    surprise = q[:,None,:]-pred
    scale = np.linalg.norm(p,axis=1)*np.linalg.norm(q,axis=1)
    require(np.min(scale)>0 and np.isfinite(f).all(),'Defined path moments')
    a = np.sum(p[:,None,:]*pred,axis=2)/scale[:,None]
    b = np.sum(p[:,None,:]*surprise,axis=2)/scale[:,None]
    total = (p*q).sum(axis=1)/scale
    require(np.max(abs(a+b-total[:,None]))<1e-11 and np.max(abs(b[:,-1]))<1e-10,'Decomposition')
    return total,a,b


def summarize(k,x,y,pred,indices):
    """Mask completed monthly differences, then center within each retained sample."""
    ix = np.asarray(indices)
    require(ix.ndim==1 and len(ix)>=2 and ix.dtype.kind in 'iu' and np.all(np.diff(ix)>0)
            and ix[0]>=0 and ix[-1]<x.shape[1],'Ordered observation indices')
    total,a,b = angles(x[:,ix],y[:,ix],pred[:,:,ix])
    require(np.max(abs(b[:,NO_REMAINDER]))<ZERO and np.max(abs(a[:,:8]-a[:,8:]))<ZERO
            and np.max(abs(b[:,:8]-b[:,8:]))<ZERO,'Collateral must be irrelevant on this branch')
    stats = dict(arm=k,n=len(total),changes=len(ix),median=float(np.median(total)),mean=float(total.mean()),
                 low=float(total.min()),high=float(total.max()),positive=int((total>0).sum()))
    results = []
    for i in range(16):
        results.append(dict(arm=k,mask=i,forecast=float(a[:,i].mean()),deviation=float(b[:,i].mean()),
                            median_forecast=float(np.median(a[:,i])),median_deviation=float(np.median(b[:,i])),
                            pos_forecast=int((a[:,i]>0).sum()),
                            pos_deviation=None if i in NO_REMAINDER else int((b[:,i]>0).sum()),
                            max_abs_deviation=float(np.max(abs(b[:,i])))))
    detail = [dict(arm=k,pair=j,total=float(v),prior=float(a[j,0]),rest=float(b[j,0])) for j,v in enumerate(total)]
    return stats,results,detail


def arm(folder,idx,k,eps,expected,parents,calendar):
    pred = np.empty((256,16,T))
    x,y = np.empty((2,256,T))
    peak,error,parity = 0.,0.,0.
    shocks = np.empty((256,T),dtype=int)
    rows = np.arange(T)
    q = np.empty((256,T,16))
    for i in range(256):
        f = folder/f'a{k}_{i:03d}.npz'
        require(digest(f)==idx['parts'][f.name],'Replayed file')
        with np.load(f,allow_pickle=False) as data:
            x[i],y[i],pred[i],shocks[i],q[i] = (data[v] for v in ('x','y','f','signs','branches'))
            require(str(data['parent'])==parents[f'paired{k:02d}_0_{i:04d}']['history'],'Original D history')
            require(np.isfinite([float(data['original']),float(data['error'])]).all(),'Replay errors')
            peak = max(peak,float(data['original']))
            error = max(error,float(data['error']))
        require(np.array_equal(shocks[i],expected[i]),'Shared innovations')
        require(np.max(abs(q[i,rows,shocks[i]]-y[i]))<1e-12,'Actual branch')
    w = work.replay.rc.e.walsh(eps)
    basis = work.replay.rc.e.TERMS
    coeff = (q@w/16)*w[shocks]
    theta = np.array([[set(s).issubset(i for i in range(4) if (m>>i)&1)
                       for s in basis] for m in range(16)])
    implied = np.swapaxes(coeff@theta.T,1,2)
    parity = float(np.max(abs(pred-implied)))
    require(parity<1e-12,'Direct signs vs Walsh')
    contrast = float(np.max(abs(q[:,:,::2]-q[:,:,1::2])))
    require(contrast<=work.PLAN['state_tolerance'],'Collateral-only output contrast')
    parts = {}
    for name,sample in calendar.items():
        g,t,m = summarize(k,x,y,pred,sample['indices'])
        if name=='all':
            g.update(peak=peak,error=error,parity=parity,collateral=contrast)
        parts[name] = g,t,m
    return parts


def validate_grid(groups,table,dates,whole):
    require([s['arm'] for s in groups]==list(range(7))
            and [(a['arm'],a['mask']) for a in table]==[(i,j) for i in range(7) for j in range(16)],'Full grid')
    for k,g in enumerate(groups):
        require(g['n']==256 and g['changes']==len(dates) and -1<=g['low']<=g['median']<=g['high']<=1
                and g['low']<=g['mean']<=g['high'] and 0<=g['positive']<=256,'Validation domain')
        if whole:
            require(0<=g['peak']<=work.PLAN['raw_tolerance'] and 0<=g['error']<=work.PLAN['state_tolerance']
                    and 0<=g['parity']<1e-12 and 0<=g['collateral']<=work.PLAN['state_tolerance'],'Replay checks')
        for row in table[k*16:k*16+16]:
            close(row['forecast']+row['deviation'],g['mean'],1e-11)
            require(0<=row['pos_forecast']<=g['n'] and np.isfinite(row['max_abs_deviation'])
                    and abs(row['deviation'])<=row['max_abs_deviation']+1e-14 and
                    abs(row['median_deviation'])<=row['max_abs_deviation']+1e-14,'Reported score range')
            if row['mask'] in NO_REMAINDER:
                require(row['pos_deviation'] is None and row['max_abs_deviation']<ZERO,'No residual signs')
            else:
                require(row['pos_deviation'] is not None and 0<=row['pos_deviation']<=g['n'],'Sign counts')
            if row['mask']>=8:
                ref = table[k*16+row['mask']-8]
                for key in ('forecast','deviation','median_forecast','median_deviation','max_abs_deviation'):
                    close(row[key],ref[key],ZERO)


def validate(v):
    check_hashes(v,FILES)
    prev = work.same.validate(read(work.same.OUT))
    require(prev['accepted'] and prev['archive']==v['parent'] and prev['D']==v['weights']
            and v['weights']==work.PLAN['weights'],'Original D')
    labels = ['+'.join(s for j,s in enumerate(work.PLAN['known']) if i>>j&1) or 'prior' for i in range(16)]
    require(v['labels']==labels and v['zero']==ZERO and v['support']==support(),'Date or information mask')
    for tag,grid in [('all',v),('split',v['split'])]:
        validate_grid(grid['arms'],grid['table'],v['support'][tag]['dates'],tag=='all')
    return v


def run(base,old,folder,out):
    sig = fingerprints(FILES)
    prior = work.same.validate(read(work.same.OUT))
    d = read(folder/'design.json')
    check_hashes(d,work.FILES)
    idx = read(folder/'index.json')
    parent = old/'同路径比较/index.json'
    require(d['plan']==work.PLAN and idx['source']==digest(folder/'design.json') and len(idx['parts'])==1792
            and prior['archive']==d['source']==digest(parent),'Parent')
    parents = read(parent)['parts']
    model,meta = work.turn_fit.load(base,old)
    work.same.suite.replay.check_model(model,meta)
    _,labels = work.projections(model.eps)
    calendar = support(folder.parent/'产量预期')
    grids = {k:dict(arms=[],table=[]) for k in calendar}
    detail = {k:[] for k in calendar}
    expected = np.random.default_rng(work.PLAN['seed']).integers(16,size=(256,66))[:,INNOVATIONS]
    for k in range(7):
        for key,(g,t,m) in arm(folder,idx,k,model.eps,expected,parents,calendar).items():
            grids[key]['arms'].append(g)
            grids[key]['table'].extend(t)
            detail[key].extend(m)
    v = validate(dict(sha256_lf=sig,parent=d['source'],weights=meta['weights'],archive=digest(folder/'index.json'),
                      **grids['all'],split=grids['split'],support=calendar,zero=ZERO,labels=labels))
    tables = {}
    for key,prefix in [('all',''),('split','split_')]:
        tables[prefix+'groups.csv'] = grids[key]['arms']
        tables[prefix+'information.csv'] = grids[key]['table']
        tables[prefix+'history.csv'] = detail[key]
    return finish(private_directory(out),v,tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for n in ('base','old','folder','out'):
        cli.add_argument('--'+n,type=Path)
    cli.add_argument('--publish',action='store_true')
    opts = vars(cli.parse_args())
    publish = opts.pop('publish')
    if any(opts.values()):
        require(all(opts.values()),'Original files required')
        v = run(**opts)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Local run required')
        v = validate(read(OUT))
    print('Matched paths times months',sum(g['n']*g['changes'] for g in v['split']['arms']))
    print(sum(x['n']*x['changes'] for x in v['arms']),max(x['error'] for x in v['arms']))
