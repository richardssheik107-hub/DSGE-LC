"""Separate spot, expected spot, and premium contributions to the schedule effects."""
import argparse
from pathlib import Path

import numpy as np

from . import live_expansion_net as net
from .live_paired_public import redact, blocked, seal
from .record import (ROOT,VERIFY,check_hashes,read,rows,require,digest,months,
                     private_directory,fingerprints,write_json,finish)

DOC = ROOT/'references/lc_evidence_live_contract_effect_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*net.FILES,net.OUT,DOC,Path(__file__).resolve()]
scale,ref,src = net.p,net.ref,net.src
same = net.same
COLS = ['spot','basis','forward','expected','wedge','premium_spot','premium_parent','premium_level']
BIND = ['owned_sc','owned_mica','owned_salt','toll_sc','toll_mica','toll_salt',
        'debt_D','inv']


def market(panel,spot,quote):
    """Rank-10 contract repricing, old two-month quote observed, not priced by the model."""
    a,b = panel[2:-1],panel[3:]
    require([r['code2'] for r in a]==[r['code1'] for r in b],'Same contract across dates')
    col = lambda rr,k:np.log([r[k] for r in rr])
    pi = col(b,'cpi')-col(a,'cpi')
    y = col(b,spot)-col(a,spot)-pi
    basis = col(b,quote+'1')-col(b,spot)
    previous = col(a,quote+'2')-col(a,spot)
    new = col(b,quote+'1')-col(a,quote+'2')-pi
    same(y+basis-previous,new)
    return np.column_stack([y,basis,new,previous])


def pricing(t,v,now):
    x = t.s[None]
    z = t.allocation(x,v[0])
    m = t.m
    states = t.move(x,z)[0]
    err,room = src.check.parent(t,x,z,states,v[1],False)
    require(min(room.values())>0. and all(a<=src.check.threshold(k) for k,a in err.items()),
            'Conditional budget and pricing')
    future = m.successors(x,z)[0]
    same(future[1::2],states)
    y = t.allocation(future,np.repeat(v[1],2,axis=0))['spot']
    require(y.shape==(16,) and np.min(y)>0. and np.array_equal(m.prob,np.full(16,1/16)),
            'Full price support')
    same(y[::2],y[1::2])
    expected = float(y@m.prob)
    same(expected,float(np.mean(t.allocation(states,v[1])['spot'])))
    s,f = z['spot'][0],z['forward'][0]
    results = np.array([np.log(s/now),np.log(f/s),np.log(f/now),np.log(expected/now),
                        np.log(expected/f),(expected-f)/s,(expected-f)/now,expected-f])
    same(results[2],results[0]+results[1])
    same(results[5],np.expm1(results[4])*np.exp(results[1]))
    same(results[6],results[5]*np.exp(results[0]))
    same(results[7],now*(np.exp(results[3])-np.exp(results[2])))
    gap = np.r_[z['space'][0],src.check.credit.slack(m,z),z['inv']]
    tol = src.check.credit.T['raw']
    require(gap.shape==(8,) and gap.min()>=-tol,'Current inequality slack')
    return np.r_[results,(np.abs(gap)<=tol).astype(float)]


def paths(study,version,index,method):
    home = study/'实据校核_20261225'
    if method=='raw':
        directory = home/('续期排产复核'+version)/f'c{index}'
        source = ref.validate(read(ref.OUT))['cases'][index]
        name = 'paired.csv'
    else:
        base = method in scale.P['mappings']
        directory = home/(('尺度验证' if base else '净扩产检验')+version)/f'{method}{index}'
        api,key = (scale,'mapping') if base else (net,'method')
        source = next(z for z in api.validate(read(api.OUT))['runs']
                      if z['index']==index and z[key]==method)
        name = 'pairs.csv'
        if 'full' in source['panels'] and blocked(source['panels']['full']):
            # Reopen the exact private figures for numerical cross-checks only.
            panel = read(directory/'audit.json')['panels']['full']
            require(seal(panel)==source['panels']['full']['private_panel'],'Local full-window score')
            source['panels']['full'] = panel
    data = rows(directory/name,source['local_sha256'][name])
    require(len(data)==112 and sum(r['success']=='True' for r in data)==source['successful'],
            'All paired choices')
    return source,data


def load_decision(t,v,chain,key,home,index,row,method,submitted):
    if method=='raw' or row.get('reused')=='True':
        ratio = submitted
        folder = home/'继承排产C'/f'c{index}'
        files = ref.FILES
    else:
        files = scale.FILES
        if method in scale.P['mappings']:
            d,b = float(row['days']),float(row['trend'])
            folder = home/'产线尺度A'/f'{method}{index}'
        else:
            d,b = float(row['day']),float(row['external'])
            folder = home/'扣除扩产A'/f'{method}{index}'
        ratio = submitted*np.exp(-d-b)
    x = t.s.copy()
    t.s = ref.intervene(x,ratio)
    try:
        for start in ['original','anchor']:
            meta = dict(index=index,depth=3,prefix=chain,seed=start,parent=key,anchor=t.origin,
                        policy=t.artifact,sha256_lf=fingerprints(files))
            if files is scale.FILES:
                code = method if method in scale.P['mappings'] else (
                    '427_'+method+'_'+digest(net.DOC,True)+'_'+digest(net.__file__,True))
                meta.update(mapping=code,ratio=float(ratio))
            a,u = src.recover(t,folder/chain/start,meta,True)
            if u is not None:
                return pricing(t,u,v)
        return None
    finally:
        t.s = x

def decompose(baseline,revision,observed):
    """Return additive squared-error changes, not sequential treatment effects."""
    require(baseline.shape==revision.shape==(len(observed),6),'Signal means')
    spot,basis,repriced,anchor = observed.T
    shift = revision-baseline
    def errors(a):
        u = np.column_stack([a[:,0]-spot,a[:,1]-basis,a[:,2]-anchor-repriced])
        same(u[:,0]+u[:,1],u[:,2])
        return u
    u,v = errors(baseline),errors(revision)
    same(shift[:,1],shift[:,2]-shift[:,0])
    same(shift[:,1],shift[:,3]-shift[:,4]-shift[:,0])
    delta = v*v-u*u
    cross = 2*(v[:,0]*v[:,1]-u[:,0]*u[:,1])
    same(delta[:,2],delta[:,0]+delta[:,1]+cross)
    denom = np.sum(observed[:,:3]**2,axis=0)
    require(np.min(denom)>0.,'Nonzero quote comparison')
    parts = np.column_stack([-shift[:,0],shift[:,2],shift[:,3],-shift[:,4]])
    attribution = (v[:,1]+u[:,1])[:,None]*parts/denom[1]
    same(attribution[:,:2].sum(1),delta[:,1]/denom[1])
    same(attribution[:,1],attribution[:,2:].sum(1))
    lag = (delta.sum(0)-delta)/(denom-observed[:,:3]**2)
    return dict(n=len(u),old=np.sqrt((u*u).sum(0)/denom).tolist(),
              new=np.sqrt((v*v).sum(0)/denom).tolist(),wins=(delta<0).sum(0).tolist(),
              deletion=(lag<0).sum(0).tolist(),basis_delta=float(delta[:,1].sum()/denom[1]),
              contribution=attribution.sum(0).tolist())


def score(panel,old,new,early,source):
    ans = {}
    require(np.isfinite(old).all() and sum(early)==13,'Same calendar')
    for label,mask in [('early',early),('full',np.ones(14,dtype=bool))]:
        a,b = old[:,mask],new[:,mask]
        require(np.isfinite(b).all()==(label in source['panels']),'Same admissibility gate')
        if not np.isfinite(b).all():
            continue
        quote = {}
        changes = (b.mean(0)-a.mean(0))[:,:len(COLS)]
        for j,(spot,f) in enumerate(ref.panel.SPOTS):
            y = market(panel,spot,f)[mask]
            z = decompose(a.mean(0)[:,:6],b.mean(0)[:,:6],y)
            if j==0:
                for name,k in [('baseline','old'),('revision','new')]:
                    target = np.asarray(source['panels'][label][name]['relative'])[[0,3]]
                    same(z[k][:2],target)
            quote[spot+'_'+f] = z
        ans[label] = dict(quote=quote)
        if label=='early':
            ans[label].update(rms=np.sqrt((changes**2).mean(0)).tolist(),
                     different=int((changes[:,0]*changes[:,2]<0.).sum()),
                     old_premium_positive=int((a[:,:,7]>0).sum()),
                     new_premium_positive=int((b[:,:,7]>0).sum()),
                     old_binding=a[:,:,len(COLS):].sum((0,1)).astype(int).tolist(),
                     new_binding=b[:,:,len(COLS):].sum((0,1)).astype(int).tolist())
    return ans


def replay(study,index,version):
    dates,ratio,_ = ref.prepare(study,version)
    require([r['month'] for r in dates[3:]]==months(*P['dates']),'Same period')
    t,base,groups,_ = src.build(study,index,version)
    home = study/'实据校核_20261225'
    sets = {s:paths(study,version,index,s) for s in P['maps']}
    baseline = np.full((8,14,len(COLS)+len(BIND)),np.nan)
    revised = {s:np.full_like(baseline,np.nan) for s in sets}
    early = np.zeros(14,dtype=bool)
    ledger = []
    for i,tape in enumerate(groups['both']):
        t.s = t.center.copy()
        v,key,chain = base,t.origin,''
        for k,j in enumerate(tape):
            current = t.allocation(t.s[None],v[0])['spot'][0]
            chain += str(j)
            v,attempt = src.step(t,v,base,int(j),home/'联合约束A'/f'c{index}',index,chain,key,False)
            require(v is not None,'Same unaltered controls')
            key = attempt[-1]['artifact']
            if k<2:
                continue
            q = k-2
            a = pricing(t,v,current)
            baseline[i,q] = a
            for method,(info,data) in sets.items():
                r = data[14*i+q]
                require(r['prefix']==chain and r['month']==dates[k+1]['month']
                        and r['quote']==dates[k+1]['day'],'Same announcement and state')
                early[q] = r['issue'][:10]<r['quote']
                same(a[:2],[float(r['old_spot']),float(r['old_basis'])])
                b = load_decision(t,current,chain,key,home,index,r,method,ratio[q])
                require((b is not None)==(r['success']=='True'),'No changed attempts')
                if b is not None:
                    same(b[:2],[float(r['new_spot']),float(r['new_basis'])])
                    revised[method][i,q] = b
                out = dict(method=method,tape=i,month=r['month'],early=bool(early[q]),matched=b is not None)
                for name,values in [('old',a),('new',b)]:
                    out.update({name+'_'+k:(None if values is None else values[j]) for j,k in enumerate(COLS+BIND)})
                ledger.append(out)
        print('Contracts',index,i,len(ledger),flush=True)
    stats = []
    for method,(info,_) in sets.items():
        panels = score(dates,baseline,revised[method],early,info)
        stats.append(dict(method=method,successful=info['successful'],panels=panels))
    return dict(index=index,results=stats),ledger

def validate(obj):
    check_hashes(obj,FILES)
    require([a['index'] for a in obj['cases']]==P['cases'],'Both trading regimes')
    for a in obj['cases']:
        require([s['method'] for s in a['results']]==P['maps'],'Retain all clocks')
        for case in a['results']:
            require((case['successful']==112)==('full' in case['panels']),'Failure ledger')
            for label,r in case['panels'].items():
                if label=='full' and blocked(r):
                    continue
                require(list(r['quote'])==[s+'_'+f for s,f in ref.panel.SPOTS],'Quotes')
                if label=='early':
                    require(min(r['rms'])>=0. and len(r['rms'])==len(COLS)
                            and all(len(r[k])==len(BIND) and 0<=min(r[k])<=max(r[k])<=104
                                    for k in ['old_binding','new_binding']),'Same active sets')
                else:
                    require(set(r)=={'quote'},'No extra nested moments')
                for s in r['quote'].values():
                    require(s['n']=={'early':13,'full':14}[label] and
                            max(s['wins']+s['deletion'])<=s['n'],'Same months')
                    v = s['contribution']
                    same(sum(v[:2]),s['basis_delta'])
                    same(sum(v[2:]),v[1])
                    same(s['basis_delta'],s['new'][1]**2-s['old'][1]**2)
    return obj


def join(dest):
    out = []
    for i in P['cases']:
        r = read(dest/f'c{i}'/'audit.json')
        check_hashes(r,FILES)
        out.append({k:v for k,v in r.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),cases=out))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--index',type=int,choices=P['cases'])
    parser.add_argument('--public',action='store_true')
    a = parser.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT),'Private observations')
    if a.index is not None:
        d = private_directory(a.dest/f'c{a.index}')
        info,table = replay(a.study,a.index,a.version)
        finish(d,dict(sha256_lf=fingerprints(FILES),**info),{'contracts.csv':table})
    else:
        result = join(a.dest)
        write_json(a.dest/'audit.json',result)
        if a.public:
            write_json(OUT,redact('contract_effect',result))
