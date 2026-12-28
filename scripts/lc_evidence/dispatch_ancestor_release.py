"""#716. Original economic checks inside #713 and the next earlier condition."""
from pathlib import Path
import argparse
import numpy as np
from . import dispatch_nested_release as nested, dispatch_renew_guard as guard
from .record import ROOT, read, require, write_json, fingerprints, digest

REG=ROOT/'references/lc_evidence_dispatch_ancestor_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_ancestor_20261228.json'
FILES=list(dict.fromkeys([*nested.FILES,nested.PUBLIC,*guard.FILES,REG,Path(__file__).resolve()]))
init=nested.init
prior,terminal,screen,combine,peak=guard.prior,guard.terminal,guard.screen,guard.combine,guard.peak


def signature():
    return nested.canonical(fingerprints(FILES))


# The #670 layer-level test, with the registered local depth instead of six.
def _check(t, states, controls, sign, replay_error, opening):
    """Apply the #628 dynamic gates, switching only the final W face to #422."""
    H=len(controls)-1
    BRANCHES=16*(8**H-1)//7
    threshold = screen.ck.threshold
    maximum = dict(initial=peak(states[0][0]-opening, t.s-opening), state_replay=replay_error)
    minimum, branches, bindings = {}, 0, 0
    for j, (layer, policy) in enumerate(zip(states, controls, strict=True)):
        width = 768 if j == H else 80
        for start in range(0, len(layer), width):
            stop = min(start+width, len(layer))
            x, v = layer[start:stop], policy[start:stop]
            z, errors, low, *_ = screen.accounts.controls(t, x, v)
            combine(maximum, errors)
            if j == H:
                # Count only the stored representatives, not the 16-way twins.
                room = terminal.worker.slack(t.m, z)
                bindings += int((abs(room) <= threshold('raw')).sum())
                errors, low = terminal._leaf(t, x, v, z, low)
                combine(maximum, errors)
            combine(minimum, low, True)
            if j == H:
                continue
            sub = slice(8*start, 8*stop)
            y, u = states[j+1][sub], controls[j+1][sub]
            # At H-1 the current decision remains strict. Only the 16
            # successor decisions are checked with the terminal projection.
            errors, low = terminal._parent(t, x, z, y, u, j+1 == H)
            errors.update(transition_plan=peak(y[:, 17].reshape(-1, 8)-z['planned'][:, None]),
                          shock_all=screen.signed._innovation_error(t.m, x, y))
            combine(maximum, errors)
            combine(minimum, low, True)
            branches += 16*len(x)

    require(branches == BRANCHES and set(terminal.leaf.WORKER_KEYS) <= maximum.keys()
            and all(np.isfinite(v) and v >= 0. for v in maximum.values())
            and all(np.isfinite(v) for v in minimum.values()), 'Complete projected continuation checks')
    failed = {k: v for k, v in maximum.items() if v > threshold(prior.prior.STATE_ROWS.get(k, k))}
    bad = {k: v for k, v in minimum.items() if v <= 0.}
    limit = float(t.measure(states, controls)['limit'])
    margins = screen.arrival.s.d.margins(t, states, controls)
    require(np.isfinite(limit) and limit >= 0. and len(margins) == H+1
            and all((row['month'], row['n']) == (j, 8**j) and np.isfinite(list(row.values())).all()
                    for j, row in enumerate(margins)), 'Full finite child norm and layer margins')
    passed = (limit <= threshold('raw') and not failed and not bad
              and not any(row['nonpositive'] or row['over'] for row in margins))
    return dict(sign=sign, fraction=1., branches=branches, passed=bool(passed), failed=failed, bad=bad,
                maxima=maximum, minima=minimum, limit=limit, margins=margins, worker_binding=bindings)


def path(k,ix,d):
    """Physical child addresses from the outer high-stock root into the opening."""
    require(k in nested.CHILDREN and 0<=ix<8**5 and d in nested.DEPTHS,'Registered addresses')
    return [k]+[(ix//8**i)%8 for i in range(4,d-2,-1)]


def endpoints(t,x,v,X,V,k,ix,d):
    sigma,rho=t.m.p.shock_scales[3],t.m.p.shock_persistence[3]
    require(sigma>0. and rho>=0.,'Original collateral transition')
    address=path(k,ix,d)
    results=[]
    for side in (1,0):
        state=x[0].copy()
        state[:,3]-=(1-side)*2.*sigma
        row=0
        for j,branch in enumerate(address):
            choice=v[0] if j==0 else V[j-1][row:row+1]
            z=t.allocation(state,choice)
            state=t.m.successors(state,z)[:,2*branch+side].copy()
            row=0 if j==0 else 8*row+branch
            diff=state[0]-X[j][row]
            diff[3]+=(1-side)*2.*sigma*sum(rho**a for a in range(j+2))
            screen.arrival.rr.close(diff,0.,screen.arrival.b.K['state'])
        require(row==ix//8**(d-1) and len(address)==7-d,'Reach the same nesting root')
        results.append(state[0])
    return results


def assess(t,openings,w):
    previous=t.s
    results=[]
    high=None
    try:
        for sign,opening in zip((9,8),openings,strict=True):
            t.s=opening.copy()
            states=[opening[None]]
            for j,u in enumerate(w[:-1]):
                states.append(t.move(states[j],t.allocation(states[j],u)).reshape(-1,27))
            if high is None:
                high=states
            replay=0.
            for j,(base,row) in enumerate(zip(high,states,strict=True)):
                error=base-row
                error[:,3]-=(openings[0][3]-opening[3])*t.m.p.shock_persistence[3]**j
                screen.arrival.rr.close(error,0.,screen.arrival.b.K['state'])
                replay=max(replay,peak(error))
            results.append(_check(t,states,w,sign,replay,opening))
    finally:
        t.s=previous
    return dict(passed=all(v['passed'] for v in results),edges=sum(v['branches'] for v in results),
                limit=max(v['limit'] for v in results),
                over=sum(m['over']+m['nonpositive'] for v in results for m in v['margins']),
                failed=sorted(set().union(*(v['failed'] for v in results))),
                bad=sorted(set().union(*(v['bad'] for v in results))))


def external(t,X,V,ix,d,choice):
    """One untouched predecessor with the selected child replaced, no new optimization."""
    j=5-d
    address=ix//8**(d-1)
    i,branch=divmod(address,8)
    x=X[j][i:i+1]
    z=t.allocation(x,V[j][i:i+1])
    sl=slice(i*8,i*8+8)
    u=V[j+1][sl].copy()
    y=t.move(x,z).reshape(8,27)
    np.testing.assert_allclose(y,X[j+1][sl],rtol=0.,atol=1.e-11)
    out={}
    for name in ('before','after'):
        if name=='after':
            u[branch]=choice[0]
        f=t.allocation(y,u)
        raw,scaled=[abs(t.equations(x,z,f,mode)[0]) for mode in (False,True)]
        require(raw.shape==scaled.shape==(32,) and np.isfinite([raw,scaled]).all(),'Complete earlier row')
        out[name]=dict(raw=float(raw.max()),scaled=float(scaled.max()),
                       index=int(np.maximum(raw,scaled).argmax()),finance=float(raw[9]))
    return out


def locate(t,X,V,ref):
    gaps=[]
    for first in range(0,32768,128):
        p=slice(first,first+128)
        c=slice(first*8,(first+128)*8)
        z=t.allocation(X[5][p],V[5][p])
        f=t.allocation(X[6][c],V[6][c])
        gaps.append(t.equations(X[5][p],z,f,False)[:,9])
    row=np.concatenate(gaps)
    ix=int(np.argmax(abs(row)))
    require(abs(row[ix]-ref['f_peak_signed'])<=1.e-11 and (abs(row)>.1).sum()==ref['f_over'],
            'Original peak')
    return ix


def project(base,root):
    stamp=signature()
    baseline=read(nested.PUBLIC)
    nested.verify(baseline)
    expected={(z['child'],z['depth']):z for z in baseline['tests']}
    ref=read(nested.splice.census.PUBLIC)
    source=nested.signature()
    t,x,v,parent=init.src.prepare(base,root,'A')
    output=[]
    with init.six.d5.model.installed(t,'both'),init.tp.terminal(t),np.errstate(all='raise',under='ignore'):
        for k in nested.CHILDREN:
            state,seed,token=init.src.child(x,v,k)
            t.s=state.copy()
            reg=dict(parent=parent,child=token,sha256_lf=fingerprints(init.FILES))
            b,h=init.initial(t,seed,reg,init.folder(root,k))
            require(h['report']['converged'],'Full signed warm start')
            X,V=t.init(6,b)
            ix=locate(t,X,V,ref['children'][k])
            for d in nested.DEPTHS:
                xx,vv=nested.nested(X,V,ix,d)
                ends=endpoints(t,x,v,X,V,k,ix,d)
                np.testing.assert_allclose(ends[0],xx[0][0],rtol=0.,atol=1.e-11)
                for method in nested.DIRECTIONS:
                    old=nested.one(t,root,k,d,xx,vv,method,source,False)
                    require(old==expected[k,d][method],'Replay signed #713 using A')
                    folder=root/'blocks713'/f'child{k}'/f'{d}_{method}'
                    doc=read(folder/'trace.json')
                    require(doc['sha']==digest(folder/'solution.npz'),'Unchanged block')
                    with np.load(folder/'solution.npz',allow_pickle=False) as f:
                        w=[f['arr_'+str(i)] for i in range(d+1)]
                    result=assess(t,ends,w)
                    prior_rows=external(t,X,V,ix,d,w[0])
                    print(k,d,method,result['passed'],prior_rows['after'],flush=True)
                    output.append(dict(child=k,depth=d,method=method,**result,**prior_rows))
            del X,V,b
    data=dict(id=716,source=stamp,tests=output)
    verify(data)
    return data


def verify(data):
    old=read(nested.PUBLIC)
    nested.verify(old)
    reg=read(REG)
    expected=[(x['child'],x['depth'],m) for x in old['tests'] for m in nested.DIRECTIONS]
    require(data['id']==reg['id']==716 and data['source']==signature() and reg['tol']==1.e-8 and
            len(data['tests'])==reg['coverage']==24 and
            [(x['child'],x['depth'],x['method']) for x in data['tests']]==expected,'No dropped blocks')
    for i,z in enumerate(data['tests']):
        require(z['edges']==32*(8**z['depth']-1)//7 and type(z['passed']) is bool and
                type(z['over']) is int and z['over']>=0 and 0<=z['limit'] and np.isfinite(z['limit'])
                and z['passed']==(z['limit']<=reg['tol'] and not z['failed'] and not z['bad'] and not z['over'])
                and (not z['passed'] or old['tests'][i//2][z['method']]['meets']),'Both original endpoints')
        require(z['before']==data['tests'][i-i%2]['before'],'Identical outside comparison')
        for a in (z['before'],z['after']):
            require(np.isfinite(list(a.values())).all() and 0<=a['finance']<=a['raw'] and
                    a['scaled']>=0. and 0<=a['index']<32,'Complete ancestor')
    return nested.canonical(data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
