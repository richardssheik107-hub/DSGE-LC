"""#978. Read-only replay of the eleven rejected trials at the eighth opening."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_support_families as f, live_quota as quota
from .record import ROOT, VERIFY, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_rejection_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*f.FILES,f.PUBLIC,*quota.FILES,Path(__file__).resolve(),REG,
                            ROOT/'tests/test_lc_dispatch_support_rejection.py']))
c,k,p = f.c,f.kernel,f.parallel
TOL = 1.e-8
EPS = 1.e-10
STEPS = [2.**(-i) for i in range(11)]


def signature():
    record = read(REG)
    require((record['id'],record['workers'],record['match'],record['residual'])==(978,4,EPS,TOL)
            and record['alpha']==STEPS,'Earlier steps only')
    return f.seal(fingerprints(FILES))


def losses(h,values,price,cap):
    """Separate private linear improvement at posted price, without imposing a new position."""
    diff = values-price[:,None]
    require(h.shape==values.shape and h.shape[1]==3 and np.isfinite(diff).all()
            and abs(h).max()<=cap+EPS and abs(h.sum(1)).max()<=EPS,'Cleared candidate holdings')
    gain = cap*abs(diff)-h*diff
    direct = np.maximum((cap-h)*diff,(-cap-h)*diff)
    require(gain.min()>=-EPS and abs(gain-direct).max()<=EPS,'Independent signed vertex comparison')
    return gain


def coordinates(t,x,v):
    """All 32768 penultimate nodes, preserving their eight child controls."""
    L = 8**5
    assertive,unscaled,scaled,gains = [],[],[],[]
    for i in range(0,L,192):
        stop = min(i+192,L)
        z = t.allocation(x[5][i:stop],v[5][i:stop])
        future = t.allocation(x[6][i*8:stop*8],v[6][i*8:stop*8])
        r = t.equations(x[5][i:stop],z,future,False)
        u = t.equations(x[5][i:stop],z,future,True)
        P = future['spot'].reshape(-1,8)
        gamma = np.array(t.m.p.gamma[1:])
        log_m = -gamma*np.log(future['consumption'][:,1:].reshape(-1,8,3))
        mass = np.exp(log_m-log_m.max(1,keepdims=True))*np.asarray(t.prob)[None,:,None]
        val = np.einsum('nb,nbo->no',P,mass)/mass.sum(1)
        h,price = z['h'],z['forward']
        require(c.peak(val-quota.values(t.m,z,future))<=EPS and
                c.peak(r[:,10:13]-quota.projected(h,price,val,t.volume,t.unit))<=EPS
                and c.peak(u[:,10:13]-r[:,10:13]/np.r_[t.m.c0.spot,t.m.c0.q,t.m.c0.q])<=EPS,
                'Original valuation and clearing projection')
        gains.append(losses(h,val,price,t.volume))
        assertive.append(np.column_stack((h,val-price[:,None])))
        unscaled.append(r)
        scaled.append(u)
    return tuple(np.vstack(d) for d in (unscaled,scaled,assertive,gains))


def trial_check(t,X,V,status,prior,proposal):
    raw,scaled,position,gain = coordinates(t,X,V)
    require(c.peak(np.array([c.peak(raw)-status['raw'][5],c.peak(scaled)-status['score'][5]]))<=EPS
            and t.adjust==1.,'Same peak and scaling as the original target')
    z = np.maximum(abs(raw),abs(scaled))
    node,row = (int(v) for v in np.unravel_index(z.argmax(),z.shape))
    edited = np.flatnonzero(abs(proposal).max(1)>t.volume+TOL)
    over = np.flatnonzero(z.max(1)>=prior)
    d = np.delete(z,node,axis=0)
    rest = max(c.peak(d),*(status['raw'][:5]+status['score'][:5]),status['raw'][6],status['score'][6])
    noquote = max(max(c.peak(z[:,:10]),c.peak(z[:,13:])),*(status['raw'][:5]+status['score'][:5]),
                  status['raw'][6],status['score'][6])
    return dict(node=node,row=row,peak=float(z[node,row]),excess=edited.tolist(),blocked=over.tolist(),
                rest=rest,noquote=noquote,max_gain=float(gain.max()),gain=gain[node].tolist(),
                holding=position[node,:3].tolist(),gap=position[node,3:].tolist(),
                proposal=proposal[node].tolist(),nonzero=int((z.max(1)>TOL).sum()),
                actual=bool(row in (10,11,12) and abs(scaled[node,row])>=abs(raw[node,row])))


def combine(items,goal,initial,obstruction):
    return dict(n=len(items),merit=goal,initial=initial,peak=[p['peak'] for p in items],
                node=[p['node'] for p in items],row=[p['row'] for p in items],
                counts=[len(p['blocked']) for p in items],overlap=sum(p['node'] in p['excess'] for p in items),
                same_family=sum(p['node']//8==obstruction for p in items),
                position=sum(bool(p['actual']) for p in items),
                terminal_better=sum(p['leaf']<initial for p in items),
                sole=sum(p['rest']<goal<=p['peak'] for p in items),
                other_conditions=sum(p['noquote']>=goal for p in items),
                others_above_gate=sum(p['rest']>TOL for p in items),
                worst_removed=[float(p['rest']) for p in items],
                quote_gain=[max(p['gain']) for p in items],gain_positive=sum(max(p['gain'])>TOL for p in items))


def refusal(failed,src):
    """The #977 stop was at step 8, not at step 18."""
    reference = read(src/'step08.json')['history']
    trials = failed['trials']
    require(failed['count']==7 and len(trials)==len(reference) and
            all({key:v for key,v in new.items() if key!='local'}==old
                for old,new in zip(reference,trials,strict=True)),'Unmodified ordinary backtracking')
    branch = trials[0]['local']
    mask = np.asarray(branch['worst'])>=branch['goal']
    require(mask.shape==(4096,) and np.flatnonzero(mask).tolist()==branch['ids']==
            [r['family'] for r in branch['blocks']] and all(q['drop'] for q in branch['blocks'][:-1]),
            'All flagged families, first refusal at last')
    for b in branch['blocks']:
        merit = b['start']
        require([merit,b['source']]==min(b['seeds']) and len(b['searches'])<=f.plan['max_inner'],
                'Local algorithm budget')
        steps = []
        for candidates in b['searches']:
            require(1<=len(candidates)<=11 and [i[0] for i in candidates]==STEPS[:len(candidates)]
                    and all(i[1] is None or i[1]>=merit for i in candidates[:-1]),'Only recorded halvings')
            trial = candidates[-1]
            if trial[1] is not None and trial[1]<merit:
                merit = trial[1]
                steps.append(trial)
        require(steps==b['steps'] and b['end']==merit and b['drop']==(merit<branch['goal']),
                'Recorded rejection and no accepted conditional patch')


def starting(t,x,v,m):
    raw,scaled,position,gain = coordinates(t,x,v)
    u = np.maximum(abs(raw),abs(scaled))
    d,j = (int(z) for z in np.unravel_index(u.argmax(),u.shape))
    best = (0.,0,0)
    for left in range(0,len(v[6]),2048):
        sl = slice(left,left+2048)
        w = np.maximum(abs(t.residual(x[6][sl],v[6][sl])),abs(t.residual(x[6][sl],v[6][sl],None,False)))
        k,l = np.unravel_index(w.argmax(),w.shape)
        best = max(best,(float(w[k,l]),left+int(k),int(l)))
    require(abs(u[d,j]-m['limit'])<=EPS and abs(best[0]-max(m['raw'][6],m['score'][6]))<=EPS,
            'Penultimate and terminal maxima of accepted step 17')
    return dict(node=d,row=j,leaf=best[1],leafrow=best[2],family=d//8,terminal_family=best[1]//64,
                peak_gain=float(gain[d].max()))


def compute(lab,publish):
    code = signature()
    r,records = f.gate(lab)
    branch = read(f.PUBLIC)
    require(f.verify(branch)=='unverified' and branch['stop']=='no_new_step','No trajectory change')
    failed = read(f.path(lab)/'end.json')
    replay = read(f.path(lab)/'replay.json')
    require(branch['records']==digest(f.path(lab)/'replay.json') and
            replay['end']==digest(f.path(lab)/'end.json'),'#977 refusal')
    obstruction = failed['trials'][0]['local']['blocks'][-1]
    require(not obstruction['drop'],'Last component of the discarded trial')
    src = c.folder(lab)/'child7'
    refusal(failed,src)
    end = read(src/'end.json')
    require(end['count']==17 and end['code']=='backtrack' and records[-1]['last']==digest(src/'end.json')
            and [a['alpha'] for a in end['failed_trials']]==STEPS,'All actual #965 rejected steps')
    items = []
    with c.case(lab,'B') as (t,_,_,_,_,_,z):
        t.s = z[7].copy()
        x,v,m,prev,n = k.resume(src,t,None,None,read(src/'start.json'))
        require(m==end['last'] and n==17 and prev==end['previous'] and
                c.array_sha(*x,*v)==records[-1]['sha'],'Original trajectory')
        start = starting(t,x,v,m)
        base = lab.parent.parent/'交付与存量_20261226'
        view = k.old.log.SchurView(t)
        with p._arena(t,6,4,k.old.initialize,(base,p._signature(t))) as (pool,blocks,space):
            p._layout(t,x,v)
            step = p.deep.backward(pool,view,blocks,x,v)
            require(p._parity(t,blocks,6,view.block)==12,'Every layer checked against serial')
            for expected in end['failed_trials']:
                alpha = expected['alpha']
                X,V,edits = k.feasible.trial(t,x,v,step,alpha)
                st = t.measure(X,V)
                require(expected==dict(alpha=alpha,edits=edits,**st) and st['merit']>=m['merit'],
                        'Unchanged trial, all seven levels, no new steps')
                g,H = step[5]
                u = v[5]+alpha*g+np.einsum('nas,ns->na',H,X[5]-x[5])
                h = u[:,t.m.npositive:t.m.npositive+2]
                proposal = np.column_stack((h,-h.sum(1)))
                require(k.feasible.bounded(u,t.m.npositive,t.volume)==edits[5] and
                        np.array_equal(u,V[5]),'Reconstruct pre-projection holdings')
                detail = trial_check(t,X,V,st,m['merit'],proposal)
                detail.update(alpha=alpha,leaf=max(st['raw'][6],st['score'][6]))
                items.append(detail)
                print(alpha,detail['node'],detail['row'],detail['peak'],detail['rest'],flush=True)
                del X,V,u,proposal
            del step,g,H,h
    result = combine(items,m['merit'],max(m['raw'][6],m['score'][6]),obstruction['family'])
    result['accepted17'] = start
    private = lab/'结构续验_20261230/父子联立/方向18核对.json'
    if publish and not private.exists():
        write_json(private,items)
    require(read(private)==items and signature()==code,'Frozen observations')
    out = dict(id=978,code=code,private=digest(private),results=result)
    return dict(out,sha=f.seal(out))


def verify(r):
    require(r['id']==978 and r['code']==signature() and len(r['private'])==64 and
            r['sha']==f.seal({k:v for k,v in r.items() if k!='sha'}),'Signed #978 result')
    a = r['results']
    require(a['n']==len(a['peak'])==len(a['counts'])==len(a['row'])==len(a['node'])==
            len(a['worst_removed'])==len(a['quote_gain'])==11 and
            all(0<=a[k]<=11 for k in ('overlap','same_family','position','terminal_better',
                                      'other_conditions','others_above_gate','gain_positive')) and
            a['sole']==sum(u<a['merit']<=v for u,v in zip(a['worst_removed'],a['peak'],strict=True))
            and all(max(u,v)>=a['merit'] for u,v in zip(a['worst_removed'],a['peak'],strict=True)),
            'All rejected steps accounted for')
    return a['sole'],a['overlap']


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda d:Path(d).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Full replay before publication')
    result = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(result))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    require(read(PUBLIC)==result,'Frozen replay')
