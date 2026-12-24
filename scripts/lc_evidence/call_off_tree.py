"""One unexpected temporary scheduling opportunity. Solve today and every reversal branch."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import call_off_audit as au, contingent as ct, pickup_option as pickup
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, write_json)

c,st = au.c,pickup.st
FILES = list(dict.fromkeys([*au.FILES,*ct.FILES,*pickup.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_call_off_tree_20261224.json'
PLAN = dict(kappa=1.,factors=[4,1,0],limit=1.e-8,settlement=1.e-12,
            first=list(range(16)),later=[20,59,119],paths=[0,1,2,3],
            dates=2,signs=16,terminal=256,seed=pickup.PLAN['seed'],
            treatment='Only today, unexpected, unprocessed portions of Cprev. No second deferral.',
            paired='Same initial conditions, separately solved no right and signed right; G6 from t+2.')
KEYS = 'spot forward q planned c inv physical due toll ds point_price fee_move'.split()


def starts():
    return [(0,i) for i in PLAN['first']]+[(t,i) for t in PLAN['later'] for i in PLAN['paths']]


def environment(base,original,folder,s):
    m = c.CallOff(s,PLAN['kappa'])
    with c.sr.design(s):
        legacy,f,meta = st.proj.load(base,original,s,6)
    ref = pickup.reference(s)[1]
    check = read(folder/'audit.json')
    check_hashes(check,pickup.FILES)
    rec = check['record']
    require(check['plan']==pickup.PLAN and rec['factor']==s and
            rec['file']==digest(folder/'branches.npz') and
            all(rec[k]==ref[k]==meta[k] for k in ('policy','correction')),'Policy and archive')
    with np.load(folder/'branches.npz') as bank:
        x = bank['x']
        np.testing.assert_array_equal(bank['tape'],pickup.ext.tape())
    np.testing.assert_allclose(m.old.positive_anchor,legacy.positive_anchor,atol=1.e-13,rtol=0)
    m.old = legacy
    m.positive_anchor = np.r_[legacy.positive_anchor,1.]
    return m,f,x,rec


def recover(m,x,v):
    levels,h = ct.control(m.old,v[:,:26])
    return m.recover(x,np.column_stack([levels,1.+v[:,26]]),h)


def dates(m,x,v):
    # Collateral is slack. Adjacent fourth-sign pairs share controls, never constraints.
    z = recover(m,x,v[:,:27])
    y = m.successors(x,z)
    w = np.repeat(v[:,27:].reshape(-1,26),2,axis=0)
    child = recover(m,y.reshape(-1,28),np.column_stack([w,np.zeros(len(w))]))
    return z,y,child


def top(m,x,v,z,f,active):
    shaped = {k:a.reshape(len(x),16,*a.shape[1:]) for k,a in f.items()}
    r = m.conditions(x,z,shaped,True).reshape(-1,27)
    if not active:
        r[:,26] = v[:,26]
    return r


def solve(m,f,guess,x,active,initial=None):
    if initial is None:
        first = ct.encode(m.old,*guess.adjusted(x[:,:27])[:2])
        z = recover(m,x,np.column_stack([first,[0.]]))
        other = m.successors(x,z)[0,::2,:27]
        initial = np.r_[first[0],0.,ct.encode(m.old,*guess.adjusted(other)[:2]).ravel()]
    history = []

    def combined(u,rule):
        v = u.reshape(-1,235)
        state = np.tile(x.astype(v.dtype),(len(v),1))
        z,y,child = dates(m,state,v)
        a = top(m,state,v,z,child,active)
        b = y[:,::2].reshape(-1,28)
        sub = {k:t[::2] for k,t in child.items()}
        terminal = m.successors(b,sub).reshape(-1,28)
        val = rule(terminal[:,:27])
        eq = ct.equations(m.old,b[:,:27],sub,val,True)
        return np.column_stack([a,eq.reshape(len(v),208)])

    def fun(u):
        residual = combined(u,f)[0]
        history.append(float(abs(residual).max()))
        return residual

    def jac(u):
        step = 1.e-20
        mat = np.zeros((235,235))
        value = np.tile(u.astype(complex),(27,1))
        value[:,:27] += np.eye(27)*1j*step
        mat[:,:27] = (combined(value,guess).imag/step).T
        value = np.tile(u.astype(complex),(26,1))
        value[:,27:] += np.tile(np.eye(26)*1j*step,(1,8))
        grad = combined(value,guess).imag/step
        for j in range(8):
            sl = slice(27+26*j,53+26*j)
            mat[sl,sl] = grad[:,sl].T
        state = np.tile(x.astype(complex),(208,1))
        value = np.tile(u.astype(complex),(208,1))
        value[:,27:] += np.eye(208)*1j*step
        z,_,w = dates(m,state,value)
        mat[:27,27:] = (top(m,state,value,z,w,active).imag/step).T
        return mat

    # Reuse the same derivative for chord iterations; check the actual G6 at every trial.
    v = initial.copy()
    J = jac(v)
    for step in range(7):
        err = fun(v)
        if history[-1]<1.e-12:
            return v,dict(success=True,status=0,nfev=len(history),njev=1,trace=history)
        v -= np.linalg.solve(J,err)
    ans = root(fun,initial,method='hybr',jac=jac,options=dict(factor=.15,xtol=2.e-11,maxfev=70))
    return ans.x,dict(success=bool(ans.success),status=int(ans.status),nfev=len(history),
                      njev=1+int(ans.njev),trace=history)


def evaluate(m,f,x,v,active):
    z,y,child = dates(m,x,v[None])
    b = y.reshape(16,28)
    terminal = m.successors(b,child)
    require((terminal[:,:,27]==0).all(),'No repeated adjustment')
    state = terminal.reshape(256,28)
    after = f(state[:,:27])
    g = dict(after,promised=state[:,19],reschedule=np.zeros(256),fee_move=np.zeros(256),
             unmade=(1-m.e)*state[:,19],first_left=(1-m.e)*(1-m.late)*state[:,5],
             last_left=(1-m.e)*m.late*state[:,5],
             surplus=m.p.alpha_c*after['pb']*after['yb']/state[:,19]-after['point_price'],
             outstanding=after['c']+m.late*state[:,5])
    current,labels,low = au.evaluate(m,x,z,y,child,active)
    second,names,slack = au.evaluate(m,b,child,terminal,g,False)
    require(names==labels,'Same audit ordering')
    raw = np.vstack([current,second])
    peak = float(abs(raw).max())
    floor = float(min(low.min(),slack.min()))
    settlement = float(max(abs(g['settlement_error'])))
    stats = dict(peak=peak,floor=floor,settlement=settlement,binding=labels[abs(raw).max(0).argmax()],
                 passed=bool(peak<=PLAN['limit'] and floor>0 and settlement<=PLAN['settlement']))
    path = dict(controls=v,x=x,y=y,end=terminal,raw=raw,labels=labels,
                floors=np.r_[low,slack],settle=g['settlement_error'])
    for name,obj in [('root',z),('child',child),('end_values',g)]:
        path[name] = np.column_stack([obj[k] for k in KEYS])
    return stats,path


def run(base,original,source,out,s,resume=None):
    private_directory(out)
    m,f,X,ref = environment(base,original,source,s)
    guess = ct.tangent_policy(m.old,f)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,s=s,keys=KEYS,record=ref['file'],
             policy=ref['policy'],correction=ref['correction'],cases=[])
    for t,i in starts():
        x = np.r_[X[t,i],0.][None]
        initial = None
        for active in (False,True):
            name = f't{t}_p{i}_d{int(active)}.npz'
            prior = resume/name if resume else None
            archived = None
            if prior and prior.is_file():
                with np.load(prior,allow_pickle=False) as bank:
                    np.testing.assert_array_equal(bank['x'],x)
                    values = bank['controls']
                require(values.shape==(235,) and np.isfinite(values).all(),'Control vector')
                archived,trace = digest(prior),None
            else:
                values,trace = solve(m,f,guess,x,active,initial)
            initial = values
            stats,path = evaluate(m,f,x,values,active)
            file = out/name
            if archived:
                with np.load(prior,allow_pickle=False) as bank:
                    require(set(bank.files)==set(path),'Unrecognized archive')
                    for key,current in path.items():
                        if key=='labels':
                            np.testing.assert_array_equal(bank[key],current)
                        else:
                            np.testing.assert_allclose(bank[key],current,rtol=0,atol=1.e-13)
            with file.open('xb') as handle:
                np.savez_compressed(handle,**path)
            v['cases'].append(dict(time=t,path=i,active=active,trace=trace,file=file.name,
                                   hash=digest(file),rechecked=archived,**stats))
            write_json(file.with_suffix('.json'),v['cases'][-1])
        print(s,t,i,stats['peak'],stats['passed'],values[26],flush=True)
    write_json(out/'audit.json',v)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ['base','original','source','out']:
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--s',type=int,required=True,choices=PLAN['factors'])
    cli.add_argument('--resume-from',type=Path)
    a = cli.parse_args()
    run(a.base,a.original,a.source/str(a.s),a.out/str(a.s),a.s,
        a.resume_from/str(a.s) if a.resume_from else None)
