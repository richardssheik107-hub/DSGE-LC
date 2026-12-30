"""#964. One registered Newton correction. No restart, data selection or continuation."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_timing_signal as s, dispatch_pool_trial as solver, live_tree
from .record import ROOT, read, write_json, digest, fingerprints, require

REG = ROOT/'references/lc_evidence_dispatch_timing_exception_20261230.json'
FILES = [REG,Path(__file__).resolve(),s.PUBLIC,*s.FILES,*solver.FILES]
ref, plain = s.ref,solver.plain
DAY,PAIR,THETA,TOL = '2025-10',0,.5,1.e-8
CLOCK = dict(processes=1,threads=1,seconds=600,maxiter=18,backtrack=10,target=1.e-10,tol=TOL,attempts=1)


def signature():
    cfg,prior = read(REG),read(s.PUBLIC)
    require(cfg['id']==964 and cfg['prior']==961 and cfg['signal']==prior['sha']
            and not s.verify(prior)['expand'] and cfg['budget']==CLOCK and cfg['band']==.01
            and (cfg['day'],cfg['pair'],cfg['theta'],cfg['depth'],cfg['closure'],cfg['arm'],cfg['rule'])
            ==(DAY,PAIR,THETA,4,'worker','both','i1_near') and cfg['signs']==[1,0] and cfg['editions']==['A','B'],
            'Single stopped #961 case and exact budget')
    return s.seal(fingerprints(FILES))


def folder(lab):
    home = s.folder(lab).parent/'换面例外'
    require(home.resolve()==home and not home.is_relative_to(ROOT),'Only a private trial')
    return home


def baseline(lab,ed):
    code = signature()
    root = s.folder(lab)
    slopes = [root/f'{day}_{k}A.json' for day in ref.NEW for k in range(8)]
    require(s.seal([digest(a) for a in slopes])==read(s.PUBLIC)['proof'],'#961 complete slope receipt')
    name = f'{DAY}_{PAIR}'
    record = read(root/(name+'A.json'))
    cache = root/(name+'.npz')
    require(read(root/(name+'B.json'))==record and record['code']==s.signature()
            and (record['day'],record['lane'])==(DAY,PAIR) and record['sha']==digest(cache)
            and record['checks'][0]['switched']==[dict(leaf_flex=1),{}],'Actual delay exception')
    key0 = ref.signature()
    t,x,v,key,review = ref.case.load(lab,DAY,PAIR,ed,ref.folder(lab),key0)
    signed,sha = ref.sealed(lab,DAY,PAIR,key0)
    require(review['passed'] and signed['numerical'] and signed['check']['support'] and sha==record['source']
            and (t.ix,t.mode,t.closure,t.m.now,t.m.later,t.m.end,key['layer'],key['sign'])
            ==(1,'near','worker',1.,0.,0.,1,1) and t.m.p.shock_persistence[0]==.8 and
            np.array_equal(t.s,x[0][0]) and np.array_equal(t.prob,np.full(8,.125)) and
            np.array_equal(t.m.prob,np.full(16,1./16)),'Exact signed quote-only history and first arrival')
    stamp = dict(code=code,slope=digest(root/(name+'A.json')),reference=sha,cache=digest(cache))
    return t,x,v,key,record,stamp


def transfer(Y,depth,u,theta):
    """Use only the first address digit. Other innovations and the root remain unchanged."""
    require(depth in range(4) and theta in (0.,THETA) and Y.ndim==3 and Y.shape[1:]==(8,27)
            and u.shape==(8,) and np.isfinite(u).all(),'One eight-child physical pulse')
    if depth==0:
        Y[:,:,0] -= theta*u
    elif depth==1:
        require(len(Y)%8==0,'All eight siblings in canonical seed order')
        late = theta*np.repeat(u,len(Y)//8)[:,None]
        Y[:,:,0] += late
        Y[:,:,23] += late
    return Y


class Stage:
    """A block holds either the whole first level, or a later chunk with zero forcing."""
    def __init__(self,core,u,theta,j):
        self.ns,self.nu = 27,32
        self.allocation,self.equations,self.residual = core.allocation,core.equations,core.residual
        self.native,self.u,self.theta,self.j = core.move,u,theta,j

    def move(self,x,z):
        return transfer(self.native(x,z),self.j,self.u,self.theta)


def propagate(stages,v):
    x = [stages[0].root.copy()]
    for stage,control in zip(stages[:4],v[:-1],strict=True):
        x.append(stage.move(x[-1],stage.allocation(x[-1],control)).reshape(-1,27))
    return x


def layers(t,x,theta):
    u = x[1][:,0]-x[1][:,23]
    require(np.max(abs(u-t.m.primitive[0]*t.m.eps[1::2,0]))<1.e-12,'Signed full demand amplitudes')
    stages = [Stage(t,u,theta,j) for j in range(5)]
    stages[0].root = t.s[None].copy()
    return stages


def backward(stages,x,v):
    update = [None]*5
    for j in range(4,-1,-1):
        n = len(v[j])
        g,H = np.empty_like(v[j]),np.empty((n,32,27))
        chunk = 84 if j==4 else 10
        for start in range(0,n,chunk):
            sl = slice(start,min(start+chunk,n))
            child = None
            if j<4:
                child = [a[start*8:sl.stop*8].reshape(sl.stop-start,8,*a.shape[1:])
                         for a in (v[j+1],*update[j+1])]
            g[sl],H[sl] = live_tree.Tree.block(stages[j],x[j][sl],v[j][sl],child)
        update[j] = g,H
    return update


def forward(stages,x,v,update,alpha):
    xx,vv = [x[0]],[]
    for j,(g,H) in enumerate(update):
        u = v[j]+alpha*g+np.einsum('nas,ns->na',H,xx[-1]-x[j])
        vv.append(u)
        if j<4:
            stage = stages[j]
            xx.append(stage.move(xx[-1],stage.allocation(xx[-1],u)).reshape(-1,27))
    return xx,vv


def correct(t,stages,x,v):
    begin = perf_counter()
    status = t.measure(x,v)
    trace,trials = [dict(alpha=0.,**status)],[]
    reason = 'cap'
    for it in range(1,CLOCK['maxiter']+1):
        if status['limit']<=CLOCK['target']:
            reason = 'internal'
            break
        if perf_counter()-begin>=CLOCK['seconds']:
            reason = 'budget'
            break
        try:
            response = backward(stages,x,v)
        except solver.NUMERICAL as exc:
            reason = f'linear: {type(exc).__name__}: {exc}'
            break
        for j in range(CLOCK['backtrack']+1):
            if perf_counter()-begin>=CLOCK['seconds']:
                reason = 'budget'
                break
            alpha = 2.**(-j)
            item = dict(step=it,alpha=alpha,accepted=False)
            trials.append(item)
            try:
                a,b = forward(stages,x,v,response,alpha)
                new = t.measure(a,b)
                item['merit'] = new['merit']
            except solver.NUMERICAL as exc:
                item['rejected'] = f'{type(exc).__name__}: {exc}'
                continue
            if new['merit']<status['merit']:
                x,v,status = a,b,new
                item['accepted'] = True
                trace.append(dict(alpha=alpha,**status))
                print('Newton',it,alpha,status['limit'],flush=True)
                break
        else:
            reason = 'no descent'
            break
        if reason=='budget':
            break
    if status['limit']<=CLOCK['target']:
        reason = 'internal'
    return x,v,dict(reason=reason,trace=trace,trials=trials,seconds=perf_counter()-begin)


def run(lab):
    start = perf_counter()
    t,x,v,key,record,stamp = baseline(lab,'A')
    home = folder(lab)
    require(not home.exists(),'One attempt only. Do not replace an existing trial.')
    with s.gl.parallel._single_thread(),ref.case.case.original.model.installed(t,'both'),np.errstate(
            all='raise',under='ignore'):
        zero = propagate(layers(t,x,0.),v)
        require(all(np.array_equal(a,b) for a,b in zip(x,zero,strict=True))
                and t.measure(zero,v)['limit']<=TOL and s.observe(t,x,v).tolist()==record['base'],
                'Exact reversion at zero')
        stages = layers(t,x,THETA)
        first = propagate(stages,v)
        s.check_transition(x,[(a-b)/THETA for a,b in zip(first,x,strict=True)],0)
        header = dict(input=stamp,initial=t.measure(first,v),budget=CLOCK)
        write_json(home/'start.json',plain(header))
        X,V,log = correct(t,stages,first,v)
        gap = max(float(np.max(abs(a-b))) for a,b in zip(X,propagate(stages,V),strict=True))
        sha = solver.archive(home/'policy.npz',X,V)
        require(signature()==stamp['code'],'Unchanged numerical program')
        row = plain(dict(input=stamp,start=digest(home/'start.json'),log=log,transition=gap,policy=sha,
                         seconds=perf_counter()-start))
        write_json(home/'solve.json',row)
        print(log['reason'],log['trace'][-1]['limit'],gap,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=Path,required=True)
    run(cli.parse_args().lab.resolve())
