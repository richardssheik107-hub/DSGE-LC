"""Real two-route cost differences as an observed, one-off own-input expense at the root."""
import argparse
from pathlib import Path
import numpy as np

from . import live_schedule_state as baseline, live_relative_ore as series, live_cap as cap
from .record import ROOT,read,require,months,private_directory,write_json,fingerprints,digest,check_hashes

DOC = ROOT/'references/lc_evidence_live_ore_event_20261225.json'
P = read(DOC)
T = P['tolerance']
FILES = list(dict.fromkeys([*baseline.FILES,*series.FILES,DOC,Path(__file__).resolve()]))
TIMES = months('2024-08','2025-09')


def signals(study,version):
    data = {b['month']:b for b in series.panel(study,version)}
    plans,_,_ = baseline.inputs(study,version)
    seq = months('2024-07','2025-09')
    return [dict(same=data[m],lag=data[seq[j]],plan=plans[j]) for j,m in enumerate(TIMES)]


def costs(rate,weights,logs):
    require(rate>0. and np.all(weights>0.) and len(weights)==len(logs)==2,'Two ore lines')
    tilted = np.exp(logs-max(logs))
    w = rate*(tilted/(tilted@weights/weights.sum())-1.)
    require(min(rate+w)>0. and abs(weights@w)<=1.e-12,'Pure differential')
    return w


def initial(t,plan,signal,fraction):
    require(plan in P['designs'] and 0<=fraction<=1.,'Design')
    source = signal['lag' if plan.endswith('_lag') else 'same']
    s = np.r_[t.center,np.zeros(2)]
    s[1] = fraction*source['composite']
    if plan.startswith('plan_'):
        s[17] = s[4]*signal['plan']**fraction
    if 'tilt' in plan:
        s[27:] = costs(t.m.p.m_bar*np.exp(s[1]),t.m.feed0,
                        fraction*np.array([source['sc'],source['mica']]))
    return s


def dispatch(m,z,dual,extra):
    require(extra.shape==(len(dual),2),'Two route expenses')
    w = np.column_stack((extra,np.zeros(len(dual))))
    effective = dual.copy()
    effective[:,:3] += w
    # Equalize the actual marginal cost, including input, procurement and capacity.
    z = cap.dispatch(m,z,effective)
    z['mult'] = dual
    own = np.column_stack([z['q_'+k]-z['toll_'+k] for k in cap.ROUTES])
    bill = np.sum(own*w,axis=1)
    z['ore_extra'] = bill
    z['next_bonds'][:,1] -= bill/z['bond_price']
    z['next_bonds'][:,3] += bill/z['bond_price']
    z['raw_bond_sum'] -= bill/z['bond_price']
    for k in ('line_expense','cq','dispatch_cost'):
        z[k] += bill
    # A paid input is not a capacity rent. At fixed self-produced volumes
    # the extra term w*q has zero partial derivative with respect to activity.
    correction = m.usable*m.other*w/m.shares
    for j,k in enumerate(cap.ROUTES):
        z['entry_'+k] += correction[:,j]
    z['activation'] = z['entry_sc']
    return z


class Event(baseline.op.gate.floor.Floor):
    def __init__(self,parent):
        self.__dict__.update({k:v for k,v in vars(parent).items() if k!='state'})
        self.original = parent
        self.ns = parent.ns+2
        self.s = np.r_[parent.center,0.,0.]
        require(parent.ns==27 and not parent.extra and parent.lam==1.,'Case 6 technology')
        q = parent.allocation(parent.center[None],parent.start(parent.center[None]))
        base = np.array([q['q_'+k][0]-q['toll_'+k][0] for k in cap.ROUTES[:2]])
        np.testing.assert_allclose(base,self.m.feed0,rtol=0.,atol=1.e-11)

    def state(self,v):
        x = [self.s[None,:].copy()]
        for u in v[:-1]:
            x.append(self.move(x[-1],self.allocation(x[-1],u)).reshape(-1,self.ns))
        return x

    def start(self,x):
        return self.original.start(x[:,:27])

    def allocation(self,x,v):
        z = cap.t.Tree.allocation(self.original,x[:,:27],v[:,:-6])
        return dispatch(self.m,z,v[:,-6:]*self.m.c0.spot,x[:,27:])

    def move(self,x,z):
        # No further relative input innovations. Keep the full original joint kernel.
        y = self.original.move(x[:,:27],z)
        return np.concatenate((y,np.zeros((*y.shape[:2],2),dtype=y.dtype)),axis=2)

    def equations(self,x,z,future,scaled):
        return self.original.equations(x[:,:27],z,future,scaled)

    def residual(self,x,v,child=None,scaled=True):
        if child is None:
            return self.original.residual(x[:,:27],v,child,scaled)
        return super().residual(x,v,child,scaled)


def build(study,index,version):
    d,mode,term = P['cases'][index]
    b,v = baseline.op.build(study,version,mode,term,d)
    t = Event(b)
    x,u = t.state(v),b.state(v)
    for i,(a,y) in enumerate(zip(x,u,strict=True)):
        np.testing.assert_allclose(a[:,:27],y,rtol=0.,atol=T['transition'])
        require(np.all(a[:,27:]==0),'No new state in the base')
        actual = t.allocation(a,v[i])
        reference = b.allocation(y,v[i])
        for k,w in reference.items():
            np.testing.assert_allclose(actual[k],w,atol=1.e-10,rtol=1.e-12)
    require(t.errors(x,v)['limit']<=T['raw'],'Original equilibrium')
    return t,v

def solve(t,v,signal,name,a,f,index,j):
    private_directory(f)
    t.s = initial(t,name,signal,a)
    r = dict(sha256_lf=fingerprints(FILES),index=index,date=j,design=name,alpha=a,
             base=t.origin,policy=t.artifact,numeric=False)
    try:
        with np.errstate(all='raise',under='ignore'):
            x,u = t.correct(len(v)-1,v)
            e = t.errors(x,u)
        path = f/'solution.npz'
        with path.open('xb') as fp:
            np.savez_compressed(fp,**{k+str(l):z for k,seq in [('x',x),('v',u)] for l,z in enumerate(seq)})
        r.update(artifact=digest(path),numeric=bool(e['limit']<=T['raw']),errors=e)
    except (ValueError,RuntimeWarning,AssertionError,ArithmeticError,np.linalg.LinAlgError) as err:
        r.update(problem=type(err).__name__,message=str(err)[:180])
        u = None
    r['trace'] = t.trace
    write_json(f/'audit.json',r)
    return r,u


def run(study,index,which,out):
    t,base = build(study,index,'A')
    data = signals(study,'A')
    for j,a in enumerate(data):
        for name in which:
            root = out/f'c{index}'/name/f'm{j:02}'
            v = base
            for k,alpha in enumerate([1.,*P['alphas']]):
                folder = root/f's{k}'
                if (folder/'audit.json').exists():
                    r = read(folder/'audit.json')
                    check_hashes(r,FILES)
                    require((r['base'],r['index'],r['design'],r['date'],r['alpha'])==
                            (t.origin,index,name,j,alpha),'Resume identity')
                    if r['numeric']:
                        path = folder/'solution.npz'
                        require(digest(path)==r['artifact'],'Resume controls')
                        with np.load(path,allow_pickle=False) as ar:
                            v = [ar[f'v{l}'] for l in range(len(base))]
                else:
                    r,u = solve(t,v,a,name,alpha,folder,index,j)
                    if r['numeric']:
                        v = u
                if (alpha==1. and r['numeric']) or (k>0 and not r['numeric']):
                    break
            print('Ore',index,j,name,k,r['numeric'],r.get('errors',{}).get('limit'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--index',type=int,nargs='+',choices=range(4),required=True)
    p.add_argument('--design',nargs='+',choices=P['designs'],default=P['designs'])
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    require(not a.out.resolve().is_relative_to(ROOT),'Private solutions')
    for i in a.index:
        run(a.study,i,a.design,a.out)
