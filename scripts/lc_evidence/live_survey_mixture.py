"""#458. Can a common mixture of the frozen responses pass both inventory surveys?"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize

from . import live_stock_target as s
from .record import (ROOT, VERIFY, read, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_survey_mixture_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*s.FILES,s.OUT,DOC,Path(__file__).resolve()]
CFG = P['numerics']
METHODS = dict(zip(P['methods'],[2,4,6,7],strict=True))
STATES = ['excluded','feasible','undetermined']


def sample(data,ix,scope,clock):
    names,obs,pred,_,stocks,q = data
    mask = np.array([scope=='all' or key.endswith('_6_3') for key in names])
    require(int(mask.sum())==(14 if scope=='all' else 4),'All specified layers')
    t = [s.T[i] for i in ix]
    pos = np.array([s.LEVELS.index(k) for k in t])
    stock = stocks[[0,1 if clock=='last' else 2]]
    u1,u2 = stock[:,pos]-stock[:,pos-1]
    g = obs[ix,0]
    steel,primary,total = q[:,ix]
    # At alpha zero these are actual outcomes minus their simple anchors.
    r = np.stack([u1,u2,u1-steel+g,u2-total+g,steel-g,primary-g,obs[ix,3]])
    y,u,b = pred[mask][:,ix].transpose(2,0,1)
    updates = np.stack([u,u,u,u,y,y,b])
    moving = np.zeros_like(updates)
    # Coverage benchmark is -H and the model forecast is U-H.
    moving[2:4] = -y
    s.same(u1,obs[ix,2])
    return r,updates,moving


def forms(r,d,m):
    """Divide paired SSE changes by alpha before closing the interval at zero."""
    norm = np.sum(r*r,axis=1)
    require(np.min(norm)>0.,'All baseline norms')
    l = -2.*np.einsum('kit,kt->ki',d,r)/norm[:,None]
    cross = m@d.transpose(0,2,1)
    q = (d@d.transpose(0,2,1)+cross+cross.transpose(0,2,1))/norm[:,None,None]
    return l,q


def evaluate(l,q,w,a):
    return l@w+a*((q@w)@w)


def direct(r,d,m,w,a):
    """Use the actual moving comparator, not its alpha=0 extrapolation."""
    residual = r-a*(w@m)
    increment = a*(w@d)
    return (((residual-increment)**2-residual**2).sum(1))/np.square(r).sum(1)


def coefficients(l,q,flexible):
    n = l.shape[1]
    i,j = np.triu_indices(n)
    base = .5*(l[:,i]+l[:,j])
    full = base+q[:,i,j]
    return (np.column_stack([base,full]) if flexible else full),i,j


def normal(v):
    p = np.maximum(v,0.)
    require(np.isfinite(p).all() and p.sum()>0.,'Nonnegative certificate')
    return p/p.sum()


def game(l,q,flexible):
    """Relax ww' to unrestricted pair probabilities; independently verify the dual."""
    matrix,i,j = coefficients(l,q,flexible)
    m,size = matrix.shape
    problem = linprog(np.r_[np.zeros(size),1.],
                 A_ub=np.column_stack([matrix,-np.ones(m)]),b_ub=np.zeros(m),
                 A_eq=[np.r_[np.ones(size),0.]],b_eq=[1.],
                 bounds=[(0.,None)]*size+[(None,None)],method='highs')
    if not problem.success:
        return 0.,np.zeros(m),np.ones(l.shape[1])/l.shape[1],1.
    dual = normal(-problem.ineqlin.marginals)
    values = (dual@matrix)
    margin = float(values.min())
    distribution = normal(problem.x[:-1])
    mass = distribution.reshape(-1,len(i)).sum(0)
    w = normal(np.bincount(np.r_[i,j],np.tile(mass,2),minlength=l.shape[1]))
    a = float(distribution[-len(i):].sum())
    return margin,dual,w,a


def search(l,q,flexible,start,initial):
    """Epigraph search can find a feasible point. Failure never certifies exclusion."""
    n = len(start)
    def values(x):
        return x[-1]-evaluate(l,q,x[:-2],x[-2])
    def grad(x):
        w,a = x[:-2],x[-2]
        return np.column_stack([-l-2.*a*(q@w),-((q@w)@w),np.ones(len(l))])
    unit = np.r_[np.ones(n),0.,0.]
    f = np.r_[np.zeros(n+1),1.]
    x0 = np.r_[start,initial,np.max(evaluate(l,q,start,initial))]
    answer = minimize(lambda x:x[-1],x0,jac=lambda x:f,method='SLSQP',
             bounds=[(0.,1.)]*n+[(0. if flexible else 1.,1.),(None,None)],
             constraints=[dict(type='eq',fun=lambda x:unit@x-1.,jac=lambda x:unit),
                          dict(type='ineq',fun=values,jac=grad)],
             options=dict(maxiter=CFG['iterations'],ftol=CFG['optimization_tolerance']))
    if not np.isfinite(answer.x).all() or answer.x[:-2].max()<=0.:
        return start,initial
    return normal(answer.x[:-2]),float(np.clip(answer.x[-2],0.,1.)) if flexible else 1.


def classify(inputs,flexible):
    r,d,m = inputs
    l,q = forms(r,d,m)
    n = l.shape[1]
    equal = np.ones(n)/n
    bound,dual,w0,a0 = game(l,q,flexible)
    if bound>CFG['certificate']:
        return dict(status='excluded',alpha='',weights='[]',dual=json.dumps(dual.tolist()),
                    margin=bound)
    def witness(w,a):
        if a<=0.:
            return None
        exact = direct(r,d,m,w,a)
        s.same(evaluate(l,q,w,a)*a,exact)
        if float(exact.max()) < -CFG['witness']:
            return dict(status='feasible',alpha=float(a),weights=json.dumps(w.tolist()),dual='[]',
                        margin=-float(exact.max()))
    # Look for a feasible corner before solving for a mixture.
    for w in [equal,w0,*np.eye(n)]:
        out = witness(w,1.)
        if out:
            return out
    for start,a in [(equal,1.),(w0,a0),((w0+equal)/2.,(1.+a0)/2.)]:
        w,alpha = search(l,q,flexible,start,a)
        for z in ([alpha,1.,.5,.1,.01,.001] if flexible else [1.]):
            out = witness(w,z)
            if out:
                return out
    return dict(status='undetermined',alpha='',weights='[]',dual='[]',margin=0.)


def verify(row,inputs):
    r,d,m = inputs
    status = row['status']
    if status=='feasible':
        w = np.array(json.loads(row['weights']))
        a = float(row['alpha'])
        require(w.min()>=0. and abs(w.sum()-1.)<1.e-12 and 0.<a<=1. and
                (row['scale']=='flexible' or a==1.),'Common convex combination')
        value = -direct(r,d,m,w,a).max()
        require(value>CFG['witness'],'Strict reduction for every target')
    elif status=='excluded':
        d0 = np.array(json.loads(row['dual']))
        require(d0.min()>=0. and abs(d0.sum()-1.)<1.e-12,'Convex combination of targets')
        # Independently expand the ordered pairs without solving the LP again.
        p = d0/(r*r).sum(1)
        l = -2.*np.einsum('k,kit,kt->i',p,d,r)
        z = np.einsum('k,kit,kjt->ij',p,d,d+2.*m)
        linear = (l[:,None]+l[None,:])/2.
        value = (linear+(z+z.T)/2.).min()
        if row['scale']=='flexible':
            value = min(value,linear.min())
        require(value>CFG['certificate'],'All pair coefficients strictly positive')
    else:
        require(status=='undetermined','Classification')
        value = 0.
    s.same(value,row['margin'])

def counts(rows):
    tally = Counter(d['status'] for d in rows)
    return [int(tally[k]) for k in STATES]


def run(study,version):
    s.validate(read(s.OUT))
    data = s.load(study,version)
    calendars = s.windows(data[3])
    proof = []
    summary = {}
    for scope in ('all','dynamic'):
        for clock in ('last','proportional'):
            for scale in ('fixed','flexible'):
                key = '_'.join((scope,clock,scale))
                summary[key] = {}
                for window,ix in calendars.items():
                    x = sample(data,ix,scope,clock)
                    for method,n in METHODS.items():
                        inputs = tuple(a[:n] for a in x)
                        item = classify(inputs,scale=='flexible')
                        r = dict(window=window,scope=scope,clock=clock,targets=method,scale=scale,**item)
                        verify(r,inputs)
                        proof.append(r)
                for method in METHODS:
                    rows = [r for r in proof if r['scope']==scope and r['clock']==clock and
                            r['scale']==scale and r['targets']==method]
                    require(len(rows)==len(calendars)==18,'Every calendar')
                    summary[key][method] = dict(
                        main=[r['status'] for r in rows if r['window'] in ['paired','short','extended']],
                        removals=counts([r for r in rows if r['window'].startswith('without_')]))
                print(key,counts(proof),flush=True)
    return dict(sha256_lf=fingerprints(FILES),status=STATES,comparisons=len(proof),
                totals=counts(proof),panels=summary),{'proof.csv':proof}


def validate(report):
    check_hashes(report,FILES)
    s.validate(read(s.OUT))
    require(report['status']==STATES and report['comparisons']==576,'Complete comparison list')
    keys = [f'{scope}_{clock}_{scale}' for scope in ('all','dynamic')
            for clock in ('last','proportional') for scale in ('fixed','flexible')]
    require(list(report['panels'])==keys,'All settings')
    total = np.zeros(3,int)
    for key,panel in report['panels'].items():
        require(list(panel)==list(METHODS),'All target groups')
        for i,(method,d) in enumerate(panel.items()):
            require(set(d)=={'main','removals'} and len(d['main'])==3 and
                    all(x in STATES for x in d['main']) and len(d['removals'])==3 and
                    all(isinstance(x,int) and x>=0 for x in d['removals']) and
                    sum(d['removals'])==15,'Aggregate classifications')
            total += d['removals']
            total += [d['main'].count(k) for k in STATES]
            def consistent(looser):
                a = looser['main']
                require(not any(z=='excluded' and k=='feasible' for z,k in zip(a,d['main'],strict=True))
                        and looser['removals'][0]+d['removals'][1]<=15,'Nested feasibility')
            if i:
                consistent(panel[list(METHODS)[i-1]])
            if key.startswith('dynamic'):
                consistent(report['panels'][key.replace('dynamic','all')][method])
            if key.endswith('fixed'):
                consistent(report['panels'][key.replace('fixed','flexible')][method])
    require(np.array_equal(total,report['totals']) and total.sum()==report['comparisons'],'All outcomes')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Only the categories are public')
    result,tables = run(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
