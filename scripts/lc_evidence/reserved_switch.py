"""Stochastic, linearized stock KKT trees with explicit terminal dependence diagnostics."""
import argparse
from pathlib import Path

import numpy as np

from . import reserved_risk as risk
from .record import (HERE, VERIFY, check_hashes, close, fingerprints, finish,
                     private_directory, read, require, write_json)

SPEC = HERE/'reserved_switch_scope.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_reserved_switch_20261220.json'
FILES = list(dict.fromkeys([*risk.FILES,SPEC,Path(__file__).resolve()]))


class Tree:
    """Local piecewise-affine decisions under discrete branching, no forced sign on the shadow."""
    row = 17

    def __init__(self):
        m,h,_ = risk.grid.solve(risk.grid.SCOPE['chosen'])
        self.m = m
        require(m.interior and m.positive_anchor.shape==(19,), 'Interior reference')
        s = h['solution']
        self.d = d = s['derivatives']
        self.G,self.A = s['policy'],s['transition']
        self.Y,self.D = d['ty'],d['fyp']
        self.B = d['fy']+(d['fxp']+d['fyp']@self.G)@self.Y
        self.I0 = m.c0.inventory/m.positive_anchor[self.row]
        self.signs = np.zeros((16,m.ns))
        self.signs[:,:4] = m.eps*np.asarray(m.p.shock_scales)/m.scale[:4]
        # Collateral is slack. Neither shadow nor control responds to this
        # innovation in the linearized system. Use exact pair averages.
        self.eps = self.signs.reshape(8,2,-1).mean(axis=1)
        require(max(abs(self.G[:,3]))<1e-12 and max(abs(np.delete(self.A[:,3],3)))<1e-12
                and np.max(abs(self.signs[::2,:3]-self.signs[1::2,:3]))==0,'Cannot compress signs')
        self.mid = m.moving_center(h['coefficients'])
        self.hold = s['holdings']
        self.metrics = self.margins()
        impulse = self.signs[1]-self.eps[0]
        require(np.linalg.norm(np.delete(impulse,3))<1e-14 and
                np.linalg.norm(np.delete(self.A[:,3],3))<1e-12,'Independent collateral state')
        self.collateral_radius = abs(impulse[3])

    def margins(self):
        m = self.m
        def values(t):
            dx,dy = t[:m.ns],t[m.ns:]
            x = self.mid+m.scale*dx
            z = m.recover(x[None],(m.positive_anchor*np.exp(dy))[None],self.hold[None])
            return np.concatenate([z['hurry'],z['capacity']-z['q'],z['ds'],z['q']-z['earmarked']-z['toll'],
                (1-m.share)*(z['delivered']-z['earmarked']-z['client'])-m.tau*(1-m.e)*z['due'],
                z['fee']-m.share*z['U'],z['spot']-m.share*z['U'],z['c'],z['due'],z['planned'],
                z['j'],z['consumption'][0],z['next_bonds'][0,:3]-m.p.debt_floors,
                z['bond_price']*z['next_bonds'][:,3]-z['collateral']*z['spot']*abs(z['h'][:,2])])
        zero = np.zeros(m.ns+m.npositive)
        return values(zero),risk.grid.rv.b.op.re.complex_jacobian(values,zero)

    def build(self,active):
        # y = G x + J x + j. Only ancestors of an active node need correction.
        levels = [None]*len(active)
        future = {}
        for depth in range(len(active)-1,-1,-1):
            means = {}
            for k,mat in future.items():
                i = k//8
                if i not in means:
                    means[i] = np.zeros_like(mat)
                means[i] += mat/8
                means[i][:,-1] += mat[:,:-1]@self.eps[k%8]/8
            out = {}
            for i in sorted(active[depth].union(means)):
                lhs = self.B.copy()
                rhs = np.zeros((len(lhs),self.m.ns+1))
                if i in means:
                    link = self.D@means[i]
                    lhs += link[:,:-1]@self.Y
                    rhs[:,:-1] = -link[:,:-1]@self.A
                    rhs[:,-1] = -link[:,-1]
                if i in active[depth]:
                    lhs[self.row] = np.eye(len(lhs))[self.row]
                    rhs[self.row,:-1] = -self.G[self.row]
                    rhs[self.row,-1] = -self.I0
                out[i] = np.linalg.solve(lhs,rhs)
            levels[depth] = future = out
        return levels

    def solve(self,root,depth):
        active = [set() for _ in range(depth)]
        for iteration in range(1,PLAN['max_iter']+1):
            rule = self.build(active)
            records = []
            X = root[None,:]
            for j,level in enumerate(rule):
                U = np.zeros((len(X),len(self.G)))
                for i,mat in level.items():
                    U[i] = mat[:,:-1]@X[i]+mat[:,-1]
                Y = X@self.G.T+U
                I = self.I0+Y[:,self.row]
                records.append((X,Y,I))
                if j<depth-1:
                    mean = X@self.d['tx'].T+Y@self.Y.T
                    X = (mean[:,None,:]+self.eps[None,:,:]).reshape(-1,self.m.ns)
            high = 0.
            slack = np.inf
            updated = []
            dual = []
            for j,(X,Y,I) in enumerate(records):
                mean = X@self.d['tx'].T + Y@self.Y.T
                yp = records[j+1][1].reshape(len(Y),8,-1).mean(axis=1) if j+1<depth else mean@self.G.T
                err = self.residual(X,Y,mean,yp)
                gap = err[:,self.row].copy()
                dual.append(gap)
                err[:,self.row] = np.minimum(I,gap)
                high = max(high,float(np.max(abs(err))))
                changed = set(int(i) for i in np.flatnonzero(I<-1e-12))
                changed.update(i for i in active[j] if gap[i]>=-1e-12)
                updated.append(changed)
                b,H = self.metrics
                # Controls are invariant to the fourth innovation on this tangent,
                # but the collateral margin varies. Compute its worst omitted
                # sign history at this depth, with the root held fixed.
                radius = self.collateral_radius*sum(abs(self.A[3,3])**ell for ell in range(j))
                margins = np.column_stack([X,Y])@H.T+b
                slack = min(slack,float(np.min(margins-radius*abs(H[:,3]))))
            if updated==active:
                require(high<PLAN['limit'],'KKT solution mismatch')
                break
            active = updated
        else:
            raise ArithmeticError('Active set did not converge')
        # Is the unconstrained continuation itself admissible one level further?
        leaf = records[-1]
        future = leaf[0]@self.d['tx'].T+leaf[1]@self.Y.T
        low = self.I0 + np.min(future@self.G[self.row])+np.min(self.eps@self.G[self.row])
        return dict(y=records[0][1][0],gap=float(dual[0][0]),active=bool(active[0]),
                    count=sum(map(len,active)),iterations=iteration,peak=high,slack=float(slack),
                    min_child=float(low*self.m.positive_anchor[17]))

    def residual(self,X,Y,mean,yp):
        d = self.d
        return X@d['fx'].T+Y@d['fy'].T+mean@d['fxp'].T+yp@d['fyp'].T

    def rolling(self,x,y,depth):
        mean = self.d['tx']@x+self.Y@y
        children = [self.solve(mean+j,depth) for j in self.eps]
        yp = np.array([c['y'] for c in children]).mean(axis=0)
        r = self.residual(x,y,mean,yp)
        r[self.row] = min(self.I0+y[self.row],r[self.row])
        return float(np.max(abs(r))),int(np.argmax(abs(r)))


def histories():
    stress = risk.fixed_tapes()[-1][2]
    extra = np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['independent_paths'],PLAN['months']))
    return np.vstack([stress,extra]),len(stress)


def run_tree(tree,tape,depth,nstress):
    data,roll,failed = [],[],[]
    for i,path in enumerate(tape):
        x = tree.signs[path[0]].copy()
        history = []
        try:
            for t,k in enumerate(path):
                res = tree.solve(x,depth)
                y = res.pop('y')
                record = dict(depth=depth,path=i,t=t,sign=int(k),**res,
                              I=float(tree.m.c0.inventory+tree.m.positive_anchor[17]*y[17]),
                              price_change=float(y[4]),q_change=float(y[0]),order_change=float(y[2]),
                              position=x.tolist(),controls=y.tolist())
                history.append(record)
                data.append(record)
                if t+1<len(path):
                    x = tree.d['tx']@x + tree.Y@y + tree.signs[path[t+1]]
            first = next((r['t'] for r in history if r['active']),None)
            dates = {0,34,68}
            if first is not None:
                dates.update([first,max(first-1,0)])
            for t in sorted(dates):
                v = history[t]
                err,k = tree.rolling(np.array(v['position']),np.array(v['controls']),depth)
                roll.append(dict(depth=depth,path=i,t=t,peak=err,row=k))
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            failed.append(dict(depth=depth,path=i,t=t,message=str(exc),state=x.tolist()))
    def summarize(lo,hi):
        u = [r for r in data if lo<=r['path']<hi]
        a = [r for r in roll if lo<=r['path']<hi]
        return dict(n=len(u),binding=sum(r['active'] for r in u),active_paths=len({r['path'] for r in u if r['active']}),
                    anticipated=sum(r['count']>0 and not r['active'] for r in u),
                    tree_error=max(t['peak'] for t in u),min_other=min(t['slack'] for t in u),
                    min_stock=min(t['I'] for t in u),min_shadow=min(t['gap'] for t in u),
                    min_terminal=min(t['min_child'] for t in u),
                    negative_terminal=sum(t['min_child'] < -1e-12 for t in u),
                    first_trigger=next(([t['path'],t['t']] for t in u if t['active']),None),
                    largest_gap=max(t['gap'] for t in u),iterations=max(t['iterations'] for t in u),
                    renewed=len(a),renewed_failed=sum(t['peak']>PLAN['limit'] for t in a),
                    renewed_peak=max(t['peak'] for t in a))
    return dict(stress=summarize(0,nstress),new=summarize(nstress,len(tape)),failures=failed),data,roll


def validate(v):
    check_hashes(v,FILES)
    require(v['scope']==PLAN and [x['depth'] for x in v['results']]==PLAN['horizons'],'Horizon coverage')
    for row in v['results']:
        for tag,n in [('stress',v['stress']),('new',PLAN['independent_paths'])]:
            t = row[tag]
            require((t['n']==n*PLAN['months'] or row['failures']) and
                    t['tree_error']<PLAN['limit'] and min(t['min_stock'],t['min_shadow'])>=-PLAN['limit']
                    and 0<=t['active_paths']<=n and 0<=t['renewed_failed']<=t['renewed'],'Tree audit')
            require(t['renewed_peak']<=PLAN['limit'] or t['renewed_failed']>0,'Rolling miss lost')
    return v


def run(out):
    saved = private_directory(out)
    sig = fingerprints(FILES)
    tree = Tree()
    tapes,nstress = histories()
    data,roll,results = [],[],[]
    previous = {}
    for depth in PLAN['horizons']:
        summary,records,renewed = run_tree(tree,tapes,depth,nstress)
        current = {(x['path'],x['t']):np.array([x['price_change'],x['q_change'],x['I']]) for x in records}
        if previous:
            gaps = np.array([current[k]-previous[k] for k in current if k in previous])
            summary['changes'] = np.max(abs(gaps),axis=0).tolist()
        previous = current
        print(depth,summary,flush=True)
        data.extend(records)
        roll.extend(renewed)
        results.append(dict(depth=depth,**summary))
    r = validate(dict(sha256_lf=sig,scope=PLAN,stress=nstress,results=results))
    return finish(saved,r,{'trees.csv':data,'renewed.csv':roll,'innovations.csv':[dict(path=i,tape=t.tolist())
                  for i,t in enumerate(tapes)]})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(not opt.publish or opt.out,'Use new directory')
    v = run(opt.out) if opt.out else validate(read(OUT))
    if opt.publish:
        write_json(OUT,v)
    print(len(v['results']))
