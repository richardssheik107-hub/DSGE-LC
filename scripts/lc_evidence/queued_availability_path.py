"""Dated equipment notices and a single demand draw with known installments.

Re-differentiate the full state system for each case. Use no 23-state response
in the 25-state calculation. All calculations are tangents about zero risk.
"""
import numpy as np

from . import availability_mix as am, plant_queue_read as pr
from .record import require

on = am.news
FAMILIES = ['plants','joint']
STEP = 1.e-23
SCALE = am.PLAN['availability_scale']
H = 68
N = 4+len(am.study.SCENARIOS)
ERRORS = ['jacobian','stacked','raw','transition','reported','routes','physical','origin',
          'margin','expectation','convolution','prefix','queue','unforeseen','short','extended']


def gap(x):
    require(np.isfinite(x).all(),'Nonfinite diagnostic')
    return float(np.max(abs(x)))


def paths():
    """Arrival at t=0. Information concerns exactly one line, including recovery."""
    d = np.zeros((H+1,N,3))
    for i,entry in enumerate(am.study.SCENARIOS,4):
        d[:,i] = SCALE*on.shock(*entry,H)
    return d


class Tangent(on.News):
    """Share the equipment bill, decode and sparse block layout only."""

    def __init__(self,key,family):
        require(key in pr.pq.KEYS and family in FAMILIES,'Design')
        m = self.m = pr.model(key,family)
        self.family = family
        require(m.ns==(25 if family=='joint' else 23) and m.npositive==22 and m.nu==24
                and m.interior and not m.notice and not m.delayed and m.branch_count==16
                and list(m.p.shock_names)==[*am.BASE,'z_kappa'],'Policy coordinates')
        sol,self.quality = pr.pc.ms.policy(m)
        self.keep = np.r_[0:11,13:m.nu]
        self.center = m.center.copy()
        self.hedge = sol['holdings'].copy()
        self.center[m.hslice] = self.hedge[:2]
        self.G,self.T = sol['policy'],sol['transition']
        self.width = m.ns+m.npositive
        self.factors = {}
        self.J = j = self.derivatives()
        self.check = dict(jacobian=max(gap(j[k]-sol['derivatives'][k])
                                       for k in ['fx','fy','fxp','fyp','tx','ty']))
        next_state = j['fxp']+j['fyp']@self.G
        lhs = j['fy']+next_state@j['ty']
        self.quality['condition'] = float(np.linalg.cond(lhs))
        forcing = np.column_stack([j['fd']+next_state@j['td'],j['fdp'],j['fyp']])
        self.update = -np.linalg.solve(lhs,forcing)
        self.innovations0 = np.zeros((N,m.ns))
        self.innovations0[:4,:4] = np.diag(np.array(m.p.shock_scales)/m.scale[:4])

    def derivatives(self):
        """Full current and successor Jacobians in native normalized coordinates."""
        m,n = self.m,self.width+3
        z = 1j*STEP*np.eye(n)
        x0,a = self.decode(z[:,:-3]*0.,z[:,-3:]*0.)
        x1,u = self.decode(z[:,:-3],z[:,-3:])
        def block(state,now,later):
            future = {k:v[:,None] for k,v in later.items()}
            F = m.conditions(state,now,future,True,probabilities=np.ones(1))
            return F.imag.reshape(n,m.nu).T[self.keep]/STEP
        current = block(x1,u,a)
        future = block(x0,a,u)
        transition = self.transition(x1,u).imag.T/STEP
        obs = np.log(np.column_stack([u[k] for k in am.OUTPUT])).imag.T/STEP
        split = [m.ns,self.width]
        fx,fy,fd = np.split(current,split,axis=1)
        fxp,fyp,fdp = np.split(future,split,axis=1)
        tx,ty,td = np.split(transition,split,axis=1)
        return dict(fx=fx,fy=fy,fd=fd,fxp=fxp,fyp=fyp,fdp=fdp,tx=tx,ty=ty,td=td,obs=obs)

    def offsets(self,d):
        """All future reductions in d are already known, terminal offset zero."""
        require(d.ndim==3 and d.shape[-1]==3 and (d[-1]==0.).all(),'Terminal forcing')
        b = np.zeros((*d.shape[:2],self.m.npositive))
        for h in reversed(range(len(d)-1)):
            b[h] = np.column_stack([d[h],d[h+1],b[h+1]])@self.update.T
        return b

    def solve(self,d):
        m,j = self.m,self.J
        b = self.offsets(d)
        x = np.zeros((*d.shape[:2],m.ns))
        x[0] = self.innovations0
        for h in range(len(d)-1):
            x[h+1] = x[h]@self.T.T+b[h]@j['ty'].T+d[h]@j['td'].T
        v = np.concatenate([x,x@self.G.T+b],axis=-1)
        obs = np.concatenate([v,d],axis=-1)@j['obs'].T
        return v,obs

    def stacked_check(self,d,v):
        """All arrivals in a separate two-point boundary system, including x0."""
        m,j = self.m,self.J
        rhs = np.zeros_like(v)
        rhs[0,:,:m.ns] = self.innovations0
        rhs[1:,:,:m.ns] = d[:-1]@j['td'].T
        rhs[:-1,:,m.ns:] = -d[:-1]@j['fd'].T-d[1:]@j['fdp'].T
        out = self.factor(H).solve(rhs.transpose(0,2,1).reshape(-1,N))
        self.check['stacked'] = gap(out.reshape(H+1,self.width,N).transpose(0,2,1)-v)

    def residual_check(self,d,v,obs):
        """Differentiate unscaled dated equilibrium conditions on each whole path."""
        m = self.m
        x,z = self.decode(1j*STEP*v.reshape(-1,self.width),1j*STEP*d.reshape(-1,3))
        now = {k:r[:-N] for k,r in z.items()}
        later = {k:r[N:,None] for k,r in z.items()}
        F = m.conditions(x[:-N],now,later,False,probabilities=np.ones(1))
        self.check['raw'] = gap(F.imag/STEP)
        # Compare conditional transitions without allocating all 16 branches for all dates.
        self.check['transition'] = max(
            gap(self.transition(x[i:i+N],{k:r[i:i+N] for k,r in z.items()}).imag/STEP-v[h+1,:,:m.ns])
            for h,i in enumerate(range(0,H*N,N)))
        a = np.log(np.column_stack([z[k] for k in am.OUTPUT]))
        self.check['reported'] = gap(a.imag.reshape(obs.shape)/STEP-obs)
        for name,total,parts in [('routes','q',['q_sc','q_mica','q_salt']),
                                 ('physical','physical',['inv','earmarked','client'])]:
            self.check[name] = gap((z[total]-sum(z[k] for k in parts)).imag/STEP)

    def sequential(self,tape,d):
        """Reveal each notice only at arrival. Do not convolve decisions here."""
        j = self.J
        x = np.zeros(self.m.ns)
        known = np.zeros((H+1,3))
        v = []
        for h,draw in enumerate(tape):
            x += draw@self.innovations0
            known += np.einsum('i,tij->tj',draw,d)
            b = self.offsets(known[:,None])[0,0]
            v.append(np.r_[x,self.G@x+b,known[0]])
            x = self.T@x+j['ty']@b+j['td']@known[0]
            known = np.vstack([known[1:],np.zeros((1,3))])
        return np.array(v)

    def timeline_check(self,d,v,obs):
        """Deterministic probes of causality, timing, queue and quote identities."""
        m = self.m
        n = 29
        t,i = np.indices((n,N))
        # A nonsymmetric tape with both signs, zeros and nonperiodic shifts.
        tape = (((i+3)**2+(i*t+17)*(t+5)+7*t**2)%41-20)/20.
        a = self.sequential(tape,d)
        ref = np.array([np.einsum('tj,tjk->k',tape[h::-1],
                                    np.concatenate([v[:h+1],d[:h+1]],axis=-1)) for h in range(n)])
        self.check['convolution'] = gap(a-ref)
        changed = tape.copy()
        changed[13:] = -changed[13:]
        self.check['prefix'] = gap(self.sequential(changed,d)[:13]-a[:13])
        x = a[:,:m.ns]*m.scale
        exo = tape[:,:4]*np.asarray(m.primitive if self.family=='joint' else m.p.shock_scales)
        if self.family=='joint':
            raw = exo[:,0].copy()
            exo[:,0] = np.convolve(raw,[.25,.50,.25])[:n]
        for h in range(1,n):
            exo[h] += m.p.shock_persistence*exo[h-1]
        err = [gap(exo-x[:,:4]),gap(v[:,4:,:4])]
        if self.family=='joint':
            err += [gap(exo[:,0]-.25*raw-x[:,23]),gap(np.r_[0.,.25*raw[:-1]]-x[:,24]),
                    gap(v[:,4:,23:25])]
        self.check['queue'] = max(err)
        values = a@self.J['obs'].T
        self.check['unforeseen'] = gap(values[1:,0]-values[:-1,4]-tape[1:]@obs[0,:,0])

    def responses(self,key):
        d = paths()
        v,obs = self.solve(d)
        self.stacked_check(d,v)
        self.residual_check(d,v,obs)
        native,_ = pr.pc.ms.response(pr.model(key,self.family))
        self.check['origin'] = gap(native[:,:13]-obs[:,:4].transpose(0,2,1))
        self.check['margin'] = gap(obs[:,3])
        self.check['expectation'] = gap(obs[:-1,:,4]-obs[1:,:,0])
        self.timeline_check(d,v,obs)
        require(max(self.check.values())<1.e-8 and self.check['margin']<1.e-12,'Tangent')
        return np.delete(obs,3,axis=1).transpose(0,2,1)
