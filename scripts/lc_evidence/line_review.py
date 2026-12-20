"""Independent local accounting and finite-horizon envelope checks for three exploratory branches."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import start_rigidity as starts
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

rev = starts.rev
lines = rev.lines
OUT = VERIFY/'lc_evidence_line_review_20261220.json'
FILES = [*starts.FILES, Path(__file__).resolve()]
PLAN = dict(ids=dict(lines=[0,95],revision=[4,323,457],starts=[0,2,8,34,52,155,191]),
            horizon=3, signs=16, tol=1e-8, identity=1e-10, step=1e-24,
            note='Fixed design indices, not winners. Rebuild tangents using saved portfolios '
                 'where available. Frozen future policies are not re-optimized at individual nodes. '
                 'Prices of consumption risk enter every conditional expectation. '
                 'Only physical and numerical checks. No historical estimation.')
SIGNS = np.array(list(product((-1.,1.), repeat=4)))
MOD = dict(lines=lines,revision=rev,starts=starts)
DIR = dict(lines='开工决策',revision='联合开工改排',starts='建设安排')
LABELS = ['price','labor','raw_bonds','Q','E16','order',
          'bW','bI','bD','bF','futureI','futureD','futureF',
          'mature','E15_B1','E15_B2','ramp0','ramp1','plan','stock','delivery','line']


def peak(*values):
    return float(max(np.max(np.abs(a)) for a in values))


def cost_parameters(m, case):
    # Express both power coefficients in terms of the original primitive nu.
    p = m.p
    nu, l = p.nu_q, case['elasticity']
    a = p.alpha_q/(1+nu-l)
    cap = m.s0.mature+np.dot(m.s0.ramp,p.ramp_weights)
    u = (m.c0.q/cap)**l
    h = a*nu*((1+nu)/l+nu/(1-l))*u**((1+nu)/l-2)
    return dict(a=a,nu=nu,l=l,cap=cap,A=cap*u,h=h,chi=case['friction']*h,
                rho=case.get('project',0)*p.pj_bar/m.c0.investment)


def congestion(params, q, k, a, old):
    nu,l = params['nu'],params['l']
    load = (1-l)*q*(q/a)**(nu/(1-l))
    on = nu*l/(1+nu)*k*(a/k)**((1+nu)/l)
    return params['a']*(load+on)+params['chi']*(a-old)**2/(2*k)


def partial(fn, args, i):
    v = list(args)
    v[i] = v[i]+1j*PLAN['step']
    return fn(*v).imag/PLAN['step']


def line_partials(params, *args):
    g = lambda *x: congestion(params, *x)
    return (g(*args), partial(g,args,0), partial(g,args,2),
            -partial(g,args,1), -partial(g,args,3))


def static(m, case):
    """Elasticities and envelope at free instantaneous utilization, also off optimum."""
    d = cost_parameters(m,case)
    p,l = m.p,d['l']
    require((m.l,m.r,m.nsh)==(2,2,5) and np.array_equal(m.eps,SIGNS)
            and np.array_equal(m.prob,np.full(16,1/16)), 'Specific queue or kernel changed')
    coeff = peak(d['A']-m.A,d['chi']-m.chi,d['rho']-getattr(m,'change',0.))
    err, elastic, diff, extra = 0.,0.,0.,np.inf
    for k, r in product((.73*d['cap'],1.23*d['cap']),(.20,.47,.79)):
        q = r*k
        optimum = lambda q,k: k*(q/k)**l
        a = optimum(q,k)
        got = m.line_cost(q,k,a,a)
        mc = p.alpha_q*r**p.nu_q
        want = (q*mc/(1+p.nu_q),mc,0.,mc*r*p.nu_q/(1+p.nu_q),0.)
        err = max(err,peak(np.subtract(got,want)))
        elastic = max(elastic,abs(partial(optimum,[q,k],0)*q/a-l),
                      abs(partial(optimum,[q,k],1)*k/a-(1-l)))
        for mul in (.98,1.02):
            args = (q,k,mul*a,.99*a)
            require(q < mul*a < k, 'Interior test point')
            direct = line_partials(d,*args)
            diff = max(diff,peak(np.subtract(direct,m.line_cost(*args))))
            extra = min(extra,direct[0]-want[0])
    # Local Hessian of the unadjusted technology, measured in K units.
    plain = dict(d,chi=0.)
    def entry(a):
        return line_partials(plain,m.c0.q,d['cap'],a,d['A'])[2]
    u = d['A']
    step = 1.e-4*u
    h = (entry(u-2*step)-8*entry(u-step)+8*entry(u+step)-entry(u+2*step))/(12*step)
    hh = abs(h*d['cap']/d['h']-1)
    require(extra>0 and max(hh,err,elastic,diff,coeff)<PLAN['identity'], 'Line derivatives')
    return dict(nesting=err,elasticity=float(elastic),partials=diff,coefficient=coeff,
                curvature=float(hh),min_excess=float(extra))


def checkpoint(root, kind, i):
    """Use immutable snapshots. A partial sweep does not certify its uninspected cells."""
    mod = MOD[kind]
    case = list(mod.designs())[i]
    folder = root/DIR[kind]
    if kind=='lines':
        record = read(folder/'audit.json')
        require(record==read(mod.OUT),'Public/private line fingerprint')
        row = record['cases'][i]
        path = folder/'ir.csv'
        require(digest(path)==record['local_sha256'][path.name], 'Line response file')
        with path.open(encoding='utf-8-sig',newline='') as f:
            hit = [x for x in csv.DictReader(f) if int(x['id'])==i]
        require(len(hit)==1,'Response ID')
        load = np.array(json.loads(hit[0]['impulse']))
        hash_id = digest(path)
    else:
        record = read(folder/'start.json')
        a,b = ('result','pulse') if kind=='revision' else ('case','load')
        source = folder/f'{a}{i:03}.json'
        row = read(source)
        path = folder/f'{b}{i:03}.npy'
        require(row.get('id',i)==i and 'error' not in row and digest(path)==row['pulse'],
                'Saved checkpoint')
        load = np.load(path,allow_pickle=False)
        hash_id = digest(source)
    check_hashes(record,mod.FILES)
    require(record['plan']==mod.PLAN and row['case']==case and load.shape==(69,21,4),
            'Design or response size')
    return case,row,load,hash_id


def tangent(kind, case, row):
    if 'holdings' not in row['test']:
        m,q,s,g,_ = MOD[kind].solve(case)
    else:
        m = (starts.Starts if kind=='starts' else lines.Lines)(case)
        h = np.array(row['test']['holdings'])
        q = rev.news.queue(m,case)
        s = rev.lead.solve_linear(m,h[:2])
        require(peak(h-s['holdings'])<1e-13,'Holdings')
        g = rev.augment(m,q,s,case)
    r,v = rev.lead.leading(m,g)
    close(v,row['test']['variance'],1e-13)
    require(peak(r)<1.e-7 and g['gap']<1.e-8,'Tangent')
    return m,q,s,g


def match_loads(m,g,load):
    u = g['B']
    worst = 0.
    for expected in load:
        y = g['H']@u
        x = m.scale[:,None]*u[:m.ns]
        k = x[6]+np.array(m.p.ramp_weights)@x[9:11]
        a = x[20] if m.delayed else m.A*y[19]
        d = np.vstack((y[4],y[0],y[2],x[19]/m.c0.commitment,y[16],
                       k/m.K,a/m.A-k/m.K,y[0]-a/m.A,a-m.c0.q*y[0],k-a,
                       m.c0.investment*y[1]))
        worst = max(worst,peak(expected[[0,1,2,3,4,15,16,17,18,19,20]]-d))
        u = g['A']@u
    return worst


def commissioning(m,s):
    """One extra project, otherwise fixed controls. Monitor physical queues, no equilibrium claim."""
    x = np.repeat(m.center[None],2,axis=0)
    h = np.repeat(s['holdings'][None],2,axis=0)
    x[:,m.hslice] = h[:,:2]
    y = np.repeat(m.positive_anchor[None],2,axis=0)
    pulse = .05*m.c0.investment
    path = []
    for t in range(6):
        y[1,1] = y[0,1]+(pulse if t==0 else 0.)
        z = m.recover(x,y,h)
        path.append((z['capacity'][1]-z['capacity'][0])/pulse)
        x = m.successors(x,z)[:,0].copy()
        x[:,:4] = 0.
    dep = 1-m.p.depreciation
    return peak(np.array(path)-[0.,0.,0.,m.p.ramp_weights[0],dep*m.p.ramp_weights[1],dep**2])


class Replay:
    """Use the solved H and the same holding rule. Rebuild budgets and physical states directly."""
    def __init__(self,m,s,g,case):
        self.m,self.s,self.g,self.case = m,s,g,case
        self.d = cost_parameters(m,case)
        self.h = s['holdings']
        self.center = m.center.copy()
        self.center[m.hslice] = self.h[:2]
        self.rev = 'known' in case
        self.early = case.get('known',[])
        self.wait = {'current':0,'three':2}[case['schedule']]
        require(g['n']==m.ns+self.wait+4*self.rev, 'State count')
        require(case['norm']=='energy' and case['scale']==1, 'News normalization')
        self.account = 0.
        self.margin = np.inf

    def initial(self):
        x = self.center[None].copy()
        return self.shock(x,np.zeros((1,self.wait)))

    def shock(self, x, queue):
        m = self.m
        eps = np.tile(SIGNS,(len(x),1))
        z = np.repeat(x,16,axis=0)
        z[:,:4] = z[:,:4]*m.p.shock_persistence+eps*m.p.shock_scales
        old = np.repeat(queue,16,axis=0)
        if self.wait:
            z[:,0] += m.p.shock_scales[0]*((old.sum(axis=1)+eps[:,0])/np.sqrt(3)-eps[:,0])
            old = np.column_stack((eps[:,0],old[:,0]))
        v = np.column_stack(((z-self.center)/m.scale,old))
        if self.rev:
            v = np.column_stack((v,eps))
        return self.levels(z,v)

    def children(self,a):
        m = self.m
        x = a['x']
        p = m.p
        n = x.copy()
        n[:,4:6] = np.column_stack((a['q'],a['c']))
        n[:,6] = (1-p.depreciation)*(x[:,6]+x[:,10])
        n[:,7:11] = np.column_stack((x[:,8],a['j'],x[:,7],(1-p.depreciation)*x[:,9]))
        n[:,11:14] = a['next_bonds'][:,:3]
        n[:,14:16] = self.h[:2]
        n[:,16:20] = np.column_stack((a['forward'],a['planned'],a['inv'],a['due_next']))
        n[:,20] = a['chosen']
        if m.delayed:
            n[:,21] = a['active']
        return self.shock(n,a['v'][:,m.ns:m.ns+self.wait])

    def levels(self,x,v):
        m,g,d = self.m,self.g,self.d
        p = m.p
        y = m.positive_anchor*np.exp(v@g['H'].T)
        q,j,c,w,P,F,b = y[:,:7].T
        cons = y[:,7:11]
        inv = y[:,17]-m.qref
        l = m.loss
        L = x[:,19]
        due = (1-m.late)*c+m.late*x[:,5]
        E = m.e*due/l
        X = (1-m.e)*L+E
        T = m.tau*X
        gap = T-m.theta*q
        charge = m.xi*gap
        delivered = q+l*x[:,18]-inv
        ds = delivered-X
        hurry = m.share*(delivered-E)-l*x[:,18]
        U = m.u*np.maximum(hurry,0.)
        K = x[:,6]+x[:,9:11]@p.ramp_weights
        A = x[:,20] if m.delayed else y[:,19]
        old = x[:,20+m.delayed]
        V,mc,entry,rent,saving = line_partials(d,q,K,A,old)
        # Real costs, not financial transfers. Keep the old production-adjustment term.
        material,pj = p.m_bar*np.exp(x[:,1]),p.pj_bar*np.exp(x[:,2])
        cq = material*q+V+p.adjustment_q*(q-x[:,4])**2/2
        cj = (pj*j+p.chi_j*j*j/2+p.congestion*j*(x[:,7]+x[:,8])
              +d['rho']*(j-x[:,8])**2/2)
        R = x[:,17].copy()
        if self.rev:
            R += m.c0.q*(v[:,-4:]@g['r'][-4:])
        h = self.case.get('ratio',0.)
        extra = (m.k*((q-R)**2+h*(R-x[:,17])**2)+U**2/m.u+m.xi*gap**2)/2
        ac = p.adjustment_c*(c-x[:,5])**2/2
        store = p.storage_linear*inv+p.storage_quadratic*inv**2/2
        # Owner-by-owner primitive accounts: the processor buys half the toll inputs.
        fee = P-material/2+charge
        payment = P*(delivered-T)+fee*T-m.share*U*E
        rev_b = P*ds/p.alpha_s
        nd = p.labor_share*rev_b/w
        yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*ds**p.alpha_s*L**p.alpha_c
        pb,p0 = rev_b/yb,w/p.a0
        omega = p.omega_bar/(p.omega_bar+(1-p.omega_bar)*np.exp(-x[:,0]))
        output = yb*pb**p.epsilon/omega
        y0 = (1-omega)*p0**(-p.epsilon)*output
        nw = nd+y0/p.a0+q/p.al
        income = np.column_stack((w*nw,
            payment-w*q/p.al-(cq-material*T/2)-cj-extra-store,
            rev_b-w*nd-payment-material*T/2-ac-p.storage_linear*E,0*q))
        positions = np.column_stack((x[:,14:16],-x[:,14:16].sum(1)))
        income[:,1:] += positions*(P-x[:,16])[:,None]
        bonds = np.column_stack((x[:,11:14],-x[:,11:14].sum(1)))
        raw = (bonds+income-cons)/b[:,None]
        residual = raw.sum(1)
        price = (1-omega)*p0**(1-p.epsilon)+omega*pb**(1-p.epsilon)-1
        resource = output-cons.sum(1)-cq-cj-extra-store-ac-p.storage_linear*E
        self.account = max(self.account,peak(b*residual-output*price-resource))
        # Asset clearing leaves exactly the raw-sum gap on owner F off equilibrium.
        raw[:,3] -= residual
        self.margin = min(self.margin,float(np.min([A-q,K-A,j,hurry,inv,ds,q-T-(1-m.tau)*E,
                       (1-m.share)*(delivered-E)-m.tau*(1-m.e)*L,fee-m.share*U,
                       b*raw[:,3]-p.collateral_bar*np.exp(x[:,3])*P*abs(self.h[2])])),
                       float(np.min(raw[:,:3]-p.debt_floors)))
        z = dict(x=x,v=v,y=y,q=q,j=j,c=c,w=w,spot=P,forward=F,bond_price=b,consumption=cons,
                 shadow=y[:,11:16],planned=y[:,16],inv=inv,shadow_due=y[:,18]-m.pref,
                 chosen=y[:,19],active=A,capacity=K,due=L,due_next=due,ds=ds,U=U,hurry=hurry,
                 mc=mc,rent=rent,activation=entry,changing=saving,cq=cq,cj=cj,ac=ac,
                 extra=extra,storage=store,fee=fee,charge=charge,toll=T,output=output,nw=nw,
                 raw_bond_sum=residual,next_bonds=raw,price=price,resource=resource,m=material,
                 pj=pj,revision=R,interim=R-x[:,17],deviation=q-R,revenue=rev_b,
                 derivative=d['rho']*(j-x[:,8]))
        if m.delayed:
            z['line_shadow'] = y[:,20]-m.marginal_scale
        return z


    def against_code(self,z):
        """Compare recoveries only after computing the direct account."""
        m = self.m
        if self.rev:
            x,b = rev.ed.revised(m,self.s,self.g,self.case,z['v'])
        else:
            x = z['x']
            b = m.recover(x,z['y'],np.tile(self.h,(len(x),1)))
        keys = set(z).intersection(b)
        require({'raw_bond_sum','next_bonds','extra','cq','cj','activation','changing'}<=keys,
                'Recovery fields')
        self.account = max(self.account,peak(x-z['x'],*[b[k]-z[k] for k in keys]))
        return x,b

    def interim(self,a):
        """Conditional FOC within each early information set, grouping independently of ed.groups."""
        m = self.m
        mult = (a['consumption'][:,1]/m.c0.consumption[1])**(-m.p.gamma[1])
        u = (mult*(self.case['ratio']*a['interim']-a['deviation'])).reshape(-1,16)
        result = np.empty_like(u)
        for sign in product((-1.,1.),repeat=len(self.early)):
            select = np.all(SIGNS[:,self.early]==sign,axis=1)
            result[:,select] = u[:,select].mean(axis=1,keepdims=True)
        return result.ravel()

    def residuals(self,a,f):
        """Direct level conditions, including three unscaled futures Euler equations."""
        m = self.m
        p = m.p
        x = a['x']
        now = a['consumption']
        sdf = p.beta*(f['consumption']/np.repeat(now,16,axis=0))**(-np.array(p.gamma))
        def weighted(values,owner=1):
            return (sdf[:,owner]*values).reshape(-1,16).mean(axis=1)
        q,j,c = a['q'],a['j'],a['c']
        w,w1 = a['shadow'].T,f['shadow'].T
        rent = a['rent']
        b = a['bond_price'][:,None]-sdf.reshape(-1,16,4).mean(axis=1)
        spread = f['spot']-np.repeat(a['forward'],16)
        futures = [weighted(spread,k) for k in (1,2,3)]
        qgap = (a['spot']-a['w']/p.al-a['m']-a['mc']-p.adjustment_q*(q-x[:,4])
              +p.adjustment_q*weighted(f['q']-np.repeat(q,16))-m.k*a['deviation']
              -m.share*a['U']+m.theta*a['charge'])
        jgap = a['pj']+p.chi_j*j+p.congestion*(x[:,7]+x[:,8])+a['derivative']-weighted(w1[2])
        cgap = (p.adjustment_c*(c-x[:,5])-(1-m.late)*a['shadow_due']
                -weighted(m.late*f['shadow_due']+p.adjustment_c*(f['c']-np.repeat(c,16)),2))
        dep = 1-p.depreciation
        cap = [w[0]-rent-dep*weighted(w1[0]),
               w[1]+p.congestion*j-weighted(w1[3]),
               w[2]+p.congestion*j-a['derivative']-weighted(w1[1]),
               w[3]-p.ramp_weights[0]*rent-dep*weighted(w1[4]),
               w[4]-p.ramp_weights[1]*rent-dep*weighted(w1[0])]
        plan = weighted(np.repeat(a['planned'],16)-f['revision' if self.early else 'q'])
        value = a['spot']-m.share*a['U']
        inv = (value+p.storage_linear+p.storage_quadratic*a['inv']
               -m.loss*weighted(f['spot']+(1-m.share)*f['U']))
        delivered = (a['shadow_due']+m.e/m.loss*(value+m.tau*a['charge']+p.storage_linear)
                    -weighted(p.alpha_c*f['revenue']/f['due']-(1-m.e)*(f['spot']+m.tau*f['charge']),2))
        net = a['activation']-weighted(f['changing'])
        activation = [weighted(f['line_shadow']),net-a['line_shadow']] if m.delayed else [net]
        wage = a['w']-p.labor_weight*a['nw']**p.labor_elasticity_power*now[:,0]**p.gamma[0]
        return np.column_stack([a['price'],wage,a['raw_bond_sum'],qgap,jgap,cgap,b,*futures,
                                *cap,plan,inv,delivered,*activation])

    def reference(self,a,f):
        """Unscaled shadow and project rows from the actual implementation."""
        m = self.m
        x,z = self.against_code(a)
        _,b = self.against_code(f)
        onward = m.successors(x,z)
        if self.wait:
            old = a['v'][:,m.ns:m.ns+self.wait]
            shift = (old.sum(1)[:,None]+SIGNS[None,:,0])/np.sqrt(3)-SIGNS[None,:,0]
            onward[:,:,0] += m.p.shock_scales[0]*shift
        self.account = max(self.account,peak(onward.reshape(-1,m.ns)-f['x']))
        future = {k:y.reshape(len(a['x']),16,*y.shape[1:]) for k,y in b.items()}
        r = m.conditions(x,z,future,False).reshape(-1,m.nu)
        norm = m.conditions(x,z,future,True).reshape(-1,m.nu)
        scale = np.r_[m.c0.spot,m.p.pj_bar,m.positive_anchor[11:16],
                      np.full(1+m.delayed,m.marginal_scale)]
        cols = [3,4,13,14,15,16,17,*range(21,m.nu)]
        self.account = max(self.account,peak(r[:,cols]-norm[:,cols]*scale))
        return r

    def unroll(self,a,f,r,deep):
        """Evaluate E15 and E16 on actual non-equilibrium paths. Keep all residual terms."""
        m,p,d = self.m,self.m.p,self.d
        q0 = a['consumption'][0,1]
        def sdf(z,n):
            return p.beta**n*(z['consumption'][:,1]/q0)**-p.gamma[1]
        def E(weight,values):
            return (weight*values).mean()
        f2 = self.children(f)
        f3 = self.children(f2)
        w1,w2,w3 = sdf(f,1),sdf(f2,2),sdf(f3,3)
        r1 = self.reference(f,f2)
        r2 = self.reference(f2,f3)
        # Direct gradient of the three-date discounted flow costs, holding other choices fixed.
        j = a['j'][0]
        x = a['x'][0]
        def path(j0):
            def expense(z,value,last,older):
                return (z['pj']*value+p.chi_j*value**2/2+p.congestion*value*(last+older)
                        +d['rho']*(value-last)**2/2)
            return (expense(a,j0,x[8],x[7])[0]+E(w1,expense(f,f['j'],j0,x[8]))
                   +E(w2,expense(f2,f2['j'],np.repeat(f['j'],16),j0))
                   -j0*E(w3,f3['shadow'][:,3]))
        gradient = partial(path,[j],0)
        future = E(w1,d['rho']*(f['j']-j))
        expanded = (a['pj'][0]+p.chi_j*j+p.congestion*(x[7]+x[8])+d['rho']*(j-x[8])
                    +p.congestion*(E(w1,f['j'])+E(w2,f2['j']))-future-E(w3,f3['shadow'][:,3]))
        recorded = r[4]+E(w1,r1[:,15])+E(w2,r2[:,14])
        deep['gradient'] = max(deep['gradient'],peak(gradient-expanded))
        deep['elimination'] = max(deep['elimination'],peak(recorded-expanded))
        deep['expanded_E16'] = max(deep['expanded_E16'],peak(expanded))
        deep['lost_or_twice'] = max(deep['lost_or_twice'],peak(future))
        if m.delayed:
            # The shadow is a marginal cost. Its sign is the opposite of a value derivative.
            def choose(active):
                return (E(w1,congestion(d,f['q'],f['capacity'],active,a['active'][0]))
                        +E(w2,congestion(d,f2['q'],f2['capacity'],f2['active'],active)))
            line = partial(choose,[a['chosen'][0]],0)
            nested = r[21]+E(w1,r1[:,22])
            deep['advance_line'] = max(deep['advance_line'],peak(line-nested))


    def check(self,kind,q,row):
        m,s,g = self.m,self.s,self.g
        a = self.initial()
        f = self.children(a)
        raw = self.residuals(a,f)
        base = self.reference(a,f)
        fields = [*range(11),*range(13,18),*range(19,m.nu)]
        discrepancy = peak(base[:,fields]-raw[:,fields])
        labels = LABELS.copy()
        if m.delayed:
            labels.append('line_shadow')
        if self.early:
            raw = np.column_stack((raw,self.interim(a),self.interim(f).reshape(16,16)))
            labels += ['interim']+['interim_next']*16
        if self.rev:
            ref = starts.original_raw(m,q,s,g,self.case,1.)
            discrepancy = max(discrepancy,peak(ref-raw))
        else:
            discrepancy = max(discrepancy,peak(base[:,18]-raw[:,18]))
        direct = np.abs(raw).max(axis=1)
        worst = np.argmax(np.abs(raw),axis=1)
        failures = int(np.sum(direct>PLAN['tol']))
        require(failures==row['raw']['failed'], 'Failed signs disagree')
        discrepancy = max(discrepancy,abs(float(direct.max())-row['raw']['peak']))
        # Every current sign, no rejection or one-off state repair.
        deep = dict(gradient=0.,elimination=0.,expanded_E16=0.,advance_line=0.,lost_or_twice=0.)
        diagnostics = []
        for i in range(16):
            x0 = {k:x[i:i+1] for k,x in a.items()}
            x1 = {k:x[16*i:16*(i+1)] for k,x in f.items()}
            self.unroll(x0,x1,base[i],deep)
            diagnostics.append(dict(sign=i,worst=labels[worst[i]],peak=float(direct[i]),
                resource=float(a['resource'][i]),raw_vector=json.dumps(raw[i].tolist())))
        require(max(discrepancy,self.account,deep['elimination'],deep['gradient'],
                    deep['advance_line'])<PLAN['identity'],'Budget, FOC or envelope mismatch')
        return dict(raw_diff=discrepancy,accounts=self.account,deep=deep,margin=float(self.margin),
                    failures=failures,peak=float(direct.max()),resource=peak(a['resource']),
                    worst=labels[worst[np.argmax(direct)]],
                    columns={k:peak(raw[:,[j for j,x in enumerate(labels) if x==k]])
                             for k in dict.fromkeys(labels)}),diagnostics


def project_curvature(p):
    # A lower bound for discounted quadratic costs at the deterministic anchor only.
    return float(p.chi_j-2*p.congestion*sum(p.beta**(i/2) for i in range(1,p.construction_lag)))


def nesting(root):
    matches = []
    for i,kind,j in [(0,'lines',50),(2,'revision',304)]:
        a,_,x,_ = checkpoint(root,'starts',i)
        b,_,y,_ = checkpoint(root,kind,j)
        require(all(a[k]==v for k,v in b.items()) and a['project']==0 and
                a['known']==b.get('known',[]),'Different start baseline')
        matches.append(peak(x-y))
    return matches


def audit_one(root,kind,i):
    case,row,load,source = checkpoint(root,kind,i)
    m,q,s,g = tangent(kind,case,row)
    check = static(m,case)
    check['commissioning'] = commissioning(m,s)
    match = match_loads(m,g,load)
    replay = Replay(m,s,g,case)
    result,details = replay.check(kind,q,row)
    return dict(family=kind,index=i,design=case,static=check,match=match,
                discounted_floor=project_curvature(m.p),source_sha256=source,**result),details


def validate(v):
    check_hashes(v,FILES)
    ids = [(kind,i) for kind,lst in PLAN['ids'].items() for i in lst]
    require(v['plan']==PLAN and [(r['family'],r['index']) for r in v['cases']]==ids,
            'Design selection')
    require(len(v['no_charge_matches'])==2 and max(v['no_charge_matches'])<PLAN['identity'],
            'Project nesting')
    for row in v['cases']:
        c = row['design']
        require(c==list(MOD[row['family']].designs())[row['index']], 'Design')
        deep = row['deep']
        require(max(row['raw_diff'], row['accounts'], row['match'], deep['elimination'],
                    deep['gradient'], deep['advance_line'],
                    *[s for k,s in row['static'].items() if k!='min_excess'])<PLAN['identity'],
                'Independent cross-check')
        require(row['static']['min_excess']>0 and row['discounted_floor']>0 and
                (deep['lost_or_twice']>0)==(c.get('project',0)>0),'Mechanism check')
        close(row['peak'],max(row['columns'].values()),1.e-12)
        require(row['peak']>PLAN['tol'] and row['failures']==16 and row['margin']>0,
                'Report all observed failures and any out-of-domain signs')
    return v


def run(root,out):
    out = private_directory(out)
    sig = fingerprints(FILES)
    results, signs = [], []
    for kind,indices in PLAN['ids'].items():
        for i in indices:
            res,details = audit_one(root,kind,i)
            results.append(res)
            signs.extend(dict(family=kind,index=i,**d) for d in details)
            print(kind,i,res['raw_diff'],res['peak'],res['worst'],res['margin'],flush=True)
    v = validate(dict(plan=PLAN,sha256_lf=sig,cases=results,no_charge_matches=nesting(root)))
    return finish(out,v,{'signs.csv':signs})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    report = run(a.root,a.out)
    if a.publish:
        write_json(OUT,report)
