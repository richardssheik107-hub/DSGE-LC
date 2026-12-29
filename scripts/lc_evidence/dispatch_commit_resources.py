"""#793. Original budget and static-use inputs on the two #789 target levels.

Node fields use suffix 1 for the eight children, 2 for the 64 grandchildren.
M1/M2 are unweighted incoming SDFs in W,I,D,F order. Physical prob1/prob2
are .125 per retained branch. The native collateral columns preserve the
minus and plus sign conditional on the original retained predecessor, each
with probability .0625. Nonnegative collateral persistence makes the
retained plus predecessor the tighter ancestral path.
Parent fields anchor the incoming budgets. Fees are in original model units.
"""
import json
from pathlib import Path

import numpy as np

from . import (dispatch_accounts as accounts, dispatch_buyer_inputs as buyer,
               dispatch_commit_inputs as commit, delivery_budget)
from .record import ROOT, digest, fingerprints, read, require

FILES = list(dict.fromkeys([*commit.FILES,*buyer.FILES,*accounts.FILES,*delivery_budget.FILES,
                            Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_commit_resources.py']))
DAYS, COUNTS, TOL = commit.DAYS, commit.COUNTS, 1.e-8
ADDRESS = commit.ADDRESS
ROUTES = ('sc','mica','salt')
OWNERS = ('W','I','D','F')
ARCHIVES = ((768,buyer),(789,commit))
PARENT = ('parent_cons','parent_next_bonds','parent_h','parent_F','parent_bond',
          'parent_Q','parent_planned','terminal_layer')
CONSTANT = ('a0 A al alpha_n alpha_s alpha_c epsilon chi eta gamma beta debt_floors volume unit '
            'storage_linear storage_quadratic k_stock loss tau share u flex_k flex_star '
            'adjustment_c adjustment_q k_plan xi theta material_base r0 mu cell_b cell_slopes '
            'line_scale line_eta line_chi line_shares kR kB feed_unit costs_proved collateral_persistence').split()
NODE = ('P F Q Q_prev flex picked held U free free_prev C Cprev due due_next q_point q_advance '
        'reserve batch point advance fee charge planned planned_prev omega wage p0 pb output y0 '
        'yb nw nd bond cons old_bonds next_bonds old_h h old_F collateral collateral_lo collateral_hi '
        'collateral_room_lo collateral_room_hi M prob native_prob layer terminal material cq cj ac '
        'extra stock_cost stock_adjustment advance_custody dispatch_bill held_bill receiving_bill '
        'rush_bill plan_bill toll_mismatch_bill material_bill production_adjustment line_bill '
        'real_cost toll line_capacity route_activity route_prev_activity route_own route_toll '
        'route_own_cap route_toll_cap raw_start raw_buy raw_use raw_end raw_fee').split()
ORDER = (*ADDRESS,*PARENT,*CONSTANT,*(k+s for s in ('1','2') for k in NODE))
TAIL = dict(parent_cons=(4,),parent_next_bonds=(4,),parent_h=(3,),gamma=(4,),debt_floors=(3,),
            cell_slopes=(3,),line_shares=(3,),feed_unit=(2,),cons=(4,),old_bonds=(4,),next_bonds=(4,),
            old_h=(3,),h=(3,),M=(4,),native_prob=(2,),
            **{k:(3,) for k in NODE if k.startswith('route_')},
            **{k:(2,) for k in ('raw_start','raw_buy','raw_use','raw_end')})
close = commit._close


def signature():
    return commit.pairs.fingerprint(fingerprints(FILES))


def _const(r,key,d):
    y = np.asarray(r[key])
    axes = np.ndim(r['lag'])
    return y.reshape((*y.shape[:axes],*(1,)*d,*y.shape[axes:]))


def _coefficients(r,s):
    return lambda key: _const(r,key,int(s))


def static_at(r, flex, *, suffix='1', Q=None, picked=None):
    """Exact conditional CES and worker static allocation, fixing spot P.

    Wage, p0/pb, consumption_W, yb/output and labour are recomputed, not priced
    at the baseline real wage. Works for a complete panel or one parent row.
    """
    require(suffix in ('1','2'),'Child or grandchild layer')
    c = _coefficients(r,suffix)
    P, omega = (r[k+suffix] for k in ('P','omega'))
    Q = r['Q'+suffix] if Q is None else np.asarray(Q)
    L = r['picked'+suffix] if picked is None else np.asarray(picked)
    f = np.asarray(flex)
    ell, sigma = c('alpha_n'),c('epsilon')
    require(np.all(np.isfinite(f)) and np.all(np.isfinite(Q)) and np.all(np.isfinite(L))
            and np.all(f>0.) and np.all(L>0.) and np.all(Q>=0.) and np.all(P>0.)
            and np.all((omega>0.)&(omega<1.)) and np.all(sigma>1.) and np.all(ell>0.),
            'Positive conditional technology and CES supports')
    price = P+c('flex_k')*np.maximum(f-c('flex_star'),0.)
    sales = price*f/c('alpha_s')
    g = ((1.-ell)*np.log(sales)-np.log(c('A'))-ell*np.log(ell)
         -c('alpha_s')*np.log(f)-c('alpha_c')*np.log(L))
    slope = sigma-1.
    u0 = np.log1p(-omega)+slope*np.log(c('a0'))
    u1 = np.log(omega)-slope*g
    lo = np.maximum(u0/slope,u1/(slope*ell))
    hi = np.maximum((u0+np.log(2.))/slope,(u1+np.log(2.))/(slope*ell))
    for _ in range(52):
        mid = (lo+hi)/2.
        index = np.logaddexp(u0-slope*mid,u1-slope*ell*mid)
        lo,hi = np.where(index>0.,mid,lo),np.where(index>0.,hi,mid)
    w = np.exp((lo+hi)/2.)
    nd = ell*sales/w
    yb = c('A')*nd**ell*f**c('alpha_s')*L**c('alpha_c')
    pb, p0 = sales/yb, w/c('a0')
    Y = yb*pb**sigma/omega
    y0 = (1.-omega)*p0**(-sigma)*Y
    N = nd+y0/c('a0')+Q/c('al')
    cw = (w/(c('chi')*N**c('eta')))**(1./c('gamma')[...,0])
    return dict(wage=w,p0=p0,pb=pb,nd=nd,yb=yb,output=Y,y0=y0,nw=N,consumption_W=cw,
                flex_price=price)


def _constants(t,n):
    m,p = t.m,t.m.p
    require(delivery_budget.costs_proved(m),'Certified manufacturing cost floor')
    r0 = m.c0.q/m.A
    raw = dict(a0=p.a0,A=p.ab*p.fixed_factor**p.phi,al=p.al,alpha_n=p.labor_share,alpha_s=p.alpha_s,
               alpha_c=p.alpha_c,epsilon=p.epsilon,chi=p.labor_weight,eta=p.labor_elasticity_power,
               gamma=p.gamma,beta=p.beta,debt_floors=p.debt_floors,volume=t.volume,unit=t.unit,
               storage_linear=p.storage_linear,storage_quadratic=p.storage_quadratic,
               k_stock=m.factor*m.c0.spot/m.c0.q,loss=m.loss,tau=m.tau,share=m.share,u=m.u,
               flex_k=m.flex_k,flex_star=m.c0.flexible,adjustment_c=p.adjustment_c,
               adjustment_q=p.adjustment_q,k_plan=m.k,xi=m.xi,theta=m.theta,material_base=p.m_bar,
               r0=r0,mu=p.alpha_q*r0**m.b,cell_b=m.b,cell_slopes=m.slopes,
               line_scale=m.cscale,line_eta=m.eta,line_chi=m.chi,line_shares=m.shares,
               kR=m.kR,kB=m.kB,feed_unit=m.feed0,costs_proved=1.,
               collateral_persistence=p.shock_persistence[3])
    return {k:np.broadcast_to(np.asarray(raw[k],dtype=float),(n,*TAIL.get(k,()))).copy() for k in CONSTANT}


def _node(t,x,z,full,prev,layer,last):
    m,p = t.m,t.m.p
    # #789 supplies dated quantities and exact dispatch prices. Add the
    # transaction/production rows that are not in that compact archive.
    r = commit._node(t,x,z)
    extra = dict(wage='w',p0='p0',output='output',y0='y0',nw='nw',nd='nd',omega='omega',
                 bond='bond_price',next_bonds='next_bonds',h='h',collateral='collateral',
                 cq='cq',cj='cj',ac='ac',extra='extra',stock_cost='storage',
                 stock_adjustment='adjustment',dispatch_bill='dispatch_bill',toll='toll',
                 line_bill='line_expense',raw_fee='raw_cost')
    r.update({k:z[v] for k,v in extra.items()})
    r['Q_prev'],r['planned_prev'],r['old_F'] = x[:,4],x[:,17],x[:,16]
    r['old_bonds'] = np.column_stack((x[:,11:14],-x[:,11:14].sum(1)))
    r['old_h'] = np.column_stack((x[:,14:16],-x[:,14:16].sum(1)))
    r['material'] = p.m_bar*np.exp(x[:,1])
    r['material_bill'] = r['material']*r['Q']
    r['production_adjustment'] = .5*p.adjustment_q*(r['Q']-r['Q_prev'])**2
    r['rush_bill'] = .5*r['U']**2/m.u
    r['plan_bill'] = .5*m.k*(r['Q']-r['planned_prev'])**2
    r['toll_mismatch_bill'] = .5*m.xi*(r['toll']-m.theta*r['Q'])**2
    r['advance_custody'] = p.storage_linear*r['q_advance']
    r['held_bill'] = p.storage_linear*r['held']
    r['receiving_bill'] = .5*m.flex_k*np.maximum(r['flex']-m.c0.flexible,0.)**2
    r['real_cost'] = sum(r[k] for k in ('cq','cj','ac','extra','stock_cost','stock_adjustment',
                                        'advance_custody','dispatch_bill'))
    r['route_activity'] = np.column_stack([z['a_'+k] for k in ROUTES])
    r['route_prev_activity'] = x[:,20:23]
    r['line_capacity'] = x[:,6]+x[:,9:11]@p.ramp_weights
    r['route_own_cap'] = r['route_activity']*m.other
    r['route_toll_cap'] = r['route_activity']*(m.ded*m.mix)
    r['route_toll'] = np.column_stack([z['toll_'+k] for k in ROUTES])
    r['route_own'] = np.column_stack([z['q_'+k] for k in ROUTES])-r['route_toll']
    r['raw_start'] = x[:,25:27]
    for key in ('raw_buy','raw_use','raw_end'):
        r[key] = z[key]
    r['collateral_lo'],r['collateral_hi'] = full['collateral'][::2],full['collateral'][1::2]
    for k in ('lo','hi'):
        r['collateral_room_'+k] = (r['bond']*r['next_bonds'][:,3]
                                     -r['collateral_'+k]*r['P']*abs(r['h'][:,2]))
    r['M'] = p.beta*(np.repeat(prev['consumption'],8,axis=0)/r['cons'])**np.asarray(p.gamma)
    native_prob = np.tile(m.prob.reshape(8,2),(len(x)//8,1))
    r['native_prob'],r['prob'] = native_prob,native_prob.sum(1)
    r['layer'],r['terminal'] = np.full(len(x),float(layer)),np.full(len(x),float(layer==last))
    book = accounts.detail(t,x,z)
    for k in (*(f'E33.budget_{i}' for i in OWNERS),'E38.final_resources_redundant_audit'):
        close('original '+k,book['errors'][k],0.,TOL)
    return r


def extract(t,x,v,j,k):
    """Replay the original two layers, duplicating saved controls by native sign."""
    require(len(x)==len(v)==5 and j in (1,2) and t.closure=='worker','Original worker terminal tree')
    last = len(x)-1
    parent = t.allocation(x[j-1],v[j-1])
    step = commit.finance.settlement.rows._successors
    full1, first = step(t,x[j-1],parent,x[j],v[j])
    full2, second = step(t,x[j],first,x[j+1],v[j+1])
    n = len(x[j-1])
    require((n,len(x[j]),len(x[j+1]))==(8**(j-1),8**j,8**(j+1)),'Original node layout')
    r = dict(pair=np.full(n,float(k)),parent=np.arange(n,dtype=float),lag=np.full(n,float(j)),
             parent_cons=parent['consumption'],parent_next_bonds=parent['next_bonds'],
             parent_h=parent['h'],parent_F=parent['forward'],parent_bond=parent['bond_price'],
             parent_Q=parent['q'],parent_planned=parent['planned'],terminal_layer=np.full(n,float(last)),
             **_constants(t,n))
    for d,(z,f,prev) in enumerate(((first,full1,parent),(second,full2,first)),1):
        node = _node(t,x[j+d-1],z,f,prev,j+d-1,last)
        shape = (n,)+(8,)*d
        r.update({k+str(d):node[k].reshape((*shape,*TAIL.get(k,()))) for k in NODE})
    return r


def _cost(r,s):
    c,x = _coefficients(r,s),lambda k:r[k+s]
    for k,y in (
            ('material_bill',x('material')*x('Q')),
            ('production_adjustment',.5*c('adjustment_q')*(x('Q')-x('Q_prev'))**2),
            ('cq',x('material_bill')+x('production_adjustment')+x('line_bill')),
            ('rush_bill',.5*x('U')**2/c('u')),
            ('plan_bill',.5*c('k_plan')*(x('Q')-x('planned_prev'))**2),
            ('toll_mismatch_bill',.5*c('xi')*(x('toll')-c('theta')*x('Q'))**2),
            ('extra',x('rush_bill')+x('plan_bill')+x('toll_mismatch_bill')),
            ('stock_cost',c('storage_linear')*x('free')+.5*c('storage_quadratic')*x('free')**2),
            ('stock_adjustment',.5*c('k_stock')*(x('free')-x('free_prev'))**2),
            ('ac',.5*c('adjustment_c')*(x('C')-x('Cprev'))**2),
            ('advance_custody',c('storage_linear')*x('q_advance')),
            ('held_bill',c('storage_linear')*x('held')),
            ('receiving_bill',.5*c('flex_k')*np.maximum(x('flex')-c('flex_star'),0.)**2),
            ('dispatch_bill',x('held_bill')+x('receiving_bill'))):
        close(k+s,x(k),y,TOL)
    require((x('cq')>=x('material_bill')-TOL).all(),'Original production cost exceeds material floor')
    # Independently rebuild the submitted production cell bill, not a
    # restriction on the possible bill when candidate volume/activity varies.
    K = x('line_capacity')[...,None]
    a = x('route_activity')
    operating = c('line_scale')[...,None]*K*(a/K)**c('line_eta')[...,None]/c('line_eta')[...,None]
    operating += .5*c('line_chi')[...,None]*(a-x('route_prev_activity'))**2/K
    line = (operating*c('line_shares')).sum(-1)
    for role,slope in (('own',c('cell_slopes')),('toll',(c('mu')*c('cell_b')/c('r0'))[...,None])):
        vol,cap = (x(k) for k in ('route_'+role,'route_'+role+'_cap'))
        g = vol/cap-c('r0')[...,None]
        line += (cap*((c('mu')*c('r0')/(1.+c('cell_b')))[...,None]
                      +c('mu')[...,None]*g+.5*slope*g*g)).sum(-1)
    close('raw flow'+s,x('raw_end'),x('raw_start')+x('raw_buy')-x('raw_use'))
    raw = .5*(c('feed_unit')*(c('kR')[...,None]*(x('raw_buy')-1.)**2
                             +c('kB')[...,None]*x('raw_end')**2)).sum(-1)
    close('raw cost'+s,x('raw_fee'),raw,TOL)
    close('production line bill'+s,x('line_bill'),line+raw,TOL)
    close('total real cost'+s,x('real_cost'),sum(x(k) for k in
          ('cq','cj','ac','extra','stock_cost','stock_adjustment','advance_custody','dispatch_bill')),TOL)


def _budget(r,s):
    c,x = _coefficients(r,s),lambda k:r[k+s]
    old,now = x('old_bonds'),x('next_bonds')
    owed = x('old_h')*(x('P')-x('old_F'))[...,None]
    invoice = x('P')*x('flex')+x('point')*x('q_point')+x('advance')*x('q_advance')
    dispatch_bill = x('dispatch_bill')
    seller_cost = x('real_cost')-x('ac')-dispatch_bill
    income = np.stack((x('wage')*x('nw'),
                       invoice-seller_cost-x('wage')*x('Q')/c('al')+owed[...,0],
                       x('pb')*x('yb')-x('wage')*x('nd')-invoice-x('ac')-dispatch_bill+owed[...,1],
                       owed[...,2]),axis=-1)
    close('E33 all owners'+s,x('cons')+x('bond')[...,None]*now,old+income,TOL)
    close('E38 total resource'+s,x('output'),x('cons').sum(-1)+x('real_cost'),TOL)
    for k in ('old_bonds','next_bonds','old_h','h'):
        close('clearing '+k+s,x(k).sum(-1),0.,TOL)
    for h in ('old_h','h'):
        require((abs(x(h))<=c('volume')[...,None]+TOL).all(),'Original position limits')
    for b in (old,now):
        require((b[...,:3]>=c('debt_floors')-TOL).all(),'Original borrowing floors')
    require((x('collateral_lo')>0.).all() and (x('collateral_hi')>x('collateral_lo')).all(),
            'Distinct original collateral signs')
    close('retained sign'+s,x('collateral'),x('collateral_hi'))
    for k in ('lo','hi'):
        room = now[...,3]*x('bond')-x('collateral_'+k)*x('P')*abs(x('h')[...,2])
        close('collateral '+k+s,x('collateral_room_'+k),room,TOL)
        require((room>=-TOL).all(),'Feasible original collateral on both signs')


def _transition(r,s):
    x = lambda k:r[k+s]
    if s=='1':
        prev = {k:r['parent_'+k] for k in ('cons','next_bonds','h','F','bond','Q','planned')}
    else:
        prev = {k:r[k+'1'] for k in ('cons','next_bonds','h','F','bond','Q','planned')}
    for later,earlier in (('old_bonds','next_bonds'),('old_h','h'),('old_F','F'),
                          ('Q_prev','Q'),('planned_prev','planned')):
        a = prev[earlier]
        close('unchanged predecessor '+later+s,x(later),np.expand_dims(a,-2 if later in ('old_bonds','old_h') else -1))
    c = _coefficients(r,s)
    close('incoming all-owner SDF'+s,x('M'),c('beta')[...,None]*
          (prev['cons'][...,None,:]/x('cons'))**c('gamma'))
    close('conditional retained probabilities'+s,x('prob'),.125)
    close('both native probabilities'+s,x('native_prob'),.0625)
    mass = (x('M')*x('prob')[...,None]).sum(-2)
    close('incoming W/I/F bond Euler'+s,mass[...,[0,1,3]],prev['bond'][...,None],TOL)
    gap = prev['bond']-mass[...,2]
    strict = prev['next_bonds'][...,2]-(r['debt_floors'][...,2] if s=='1' else r['debt_floors'][:,2,None])
    require((gap>=-TOL).all() and (strict>=-TOL).all(),'Buyer debt and Euler sign')
    close('incoming D debt complementarity'+s,strict*gap,0.,TOL)
    total = (x('M')[...,1:]*x('prob')[...,None]*(x('P')-prev['F'][...,None])[...,None]).sum(-2)
    require((total[...,0]<0.).all() and (total[...,1]>0.).all(),'Original I/D signed premium')
    close('financial valuation'+s,total[...,2],0.,TOL)


def validate(r,day):
    require(day in DAYS and tuple(r)==ORDER,'Exact #793 window and fields')
    n = 64 if day=='2026-03' else 8
    for k in (*ADDRESS,*PARENT,*CONSTANT):
        z = r[k]
        require(z.shape==(n,*TAIL.get(k,())) and z.dtype.kind=='f' and np.isfinite(z).all(),'Finite parent field '+k)
    close('pair order',r['pair'],np.repeat(np.arange(8),n//8),0.)
    close('parent order',r['parent'],np.tile(np.arange(n//8),8),0.)
    close('lag',r['lag'],buyer.base.lag(day),0.)
    close('terminal level',r['terminal_layer'],4.,0.)
    for k in ('chi','eta','costs_proved'):
        close('original worker and cost premise '+k,r[k],1.,0.)
    close('original gamma_W',r['gamma'][:,0],1.,0.)
    require((r['collateral_persistence']>=0.).all() and (r['collateral_persistence']<1.).all(),
            'Retained plus path carries the tighter collateral requirement')
    for d,s in enumerate(('1','2'),1):
        shape = (n,)+(8,)*d
        for k in NODE:
            z = r[k+s]
            require(z.shape==(*shape,*TAIL.get(k,())) and z.dtype.kind=='f' and np.isfinite(z).all(),
                    'Finite field on layer '+k+s)
        close('node layer '+s,r['layer'+s],_const(r,'lag',d)+d-1,0.)
        close('dynamic not terminal '+s,r['terminal'+s],0.,0.)
        require((r['cons'+s]>0.).all() and (r['bond'+s]>0.).all() and (r['M'+s]>0.).all()
                and (r['route_own_cap'+s]>0.).all() and (r['route_toll_cap'+s]>0.).all(),
                'Positive underlying economic supports')
        result = static_at(r,r['flex'+s],suffix=s)
        for k in ('wage','p0','pb','nd','yb','output','y0','nw'):
            close('static '+k+s,result[k],r[k+s],TOL)
        close('worker labour FOC'+s,result['consumption_W'],r['cons'+s][...,0],TOL)
        _cost(r,s)
        _budget(r,s)
        _transition(r,s)
    return r


def _link(r,old,b):
    for k in ADDRESS:
        close('signed address '+k,r[k],old[k],0.)
        close('buyer address '+k,r[k],b[k],0.)
    for k in ('Q','planned','F','cons'):
        close('baseline parent '+k,r['parent_'+k],old[k])
    for k,s in (('M_I',1),('M_D',2)):
        for level,base in (('1',''),('2','1')):
            close('signed '+k+level,r['M'+level][...,s],old[k+base])
    for level,base in (('1',''),('2','2')):
        close('buyer M '+level,r['M'+level][...,1:],b['M'+base])
        close('buyer cons '+level,r['cons'+level][...,1:],b['c_next'+base])
        for k in set(NODE)&set(commit.NODE):
            close('signed '+k+level,r[k+level],old[k+level])
    for k in ('omega','wage','p0','pb','output','y0','yb','nw','nd','bond','material',
              'dispatch_bill','F','old_F'):
        close('buyer first '+k,r[k+'1'],b[k+'2'])
    for k,i in (('old_bond_W',0),('old_bond',2),('next_bond_W',0),('next_bond',2),('fin_next_bond',3)):
        name = 'old_bonds' if k.startswith('old') else 'next_bonds'
        close('buyer first '+k,r[name+'1'][...,i],b[k+'2'])
    close('buyer first collateral',r['collateral1'],b['collateral_rate2'])
    close('buyer first holdings',r['h1'],b['position2'])
    close('buyer first worker consumption',r['cons1'][...,0],b['consumption_W2'])


def stream(study,lab,edition):
    """Yield one verified two-layer panel per #789 day, without solving any tree."""
    study = Path(study).resolve()
    require(not study.is_relative_to(ROOT),'Original private study archive')
    prior = commit.finance.prior
    prior.verify(read(prior.PUBLIC))
    archive = prior.archive
    seq = archive.generate(study/'交付与存量_20261226',study/'交付与货权_20261227',
                           'i1_near',edition,0,1)
    previous = commit.load(lab,edition)
    for day,(bd,b) in zip(commit.pairs.CALENDAR,buyer.load(lab,edition),strict=True):
        require(day==bd,'Original #768 calendar')
        blocks = []
        j = buyer.base.lag(day)
        for k in range(8):
            d,pair,lag,t,(x,v),seal = next(seq)
            require((d,pair,lag)==(day,k,j) and (seal['id'],seal['arm'],seal['rule'],seal['sign'])
                    ==(607,'both','i1_near',2*k+1),'Original D attempt and pair')
            if day in DAYS:
                with archive.market.model.installed(t,'both'):
                    blocks.append(extract(t,x,v,j,k))
        if day in DAYS:
            target,old = next(previous)
            require(day==target,'Original #789 window order')
            r = validate({k:np.concatenate([b[k] for b in blocks]) for k in ORDER},day)
            _link(r,old,b)
            yield day,r
    require(next(seq,None) is None and next(previous,None) is None,'Exhausted both exact archive rosters')


def directory(lab,edition):
    lab = Path(lab).resolve()
    require(edition in ('A','B') and not lab.is_relative_to(ROOT),'Private lab and edition')
    return commit._dedicated(lab/'res793'/edition)


def _upstream(lab,edition):
    return {str(i):digest(commit._dedicated(m.directory(lab,edition)/'manifest.json')) for i,m in ARCHIVES}


def _manifest(source,inputs,sha):
    require(tuple(sha)==DAYS and set(inputs)=={'768','789'},'Exact #793 dependency roster')
    require(all(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef')
                for h in (source,*inputs.values(),*sha.values())),'Valid source and file hashes')
    body = dict(id=793,source=source,inputs=inputs,counts=COUNTS,sha=sha)
    return dict(body,fingerprint=commit.pairs.fingerprint(body))


def _read_panel(path):
    with np.load(path,allow_pickle=False) as f:
        require(tuple(f.files)==ORDER,'Signed #793 field order')
        return {k:f[k] for k in ORDER}


def load(lab,edition):
    """Yield (day, panel) from the signed private res793 archive."""
    folder = directory(lab,edition)
    seal = read(commit._dedicated(folder/'manifest.json'))
    source,inputs = signature(),_upstream(lab,edition)
    require(seal==_manifest(source,inputs,seal['sha']),'Signed #793 upstream and sources')
    for day in DAYS:
        path = commit._dedicated(folder/(day+'.npz'))
        require(digest(path)==seal['sha'][day],'Signed #793 panel '+day)
        yield day,validate(_read_panel(path),day)
    require((source,inputs)==(signature(),_upstream(lab,edition)),'Stable signed readers')


def build(study,lab,edition):
    """Explicitly materialize one private edition and compare B to A."""
    source,inputs = signature(),_upstream(lab,edition)
    folder = directory(lab,edition)
    folder.mkdir(parents=True,exist_ok=True)
    earlier = load(lab,'A') if edition=='B' else None
    sha = {}
    for day,r in stream(study,lab,edition):
        if earlier is not None:
            d,a = next(earlier)
            require(day==d and all(np.array_equal(r[k],a[k]) for k in ORDER),'Identical A and B budget inputs')
        path = commit._dedicated(folder/(day+'.npz'))
        if not path.exists():
            with path.open('xb') as f:
                np.savez(f,**r)
        persisted = _read_panel(path)
        require(all(np.array_equal(r[k],persisted[k]) for k in ORDER),'Immutable #793 cached panel')
        sha[day] = digest(path)
    require((earlier is None or next(earlier,None) is None)
            and (source,inputs)==(signature(),_upstream(lab,edition)),'Complete stable #793 build')
    seal = _manifest(source,inputs,sha)
    manifest = commit._dedicated(folder/'manifest.json')
    if not manifest.exists():
        with manifest.open('x',encoding='utf8') as f:
            json.dump(seal,f,ensure_ascii=False,allow_nan=False,indent=2)
            f.write('\n')
    require(read(manifest)==seal,'Immutable #793 manifest')
    return seal

