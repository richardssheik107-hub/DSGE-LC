"""#768. Signed buyer cash, static demand and the original futures kernels."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_accounts as accounts, dispatch_opening_inputs as base
from .record import ROOT, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_buyer_inputs_20261229.json'
FILES = list(dict.fromkeys([*base.FILES,*accounts.FILES,REG,Path(__file__).resolve()]))
DAYS, OWNERS, TOL = base.DAYS, ('I','D','F'), base.TOL
src, close = base.src, base.close
NODE = ('capacity consumption bond old_bond debt_floor next_bond old_position old_F settlement P '
        'flex flex_star flex_k flex_price receiving held picked storage_linear held_fee dispatch_bill '
        'storage_advance Cprev C due due_next q_point q_advance charge tau share U u point advance '
        'net_spot net_fee fee invoice_point invoice_advance advance_U_slope adjustment Q batch '
        'reserve free free0 a A a0 ab fixed_factor phi alpha_n alpha_s alpha_c wage omega p0 pb yb '
        'nd output y0 epsilon F volume unit collateral_rate collateral_room fin_next_bond beta '
        'al chi eta gamma_W old_bond_W debt_floor_W next_bond_W consumption_W nw '
        'material storage_quadratic k_stock').split()
OWNER = 'position position_lo position_hi mass value wedge side gamma owner_consumption'.split()
KERNEL = 'M weight p_next c_next'.split()
ADDRESS = ['pair','parent','lag']
ORDER = ADDRESS+[name+s for s in ('','2') for name in NODE+OWNER+KERNEL]
COUNTS = dict(months=22,parent=232,child=1856,pricing_next=14848)


def signature():
    spec,old = read(REG),read(base.REG)
    require(spec['id']==768 and spec['basis']==[607,710,760,764] and spec['checks']==COUNTS
            and spec['owners']==list(OWNERS) and spec['tolerance']==TOL
            and spec['node'].split()==NODE and spec['owner'].split()==OWNER
            and spec['kernel'].split()==KERNEL
            and all(spec[k]==old[k] for k in ('calendar','excluded','delayed','rule','arm'))
            and len(DAYS)==COUNTS['months'] and sum(map(base.size,DAYS))==COUNTS['parent']
            and sum(map(src.size,DAYS))==COUNTS['child']==8*COUNTS['parent']
            and COUNTS['pricing_next']==8*COUNTS['child'],'Registered #768 input contract')
    return src.pair.fingerprint(fingerprints(FILES))


def urgency(r,flex,*,suffix='',free_open=None):
    """Reprice urgency keeping manufacturing and both original batch quantities."""
    get = rget(r,suffix)
    if free_open is None:
        free_open = get('free0')
    shipment = get('batch')-get('reserve')+flex
    return get('u')*np.maximum(get('share')*shipment-get('a')*free_open,0.)


def rget(r,suffix):
    require(suffix in ('','2'),'Parent or first successor')
    return lambda name: r[name+suffix]


def price_terms(r,flex,U,*,suffix='',spot=None):
    """One occurrence of each fee. Advance urgency affects money, never tonnes."""
    get = rget(r,suffix)
    P = get('P') if spot is None else spot
    excess = np.maximum(flex-get('flex_star'),0.)
    point = P+get('tau')*get('charge')
    net_spot = P-get('share')*U
    advance = point-get('share')*U+get('storage_linear')
    flex_price = P+get('flex_k')*excess
    receiving = .5*get('flex_k')*excess**2
    return dict(point=point,advance=advance,net_spot=net_spot,
                net_fee=get('fee')+P-get('P')-get('share')*U,
                invoice_point=get('q_point')*point,invoice_advance=get('q_advance')*advance,
                flex_price=flex_price,receiving=receiving,dispatch_bill=get('held_fee')+receiving,
                settlement=get('old_position')*(P-get('old_F')))


def capacity_at(r,flex,U,*,suffix='',spot=None,bond=None,revenue=None):
    """E33 C_D at debt floor, eliminating labour cost with its static FOC.

    Set revenue to observed p_B*Y_B for a ledger check, or leave it unset to
    infer it from the flexible input FOC. Both spot and bond overrides are
    conditional scenarios using the same inherited claims.
    """
    get = rget(r,suffix)
    P = get('P') if spot is None else spot
    q = get('bond') if bond is None else bond
    bill = price_terms(r,flex,U,suffix=suffix,spot=P)
    if revenue is None:
        revenue = bill['flex_price']*flex/get('alpha_s')
    return (get('old_bond')+bill['settlement']-q*get('debt_floor')
            +(1.-get('alpha_n'))*revenue-P*flex-bill['invoice_point']-bill['invoice_advance']
            -get('adjustment')-bill['dispatch_bill'])


def static_at(r,flex,*,suffix='',spot=None,wage=None):
    """Recover the original static rows for positive f. Expose the CES residual."""
    get = rget(r,suffix)
    P = get('P') if spot is None else spot
    w = get('wage') if wage is None else wage
    require(np.all(np.isfinite(flex)) and np.all(np.asarray(flex)>0.)
            and np.all(np.isfinite(P)) and np.all(np.asarray(P)>0.)
            and np.all(np.isfinite(w)) and np.all(np.asarray(w)>0.),'Positive static arguments')
    V = P+get('flex_k')*np.maximum(flex-get('flex_star'),0.)
    revenue = V*flex/get('alpha_s')
    nd = get('alpha_n')*revenue/w
    yb = get('A')*nd**get('alpha_n')*flex**get('alpha_s')*get('picked')**get('alpha_c')
    pb = revenue/yb
    p0 = w/get('a0')
    omega,eps = get('omega'),get('epsilon')
    output = yb*pb**eps/omega
    y0 = (1.-omega)*p0**(-eps)*output
    nw = nd+y0/get('a0')+get('Q')/get('al')
    ces = (1.-omega)*p0**(1.-eps)+omega*pb**(1.-eps)-1.
    return dict(flex_price=V,nd=nd,yb=yb,pb=pb,p0=p0,output=output,y0=y0,nw=nw,ces=ces)


def _node(t,x,z):
    m,p = t.m,t.m.p
    get = z.__getitem__
    P,flex,U = get('spot'),get('ds'),get('U')
    r = dict(zip('charge point advance fee Q free wage omega p0 pb yb nd output y0 F bond nw'.split(),
                 map(get,'charge point_price advance_price fee q inv w omega p0 pb yb nd output y0 forward bond_price nw'.split())))
    r.update(P=P,flex=flex,U=U,Cprev=x[:,5],C=get('c'),due=x[:,19],due_next=get('due_next'),
             q_point=(1.-m.e)*x[:,19],q_advance=m.e*get('due_next')/m.loss,
             adjustment=get('ac'),free0=x[:,18],held=get('held'),picked=get('picked'),
             flex_price=get('flex_price'),dispatch_bill=get('dispatch_bill'),
             old_bond=x[:,13],old_position=x[:,15],old_F=x[:,16],
             next_bond=get('next_bonds')[:,2],consumption=get('consumption')[:,2],
             fin_next_bond=get('next_bonds')[:,3],collateral_rate=get('collateral'),
             old_bond_W=x[:,11],next_bond_W=get('next_bonds')[:,0],consumption_W=get('consumption')[:,0],
             material=p.m_bar*np.exp(x[:,1]),
             capacity=accounts.capacity(m,x,z))
    r['reserve'] = get('client')+get('earmarked')
    r['batch'] = r['q_point']+r['reserve']
    r['held_fee'] = p.storage_linear*r['held']
    r['storage_advance'] = p.storage_linear*r['q_advance']
    r['advance_U_slope'] = -m.share*r['q_advance']
    r['collateral_room'] = r['bond']*r['fin_next_bond']-r['collateral_rate']*P*abs(get('h')[:,2])
    r.update({key:np.full(len(x),value,dtype=float) for key,value in
              dict(flex_star=m.c0.flexible,flex_k=m.flex_k,storage_linear=p.storage_linear,
                   debt_floor=p.debt_floors[2],a=m.loss,tau=m.tau,share=m.share,u=m.u,
                   A=p.ab*p.fixed_factor**p.phi,a0=p.a0,ab=p.ab,fixed_factor=p.fixed_factor,
                   phi=p.phi,alpha_n=p.labor_share,alpha_s=p.alpha_s,alpha_c=p.alpha_c,
                   epsilon=p.epsilon,volume=t.volume,unit=t.unit,beta=p.beta,al=p.al,
                   chi=p.labor_weight,eta=p.labor_elasticity_power,gamma_W=p.gamma[0],
                   debt_floor_W=p.debt_floors[0],storage_quadratic=p.storage_quadratic,
                   k_stock=m.factor*m.c0.spot/m.c0.q).items()})
    bill = price_terms(r,flex,U)
    for key in ('point','advance','flex_price','dispatch_bill'):
        close(r[key],bill[key],TOL)
    r.update({k:y for k,y in bill.items() if k not in r})
    direct = accounts.detail(t,x,z)
    for key in ('flex','tech','E33.budget_D','demand_b','demand_0','labor_total','demand_weight'):
        close(direct['errors'][key],0.,TOL)
    close(r['q_advance'],r['reserve'])
    close(r['net_fee'],direct['margins']['net_fee'])
    close(r['net_spot'],direct['margins']['net_spot'])
    return r


def _pricing(t,z,full,retained):
    rows = src.settlement.rows
    risk = rows.risk.risk(t,z,full)
    p,n = t.m.p,len(z['spot'])
    p_next = retained['spot'].reshape(n,8)
    c_next = retained['consumption'][:,1:].reshape(n,8,3)
    cons = z['consumption'][:,1:]
    gamma = np.broadcast_to(p.gamma[1:],cons.shape).copy()
    M = p.beta*(cons[:,None,:]/c_next)**gamma[:,None,:]
    _,_,raw = rows.risk.screen.risk.pricing(p,z,full)
    close(np.repeat(M,2,axis=1),16.*raw)
    field = lambda label: np.column_stack([risk[label+'_'+actor] for actor in OWNERS])
    position = z['h']
    return dict(M=M,weight=M/M.sum(1,keepdims=True),p_next=p_next,c_next=c_next,
                owner_consumption=cons,gamma=gamma,position=position,
                position_lo=np.full_like(position,-t.volume),position_hi=np.full_like(position,t.volume),
                mass=field('mass'),value=field('value'),side=field('side').astype(float),
                wedge=field('limit')*field('mass'))


def extract(t,x,v,j,k):
    previous = j-1
    z = t.allocation(x[previous],v[previous])
    successors = src.settlement.rows._successors
    full,f = successors(t,x[previous],z,x[j],v[j])
    full2,g = successors(t,x[j],f,x[j+1],v[j+1])
    first = dict(_node(t,x[previous],z),**_pricing(t,z,full,f))
    second = dict(_node(t,x[j],f),**_pricing(t,f,full2,g))
    n = len(z['spot'])
    return dict(first,pair=np.full(n,k,dtype=float),parent=np.arange(n,dtype=float),
                lag=np.full(n,j,dtype=float),**{key+'2':y.reshape(n,8,*y.shape[1:])
                                               for key,y in second.items()})


def _validate_node(r,suffix):
    get = rget(r,suffix)
    for name in ('capacity consumption bond old_F P flex flex_star flex_price picked due due_next '
                 'q_point q_advance point advance Q a A a0 ab fixed_factor wage p0 pb yb nd output '
                 'y0 F volume unit collateral_rate beta al chi eta gamma_W consumption_W nw material').split():
        require((get(name)>0.).all(),'Positive '+name+suffix)
    for name in 'flex_k held storage_linear held_fee receiving storage_advance adjustment U storage_quadratic k_stock'.split():
        require((get(name)>=0.).all(),'Nonnegative '+name+suffix)
    require(((get('omega')>0.) & (get('omega')<1.) & (get('epsilon')>0.) &
             (get('epsilon')!=1.) & (get('share')>0.) & (get('share')<=1.) &
             (get('alpha_n')>0.) & (get('alpha_s')>0.) & (get('alpha_c')>0.) &
             (get('alpha_n')+get('alpha_s')<1.) & (get('c_next')>0.).all(axis=(-1,-2))).all(),
            'Interior static arguments and positive consumed payoffs')
    close(get('A'),get('ab')*get('fixed_factor')**get('phi'))
    close(get('q_point'),(1.-base.E)*get('due'))
    close(get('due_next'),(1.-base.E)*get('C')+base.E*get('Cprev'))
    close(get('q_advance'),base.E*get('due_next')/get('a'))
    close(get('advance_U_slope'),-get('q_advance')*get('share'))
    close(get('held_fee'),get('storage_linear')*get('held'))
    close(get('storage_advance'),get('storage_linear')*get('q_advance'))
    close(get('reserve'),get('q_advance'))
    close(get('U'),urgency(r,get('flex'),suffix=suffix))
    close(get('batch'),get('q_point')+get('reserve'))
    close(get('free'),get('a')*get('free0')+get('Q')-get('batch')-get('flex'))
    for key,y in price_terms(r,get('flex'),get('U'),suffix=suffix).items():
        close(get(key),y,TOL)
    cash = capacity_at(r,get('flex'),get('U'),suffix=suffix)
    close(get('capacity'),cash,TOL)
    slack = get('next_bond')-get('debt_floor')
    worker_slack = get('next_bond_W')-get('debt_floor_W')
    require((slack>=-TOL).all() and (worker_slack>=-TOL).all()
            and (get('old_bond')>=get('debt_floor')-TOL).all()
            and (get('old_bond_W')>=get('debt_floor_W')-TOL).all(),'Original borrowing floors')
    close(get('capacity'),get('consumption')+get('bond')*slack,TOL)
    close(get('consumption_W')+get('bond')*get('next_bond_W'),
          get('old_bond_W')+get('wage')*get('nw'),TOL)
    close(get('wage'),get('chi')*get('nw')**get('eta')*get('consumption_W')**get('gamma_W'),TOL)
    static = static_at(r,get('flex'),suffix=suffix)
    close(static.pop('ces'),0.,TOL)
    for key,y in static.items():
        close(get(key),y,TOL)


def _validate_pricing(r,suffix):
    get = rget(r,suffix)
    M,weight = get('M'),get('weight')
    require((get('owner_consumption')>0.).all() and (get('gamma')>0.).all()
            and (get('p_next')>0.).all(),'Positive price and SDF support')
    close(get('owner_consumption')[...,1],get('consumption'))
    close(M,get('beta')[...,None,None]*
          (get('owner_consumption')[...,None,:]/get('c_next'))**get('gamma')[...,None,:])
    close(get('mass'),M.mean(-2))
    close(weight,M/M.sum(-2,keepdims=True))
    close(get('value'),(weight*get('p_next')[...,None]).sum(-2))
    gap = get('value')-get('F')[...,None]
    close(get('wedge'),get('mass')*gap)
    position,lo,hi = get('position'),get('position_lo'),get('position_hi')
    close(hi,np.broadcast_to(get('volume')[...,None],position.shape))
    close(lo,-hi)
    close(position.sum(-1),0.,TOL)
    close(position,np.clip(position+gap,lo,hi),TOL)
    close(np.where(gap>=0.,hi-position,lo-position)*gap,0.,TOL)
    close(get('side'),np.sign(position)*(abs(abs(position)-hi)<=TOL))
    close(get('collateral_room'),get('bond')*get('fin_next_bond')
          -get('collateral_rate')*get('P')*abs(position[...,2]))
    require((position>=lo-TOL).all() and (position<=hi+TOL).all()
            and (get('collateral_room')>=-TOL).all(),'Original finance capacity')


def validate(r,day):
    n = base.size(day)
    require(tuple(r)==tuple(ORDER),'Complete ordered #768 panel')
    for name in ADDRESS:
        _shape(r[name],(n,),name)
    for suf,s in (('',(n,)),('2',(n,8))):
        for k in NODE+OWNER+KERNEL:
            extra = ((3,) if k in OWNER else (8,) if k=='p_next' else (8,3) if k in KERNEL else ())
            _shape(r[k+suf],s+extra,k+suf)
        _validate_node(r,suf)
        _validate_pricing(r,suf)
    close(r['pair'],np.repeat(np.arange(8),n//8))
    close(r['parent'],np.tile(np.arange(n//8),8))
    close(r['lag'],base.lag(day))
    close(r['p_next'],r['P2'])
    close(r['c_next'],r['owner_consumption2'])
    for later,now in (('old_bond','next_bond'),('old_bond_W','next_bond_W'),
                      ('old_F','F'),('free0','free'),('Cprev','C'),('due','due_next')):
        close(r[later+'2'],r[now][:,None]*np.ones(8))
    close(r['old_position2'],r['position'][:,1,None]*np.ones(8))
    return r


def _shape(y,shape,name):
    require(y.dtype==np.float64 and y.shape==shape and np.isfinite(y).all(),
            'Finite registered shape for '+name)


def link(r,earlier,later):
    """Match #764 same parent and #760 exact child and pricing successors."""
    fields = 'P Q free held reserve batch picked flex U'.split()
    extras = ['free0','F','bond','share','u','storage_linear','storage_quadratic']
    for k in fields+ADDRESS+extras+['a']:
        close(r[k],earlier[k])
    for k in fields+extras:
        close(r[k+'2'],later[k].reshape(r[k+'2'].shape))
    for k,key in (('M','M'),('weight','w')):
        close(r[k][...,0],earlier[key])
        close(r[k+'2'][...,0],later[key].reshape(r[k+'2'].shape[:-1]))
    close(r['p_next2'],later['P2'].reshape(r['p_next2'].shape))
    close(r['position'][:,0],earlier['position'])
    close(r['position2'][...,0],later['position'].reshape(r['F2'].shape))
    close(r['k_stock'],earlier['k'])
    close(r['k_stock2'],later['k'].reshape(r['F2'].shape))


def parents(lab,edition):
    old,new = base.load(lab,edition),src.load(lab,edition)
    for day in DAYS:
        d,r = next(old)
        e,s = next(new)
        require(day==d==e,'Matched signed #764 and #760 editions')
        yield day,r,s
    require(next(old,None) is next(new,None) is None,'Complete signed input panel rosters')


def stream(study,lab,edition):
    src.prior.verify(read(src.prior.PUBLIC))
    seq = src.prior.archive.generate(study/'交付与存量_20261226',study/'交付与货权_20261227',
                                     'i1_near',edition,0,1)
    for day,prior,later in parents(lab,edition):
        parts = []
        for pair in range(8):
            d,k,j,t,(x,v),seal = next(seq)
            require((d,k,j)==(day,pair,base.lag(day))
                    and tuple(seal[key] for key in ('id','rule','arm','day','pair','sign','month','layer'))
                    ==(607,'i1_near','both',day,pair,2*pair+1,base.month(day),j),'Signed D address')
            with src.prior.archive.market.model.installed(t,'both'):
                parts.append(extract(t,x,v,j,pair))
        r = {key:np.concatenate([part[key] for part in parts]) for key in ORDER}
        link(r,prior,later)
        yield day,validate(r,day)
    require(next(seq,None) is None,'Complete #607 D archive')


def directory(lab,edition):
    lab = Path(lab).resolve()
    require(edition in ('A','B') and not lab.is_relative_to(ROOT),'Private lab and edition')
    folder = lab/'buyer768'/edition
    require(folder.resolve()==folder,'Dedicated private directory')
    return folder


def _digest(path):
    require(path.resolve()==path,'Dedicated signed file')
    return digest(path)


def upstream(lab,edition):
    return {str(i):_digest(obj.directory(lab,edition)/'manifest.json')
            for i,obj in ((764,base),(760,src))}


def unpack(path):
    with np.load(path,allow_pickle=False) as f:
        require(f.files==ORDER,'Registered fields in order')
        return {k:f[k] for k in f.files}


def summary(source,inputs,files):
    acceptable = lambda h: isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef')
    require(tuple(files)==DAYS and set(inputs)=={'764','760'} and acceptable(source)
            and all(acceptable(h) for h in (*files.values(),*inputs.values())),'Signed roster and anchors')
    body = dict(id=768,source=source,inputs=inputs,counts=COUNTS,sha=files)
    return dict(body,fingerprint=src.pair.fingerprint(body))


def load(lab,edition):
    """Yield (day,arrays) aligned to each #764 parent and its eight #760 children."""
    folder = directory(lab,edition)
    path = folder/'manifest.json'
    require(path.resolve()==path,'Dedicated private manifest')
    signed = read(path)
    inputs = upstream(lab,edition)
    require(signed==summary(signature(),inputs,signed['sha']),'Signed #768 panels and input editions')
    for day,prior,later in parents(lab,edition):
        path = folder/(day+'.npz')
        require(_digest(path)==signed['sha'][day],'Signed #768 private panel '+day)
        r = validate(unpack(path),day)
        link(r,prior,later)
        yield day,r
    require(inputs==upstream(lab,edition),'Stable #768 input editions')


def build(study,lab,edition):
    source,inputs = signature(),upstream(lab,edition)
    folder = directory(lab,edition)
    folder.mkdir(parents=True,exist_ok=True)
    comparison = load(lab,'A') if edition=='B' else None
    files = {}
    for day,check in stream(study,lab,edition):
        path = folder/(day+'.npz')
        require(path.resolve()==path,'Dedicated buyer panel')
        if not path.exists():
            with path.open('xb') as f:
                np.savez(f,**check)
        stored = unpack(path)
        require(all(np.array_equal(check[k],y) for k,y in stored.items()),'Existing buyer panel agrees')
        if comparison is not None:
            earlier,other = next(comparison)
            require(earlier==day and all(np.array_equal(check[k],y) for k,y in other.items()),
                    'Identical buyer panels in independent editions')
        files[day] = _digest(path)
        print(edition,day,'buyer',len(files),flush=True)
    require((comparison is None or next(comparison,None) is None)
            and (source,inputs)==(signature(),upstream(lab,edition)),'Complete stable buyer roster')
    result = summary(source,inputs,files)
    path = folder/'manifest.json'
    require(path.resolve()==path,'Dedicated buyer manifest')
    if not path.exists():
        write_json(path,result)
    require(read(path)==result,'Immutable buyer manifest')
    if comparison is not None:
        require(result==read(directory(lab,'A')/'manifest.json'),'Identical two-edition file digests')
    print('Checked #768',edition,result['fingerprint'],flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--lab',type=Path,required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    args = cli.parse_args()
    build(args.study,args.lab,args.edition)
