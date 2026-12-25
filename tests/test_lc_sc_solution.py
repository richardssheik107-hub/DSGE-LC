"""Section 294. Static technology probes and a disk-only check of the paired runs.

--local BASE SUPPLY OUT checks the original separate-policy blocks directly
against section 285. Neither mode needs the separate section 293 certificate.
No portfolio, projection, high-order policy or validation path is recomputed.
"""
from hashlib import sha256
from math import comb
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

import numpy as np

from scripts.lc_evidence import sc_solution as sol
from scripts.lc_evidence.record import check_hashes, digest, fingerprints, read, require, rows
from tests import test_lc_augmented_stock as aug, test_lc_joint_comparison as joint
from tests.test_lc_sc_entry_read import A, C, HEDGE, MIX, P, Q, SHARES, near
from tests.test_lc_sc_repeat import bonds


ss = sol.rule.ss
TECH = dict(line=[2,1],ore=[1,2],both=[2,2])
DESIGNS = ['first','long']
FIELDS = 'q q_sc own_sc a_sc arrivals_sc reserve_level_sc spot inv forward'.split()
ROUTES = ('sc','mica','salt')
CURVE = .8*8*(Q/A)**7
TOLL = .5*C*(.75+.25/.99)
FEED = Q*SHARES[:2]
KEEP = np.r_[0:3,4:14,17:27]


def spec(label):
    return dict(name=label,line=TECH[label][0],ore=TECH[label][1],label='separate',rho=0.,
                source='same_all_peak_4_joint_buffer',s=4)


def settings(m,line,ore):
    near(m.shares,[.4,.35,.25])
    near(m.other,SHARES)
    near(m.feed0,FEED)
    near(m.slopes,CURVE*np.array([line,1.,1.]))
    near(m.mix,MIX)
    near([m.kR,m.kB,m.kI,m.link,m.curve,m.usable,m.A],[P,P,4*P/Q,0.,CURVE,.875,A])
    require(getattr(m,'ore',1)==ore and getattr(m,'line',1)==line and
            m.ns==27 and m.nu==26 and m.storage and np.all(m.prob==1./16),'Unchanged kernel')


def technology(label):
    """Vary both shadow prices at unchanged Q, T and clock hours.

    At fixed total quantity the linear part of own costs cancels. Only the
    reallocation bill, the input account and the invoice transfer remain.
    """
    line,ore = TECH[label]
    m = ss.Supply(spec(label))
    settings(m,line,ore)
    log_y = np.array([[0.,0.],[.012,-.005],[-.009,.007],[.004,.003]])
    x = np.tile(m.center,(4,1))
    x[:,25:] = [[0.,0.],[.004,-.003],[-.001,.005],[.003,.001]]
    y = np.tile(m.positive_anchor,(4,1))
    y[:,22:] = np.exp(log_y)
    z = m.recover(x,y,np.zeros((len(y),3)))
    price = P*log_y
    cost_slope = np.array([line,1.,1.])*CURVE
    capacity = A*SHARES
    weight = capacity/cost_slope
    unit = (price@weight[:2])/weight.sum()
    d = (unit[:,None]-np.column_stack((price,np.zeros(len(y)))))/cost_slope
    use = 1.+d[:,:2]*A/Q
    buy = 1.+log_y/[ore,1.]
    reserve = x[:,25:]+buy-use
    charge = .5*((price*(buy-1.)+P*reserve**2)@FEED)
    shift = .5*(d**2@(capacity*cost_slope))
    expense = charge+shift
    transfer = TOLL*unit
    for key,target in dict(raw_buy=buy,raw_rho=price,raw_use=use,raw_end=reserve,
                           raw_rate=d+Q/A,raw_cost=charge,raw_dispatch=shift,raw_raise=unit,
                           raw_loss=np.zeros_like(price)).items():
        near(z[key],target)
    for k in ('line_expense','cq','dispatch_cost'):
        near(z[k]-z[k][0],expense)
    near(z['seg_fee']-z['seg_fee'][0],-unit)
    near(z['raw_bond_sum']-z['raw_bond_sum'][0],-expense/.99)
    near(.99*(z['next_bonds']-z['next_bonds'][0]),
         np.column_stack([np.zeros(len(y)),-expense-transfer,transfer,expense]))
    book = sol.rule.detail(m,x,z)
    require(book['error'].max()<1.e-13,'No ledger inconsistency')
    # Off equilibrium the balancing owner's residual and the resource row are
    # nonzero and of opposite sign. They must not be silently reset.
    near(book['errors']['E33.budget_F'],expense)
    near(book['errors']['E38.final_resources_redundant_audit'],-expense)
    broken = dict(z,raw_buy=z['raw_buy'].copy())
    broken['raw_buy'][0,0] += .001
    check = sol.rule.detail(m,x,broken)
    near(check['errors']['arrival_foc_sc'][0],-.001*P*ore)
    require(check['error'][0]>1.e-5,'A changed receipt must fail')
    return m


def derivatives(m,label):
    """Probe only a quadratic expression, without constructing or solving Jets.

    Let the incoming SC reserve be t and gross pressure be 1+t, with all
    remaining controls at the anchor. The log expansion gives t - t²/2.
    """
    line,ore = TECH[label]
    e = ss.engine(label)
    np.testing.assert_array_equal(e.KEEP,KEEP)
    require(e.CASE==spec(label),'Generator technology')
    m.base,m.dim,m.widths = m.center.copy(),24,np.ones(27)
    m.k0 = m.base[6]+.45*m.base[9]+.8*m.base[10]
    m.real,m.hedges = [np.zeros((24,24))],[]
    m.real[0][22,21] = 1.
    ctx = e.state_terms(m,2,True)
    square = 25+np.flatnonzero(np.all(e.js.indices(2)==21,axis=1))[0]
    def coeff(k,j):
        return ctx[k][j].v[[22,square]]
    k = CURVE*np.array([line,1.,1.])
    weights = A*SHARES/k
    alpha = weights[0]/weights.sum()
    rate = (alpha-np.array([1.,0.,0.]))*P/k
    net = np.array([1./ore,0.])-rate[:2]*A/Q
    end = np.column_stack([net+[1.,0.],-.5*net])
    pressure = P*np.array([1.,-.5])
    expense = .5*(np.sum(A*SHARES*k*rate**2)+P*(FEED[0]/ore+FEED@end[:,0]**2))
    invoice = TOLL*alpha*pressure
    near(coeff('static',3),-alpha*pressure)
    near(coeff('static',2),[0.,-expense/.99])
    near(coeff('nxt',11),(-invoice-[0.,expense])/.99)
    near(coeff('nxt',12),invoice/.99)
    for j in (0,1):
        near(coeff('nxt',21+j),end[j])
        near(coeff('ore',j),P*end[j]+(pressure if j==0 else 0.))


def public():
    require(sol.OUT.is_file(),'Missing section 294 certificate. No full validation.')
    return published(read(sol.OUT))


def published(v):
    sol.validate(v)
    p = v['plan']
    cfg = p['series']
    require(cfg['cases']==TECH and cfg['order']==6 and cfg['rows']==[5632,256,256] and
            cfg['columns']==442 and cfg['augmented']['month']==51 and
            cfg['scale']['scale']==[240,96] and p['designs']==DESIGNS and
            p['limits']==[1.e-8,1.e-12,0.] and p['observables']==FIELDS,'Registered design')
    cases = {c['case']:c for c in v['cases']}
    require(list(cases)==list(TECH) and len(set(c['training'] for c in cases.values()))==3
            and len({tuple(c['holdings']) for c in cases.values()})==3,'Distinct training and holdings')
    for l,c in cases.items():
        line,ore = TECH[l]
        near(c['rush'],[ore*P,P])
        near(c['shares'],[.4,.35,.25])
        near(c['loads'],CURVE*np.array([line,1.,1.]))
        require(len(c['holdings'])==2 and np.isfinite(c['holdings']).all() and
                all(len(bytes.fromhex(h))==32 for h in [*c['orders'],c['correction'],c['training']]),
                'Supply fingerprints')
        for row in c['coefficients']:
            require(all(0<=row[k]<1.e-11 for k in ('linear_solve_error','wrong_parity','portfolio_parity'))
                    and np.isfinite(list(row.values())).all() and
                    min(row['largest_control'],row['largest_position'])>0.,'Taylor recursion')
    refs = {}
    for h in v['paths']:
        d = h['design']
        n,t,_ = joint.DRAWS[d]
        count = n-h['complete']
        require(h['rule']=='supply' and h['ratio'] is None and h['k']>0 and
                0<=h['balance']<1.e-12 and h['complete']<=h['through60']<=n and
                count<=h['failures']<=t*count and
                ((h['first'] is None and count==0) or (count>0 and 0<=h['first']<t)) and
                (h['through60']==n)==(count==0 or h['first']>=60) and
                0<=h['plan_check']<=h['peak'] and 0<=h['settlement']<=h['peak'] and
                h['archive']!=h['reference'],'Gate, timing and reference')
        near(h['h'],4*P/Q)
        sd = np.array([h['sd'],h['reference_sd'],h['sd_ratio']])
        require(sd.shape==(3,len(FIELDS)) and np.isfinite(sd).all() and sd.min()>0.
                and all(type(a) is int for a in h['less']),'Positive paired standard deviations')
        require(all((k!=0 or a>=b) and (k!=n or a<b) for a,b,k in
                    zip(sd[0],sd[1],h['less'],strict=True)),'Counts consistent with path means')
        ref = (h['reference'],h['reference_sd'])
        require(refs.setdefault(d,ref)==ref,'Common separate reference')
    require(len(set(r['archive'] for r in v['paths']))==6 and
            len(set(x[0] for x in refs.values()))==2,'Independent history archives')
    files = {'paired.csv'}
    if any(h['failures'] for h in v['paths']):
        files.add('failures.csv')
    require(set(v['local_sha256'])==files,'No missing failure ledger')
    return v


def checksum(path):
    h = sha256()
    with path.open('rb') as src:
        while block:=src.read(2**20):
            h.update(block)
    return h.hexdigest()


def series(root,label):
    """Stream the hashes and new coefficient rows. Do not pack the full R6 tables."""
    signature = fingerprints(ss.FILES)
    chain,previous,order = [],{},[]
    for degree in range(2,7):
        path = root/'series'/label/f'order{degree}.npz'
        rec = read(path.with_suffix('.json'))
        require(rec['sha256_lf']==signature and checksum(path)==rec['policy_sha256'] and
                rec['case']==spec(label) and rec['order']==degree and rec['history'][:-1]==chain
                and len(rec['history'])==degree-1,'Consecutive orders')
        chain = rec['history']
        order.append(rec['policy_sha256'])
        with ZipFile(path) as f:
            info = {i.filename:(i.file_size,i.CRC) for i in f.infolist()}
            require(len(info)==len(f.infolist())==2*degree+1 and
                    all(info[k]==val for k,val in previous.items()),'Earlier orders preserved')
            previous = info
            for key,n,width in [('y',degree,24),('h',degree-1,2)]:
                with f.open(f'{key}{n}.npy') as file:
                    require(np.lib.format.read_magic(file)==(1,0),'Coefficient format')
                    shape,_,dtype = np.lib.format.read_array_header_1_0(file)
                    require(shape==(width,comb(23+n,n)) and dtype==np.dtype('<f8'),'Coefficient shape')
                    maximum = 0.
                    while buf:=file.read(2**20):
                        block = np.frombuffer(buf,dtype)
                        require(np.isfinite(block).all(),'Finite coefficients')
                        maximum = max(maximum,float(abs(block).max()))
                    metric = 'largest_control' if key=='y' else 'largest_position'
                    require(maximum==chain[-1][metric],'Stored coefficient maximum')
        if degree==2:
            with np.load(path,allow_pickle=False) as data:
                base,widths = data['base'],data['widths']
                require(base.shape==widths.shape==(27,) and widths.min()>0.
                        and data['y1'].shape==(24,24) and np.isfinite(data['y1']).all(),'Initial order')
    return order,chain,base,widths


def training(root,l,base,widths,expected):
    folder = root/'rules'/l
    meta = read(folder/'metadata.json')
    check_hashes(meta,sol.rule.FILES)
    src,dst = folder/'training.npz',folder/'rule.npz'
    require(meta['policy']==expected and meta['plan']==sol.rule.PLAN and meta['s']==4
            and meta['label']==l and meta['sample']==checksum(src) and meta['correction']==checksum(dst),
            'Projection signatures')
    with np.load(src,allow_pickle=False) as f,np.load(dst,allow_pickle=False) as g:
        z = dict(f)
        coeff,proj = g['beta'],g['proj']
    shapes = dict(states=(6144,27),tape=(64,96),added=(512,27),now=(6144,23),
                  after=(6144,8,23),errors=(6144,26))
    require(all(z[k].shape==s and np.isfinite(z[k]).all() for k,s in shapes.items())
            and coeff.shape==(442,24) and proj.shape==(23,16) and np.isfinite(coeff).all()
            and np.isfinite(proj).all(),'All synthetic rows')
    half = np.random.default_rng(202612235171).integers(16,size=(32,96))
    tape = np.vstack((half,15-half)).T
    np.testing.assert_array_equal(z['tape'],tape.T)
    raw = z['states'].reshape(96,64,27)
    aug.trajectory(raw,tape)
    long = raw[-1].copy()
    long[:,11:14] = base[11:14]+np.sqrt(2.5)*(long[:,11:14]-base[11:14])
    extra = np.vstack([aug.openings(u)[1:].reshape(256,27) for u in (raw[51],long)])
    np.testing.assert_array_equal(z['added'],extra)
    states = np.vstack((z['states'][512:],extra))
    require(np.unique(states,axis=0).shape==(6144,27),'No repeated training rows')
    coord = ((states-base)/widths)[:,KEEP]
    K = states[:,6]+.45*states[:,9]+.80*states[:,10]
    K0 = base[6]+.45*base[9]+.80*base[10]
    coord[:,5] = K0*(1.-K0/K)/widths[6]
    # Exclude settled I and D wealth from this direct comparison: the spot
    # is not archived at training time. All 23 coordinates are tested on links.
    keep = np.setdiff1d(np.arange(23),[11,12])
    near(coord[:,keep],z['now'][:,keep],1.e-12)
    after = z['after'][:5632].reshape(88,64,8,23)
    selected = after[np.arange(87)[:,None],np.arange(64),tape[9:]//2]
    near(selected,z['now'][64:5632].reshape(87,64,23),1.e-12)
    direction = z['now']@proj
    near(direction[:5632].T@direction[:5632]/5632,np.eye(16),1.e-8)
    err = z['errors'][:,np.r_[0:11,13:26]]
    measured = max(abs(aug.features(part)@coeff).max() for part in np.array_split(direction,8))
    stats = meta['metrics']
    near([stats['estimated_step'],stats['before'],stats['rms_in']],
         [measured,abs(err).max(),np.sqrt((err**2).mean())],1.e-14)
    require(0<stats['rank']<=stats['width']==442 and np.isfinite(list(stats.values())).all(),
            'Projection rank')
    return meta


def balances(z,m,line,ore):
    """Check all six plant cells and both ore accounts. Rebuild the I budget
    from realized purchases, changes in activity and the inherited futures mark.
    The other three budgets use the prior independent CES reconstruction.
    """
    x = z['state']
    gap = []
    def error(a,b):
        gap.append(float(np.max(abs(a-b))))
    q = z['q']
    error(q,z['q_sc']+z['q_mica']+z['q_salt'])
    fresh,early = .75*x[...,19],z['client']+z['earmarked']
    toll = .5*(fresh+early)
    K = x[...,6]+.45*x[...,9]+.80*x[...,10]
    expense,storage,fees,weights,prices = 0.,0.,0.,[],[]
    r0 = Q/A
    mc = .8*r0**8
    for i,k in enumerate(ROUTES):
        own,client,hours,rate = [z[v+'_'+k] for v in ('own','toll','a','rate')]
        own_cap = SHARES[i]*hours
        toll_cap = MIX[i]*TOLL/Q*hours
        toll_rate = client/toll_cap
        near(client,toll*MIX[i])
        near(x[1:,:,20+i],hours[:-1])
        require(min(own.min(),client.min(),(.875-rate).min(),(.875-toll_rate).min(),
                    (K-hours).min())>0.,'All six line cells inside capacity')
        error(z['q_'+k],own+client)
        error(own,m.other[i]*hours*rate)
        slope = CURVE*(line if i==0 else 1.)
        weights.append(own_cap/slope)
        for volume,cap,r,b in ((own,own_cap,rate,slope),(client,toll_cap,toll_rate,CURVE)):
            near(volume,cap*r)
            expense += cap*(mc*r0/9+mc*(r-r0)+.5*b*(r-r0)**2)
        expense += m.shares[i]*(m.cscale*hours**4/(4*K**3)+.5*m.chi*(hours-x[...,20+i])**2/K)
        fees += MIX[i]*CURVE*(toll_rate-z['rate_salt'])
        if i==2:
            continue
        start,buy,use,end,rho = (z[v+'_'+k] for v in ('opening','arrivals','use','reserve','pressure'))
        near(start,x[...,25+i])
        near(z['reserve_level_'+k],1.+end)
        error(own,use*m.feed0[i])
        error(start+buy-use,end)
        error(start[1:],end[:-1])
        error(rho,P*(ore if i==0 else 1.)*(buy-1.))
        near(rho,CURVE*(z['rate_salt']-r0)-slope*(rate-r0))
        prices.append(rho)
        require(min(buy.min(),use.min(),(1.+end).min())>0.,'Physical inputs')
        storage += .5*((buy-1.)*rho+P*end**2)*m.feed0[i]
    error(storage,z['raw_cost'])
    near(z['raw_raise'],sum(w*r for w,r in zip(weights[:2],prices,strict=True))/sum(weights))
    require(max(gap)<1.e-12,'Material identity')
    bonds(z,m)
    # W budget and W labour supply imply w² - e_L w = c_W (w n_W).
    c,price = z['consumption'],z['bond_price']
    net = c[:-1,:,:3]+price[:-1,:,None]*x[1:,:,11:14]-x[:-1,:,11:14]
    labor = z['labor'][:-1]
    wage = .5*(labor+np.sqrt(labor**2+4*c[:-1,:,0]*(net[...,0]-z['budget'][:-1,:,0])))
    markup = fees+m.xi*(toll-m.theta*q)
    transfer = z['spot']*z['ds']+(z['spot']+.5*markup)*(fresh+early)-m.share*m.u*z['hurry']*early
    qcost = .2*np.exp(x[...,1])*q+expense+storage+.075*(q-x[...,4])**2
    project = z['j']
    jcost = project*(.4*np.exp(x[...,2])+.1*project+.05*(x[...,7]+x[...,8]))
    jcost += .5*m.change*(project-x[...,8])**2
    inventory = z['inv']
    cost = .02*inventory+.025*inventory**2+2*P/Q*(inventory-x[...,18])**2
    cost += .5*(m.u*z['hurry']**2+m.k*(q-x[...,17])**2+m.xi*(toll-m.theta*q)**2)
    settle = x[...,14]*(z['spot']-x[...,16])
    estimate = net[...,1]+wage*q[:-1]/5.+(qcost+jcost+cost-transfer-settle)[:-1]
    near(estimate,z['producer'][:-1],3.e-12)
    return max(gap)


def history(folder,label,design,m,identity,holdings,plan,signature):
    """Read blockwise, discard raw arrays after evaluating all 560 columns."""
    n,T,_ = joint.DRAWS[design]
    rec = read(folder/'audit.json')
    meta = rec['meta']
    required = dict(s=4,label=label,design=design,plan=plan,sha256_lf=signature,k=m.k,
                    kI=m.kI,interaction=0.,policy=identity[0],correction=identity[1],training_rows=identity[2])
    require(meta==required and len(rec['blocks'])*12==T,'Policy and path origin')
    info = dict(rule='expanded' if label=='separate' else 'supply',s=4,label=label,design=design,
                archive=digest(folder/'audit.json'),policy=identity[0],correction=identity[1],
                training=identity[2],ratio=None,k=m.k,h=m.kI,link=0.)
    chunks,bad,plan_max = [],[],[]
    expected = None
    for t,b in zip(range(0,T,12),rec['blocks'],strict=True):
        file = folder/f't{t}.npz'
        require(b['time']==t and b['sha']==digest(file) and
                read(file.with_suffix('.json'))==dict(b,input=meta),'Path block')
        with np.load(file,allow_pickle=False) as f:
            part = dict(f)
        ok,binding,peak = joint.verify_raw(part,info,n)
        require(b['peak']==part['peak'].max() and b['failures']==(~ok).sum(),'All failures retained')
        plan_max.append(peak)
        for i,j in np.argwhere(~ok):
            bad.append(dict(rule=info['rule'],s=4,label=label,design=design,path=int(j),t=t+int(i),
                            peak=float(part['peak'][i,j]),binding=str(binding[i,j]),
                            floor=float(part['floor'][i,j]),shock=int(part['sign'][i,j])))
        if expected is not None:
            np.testing.assert_array_equal(expected,part['state'][0])
        expected = part.pop('last')
        raw,names = part.pop('raw'),part.pop('labels').tolist()
        for k,key in [('ces','E37.CES_price_index'),('labor','E34.labor_supply'),
                      ('producer','E33.budget_I')]:
            part[k] = raw[...,names.index(key)].copy()
        part['budget'] = raw[..., [names.index('E33.budget_'+k) for k in 'WDF']]
        require(all(np.isfinite(a).all() for a in part.values()),'Finite archive')
        chunks.append(part)
    data = {k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    np.testing.assert_array_equal(expected,data['state'][-1])
    joint.transitions(data,info)
    center = m.center.copy()
    center[14:16] = holdings
    near(data['state'][0,:,4:],np.tile(center[4:],(n,1)))
    balance = balances(data,m,*TECH.get(label,[1,1]))
    ok = data['passed']
    info.update(points=n*T,paths=n,complete=int(ok.all(0).sum()),failures=len(bad),
                first=min((r['t'] for r in bad),default=None),peak=float(data['peak'].max()),
                plan_check=float(max(plan_max)),floor=float(data['floor'].min()),
                settlement=float(data['settlement'].max()),through60=int(ok[:60].all(0).sum()),
                balance=balance)
    return info,data,bad


def variation(data):
    # All periods, even for a path with a flagged point. The denominator is
    # T-2 because differencing consumes one month and estimating the mean another.
    x = np.stack([data[k] for k in FIELDS],axis=-1)
    require(x.min()>0. and len(x)>2,'Positive monthly levels')
    growth = np.log(x[1:]/x[:-1])
    return np.sqrt(((growth-growth.mean(0))**2).sum(0)/(len(x)-2))


def baseline(folder,design,signature):
    # Section 293's report is neither read nor required here.
    policy = read(sol.rule.ws.OUT)
    check_hashes(policy,sol.rule.ws.FILES)
    parent = next(c for c in policy['cases'] if c['label']=='separate')
    m = ss.ja.Joint(dict(s=4,label='separate'))
    settings(m,1,1)
    ident = parent['policy'],parent['file'],parent['prior']
    h,z,_ = history(folder/'separate'/design,'separate',design,m,ident,HEDGE,sol.rule.sp.PLAN,signature)
    return h['archive'],z['sign'],variation(z)


def local(folder,supply,out):
    v = public()
    require(read(out/'audit.json')==v,'Section 294 published report')
    truth = {(h['label'],h['design']):h for h in v['paths']}
    signature = fingerprints(sol.rule.sp.FILES)
    reference = {d:baseline(folder,d,signature) for d in DESIGNS}
    signature = fingerprints(sol.rule.FILES)
    plan = sol.rule.driver().PLAN
    table,failures = [],[]
    for c in v['cases']:
        label = c['case']
        order,chain,base,widths = series(supply,label)
        meta = training(supply,label,base,widths,order[-1])
        require(order==c['orders'] and chain==c['coefficients'] and
                meta['sample']==c['training'] and meta['correction']==c['correction'],'All fitted cases')
        m = ss.Supply(spec(label))
        settings(m,*TECH[label])
        near(c['holdings'],base[14:16])
        near(np.delete(base,[14,15]),np.delete(m.center,[14,15]))
        ident = order[-1],meta['correction'],meta['sample']
        for d in DESIGNS:
            h,z,bad = history(supply/'histories'/label/d,label,d,m,ident,c['holdings'],plan,signature)
            failures.extend(bad)
            ref,tape,b = reference[d]
            np.testing.assert_array_equal(z['sign'],tape)
            a = variation(z)
            expected = truth[label,d]
            require(h=={k:expected[k] for k in h} and expected['reference']==ref,'All paths and extrema')
            near(a.mean(0),expected['sd'])
            near(b.mean(0),expected['reference_sd'])
            near(a.mean(0)/b.mean(0),expected['sd_ratio'],2.e-11)
            np.testing.assert_array_equal((a<b).sum(0),expected['less'])
            table.extend((label,d,i,u,w) for i,(u,w) in enumerate(zip(a,b,strict=True)))
    saved = rows(out/'paired.csv',v['local_sha256']['paired.csv'])
    require(len(saved)==len(table)==144,'All matched paths')
    for row,(l,d,i,x,y) in zip(saved,table,strict=True):
        require((row['case'],row['design'],int(row['path']))==(l,d,i),'Pair address')
        near([float(row[k]) for k in FIELDS],x)
        near([float(row['base_'+k]) for k in FIELDS],y)
    if failures:
        actual = rows(out/'failures.csv',v['local_sha256']['failures.csv'])
        for row,item in zip(actual,failures,strict=True):
            require(row=={k:str(x) for k,x in item.items()},'Complete failure ledger')
    print('Verified 15 orders, 3 fits, 144 pairs, 28800 candidate nodes and 9600 baseline nodes.',
          'Failed candidate nodes:',len(failures))


class SupplySolution(unittest.TestCase):
    def test_certificate(self):
        public()

    def test_static_and_quadratic(self):
        for label in TECH:
            with self.subTest(case=label):
                derivatives(technology(label),label)

    def test_design(self):
        self.assertEqual(ss.CASES,TECH)
        e = sol.rule.driver()
        self.assertEqual(e.ja.LABELS,{k:0. for k in TECH})
        self.assertEqual(e.PLAN['factors'],[4])
        for l in TECH:
            self.assertEqual(ss.spec(l),spec(l))
            self.assertEqual(e.location(Path('x'),4,l,'long'),Path('x')/'histories'/l/'long')
        with self.assertRaises(ValueError):
            ss.Supply(dict(spec('line'),ore=2))
        for d in DESIGNS:
            n,t,seed = joint.DRAWS[d]
            draw = np.random.default_rng(seed).integers(16,size=(n,t-1))
            np.testing.assert_array_equal(e.tape(d),np.column_stack([np.arange(n)%16,draw]))

    def test_standard_deviation(self):
        levels = np.exp(np.array([[0.,.01,.03,0.],[0.,.02,.07,.04]]))
        z = {k:levels.copy() for k in FIELDS}
        near(sol.variation(z),variation({k:x.T for k,x in z.items()}))
        z['q'][0,0] = 0.
        with self.assertRaises(ValueError):
            sol.variation(z)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
