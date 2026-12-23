"""Section 192. Fixed G6 tapes, dated survey extension, and owner-specific physical bounds."""
import argparse
from calendar import monthrange
from contextlib import nullcontext
from hashlib import sha256
import inspect
from pathlib import Path
import re
import subprocess

import numpy as np

from . import line_availability as la, line_observation as obs
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, mapped, months, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_supply_frontier_20261223.json'
CORE = list(dict.fromkeys([*la.FILES,la.OUT,*obs.FILES,obs.OUT]))
FILES = [*CORE,Path(__file__).resolve()]
mc,wr = la.mc,la.wr
DATES = months('2025-06','2026-02')
ROUTES = list(la.ROUTES)
RUN = dict(roles=mc.ROLES, seed=wr.wr.PLAN['seed'], original=69, added=5, first=65,
           paths=256, probes=[0,64,128,192], limits=mc.PLAN['limits'],
           dates=DATES, routes=ROUTES, law='Draw full original panel first, then five more iid '
           'months, path-major, same NumPy generator; common innovations for the two policies.')


def tapes():
    rng = np.random.default_rng(RUN['seed'])
    earlier = rng.integers(16,size=(4,64,69))
    require(np.array_equal(earlier,wr.wr.tape()),'Original primitive shocks')
    return np.hstack([earlier.reshape(-1,69),rng.integers(16,size=(256,5))])


def origin():
    # The raw simulation can be generated independently of the subsequent bounds.
    source = '\n'.join(inspect.getsource(f) for f in (tapes,origin,simulate,archive))
    return dict(plan=RUN,sha256_lf=fingerprints(CORE),
                simulation_sha256=sha256(source.encode('utf8')).hexdigest())


def simulate(base,role):
    root = base/'夜间推进_20261223'
    key = RUN['roles'][role]
    ref = mc.fw.inputs()[key][0]
    info,old = wr.repack(root/'双窗实物B'/key,key,ref)
    require(info['valid'] and info['rows']==read(wr.OUT)['cases'][key]['rows'],'Original decisions')
    tr = mc.tr
    with tr.settings() if key in tr.KEYS else nullcontext():
        m,f,meta = tr.pr.load_rule(key,root/'原料投影政策',root/'原料随机')
    require(m.storage and meta['policy']==ref['policy'] and meta['correction']==ref['frozen'],
            'Original policies')
    mc.fa.check_model(m)
    tape = tapes()
    x = np.tile(m.base,(256,1))
    x[:,:4] += m.eps[tape[:,0]]*m.p.shock_scales
    error = 0.
    detail,tests = [],[]
    for t in range(tape.shape[1]):
        z = f(x)
        if t<69:
            check = np.column_stack([z[k] for k in wr.fo.pc.KEYS])
            error = max(error,float(np.max(np.abs(check-old[:,t]))))
        if t%10==0 or t>=65:
            print(role,t,'original delta',error,flush=True)
        if t>=65:
            book = mc.fa.detail(m,x,z)
            def line(k):
                return np.column_stack([z[k+'_'+name] for name in ROUTES])
            q,a,toll = line('q'),line('a')*m.shares,line('toll')
            capacity = z['capacity'][:,None]*m.shares
            incoming = z['raw_buy']*m.feed0
            before = (1.+z['raw_start'])*m.feed0
            after = (1.+z['raw_end'])*m.feed0
            np.testing.assert_allclose(before+incoming-q[:,:2]+toll[:,:2],after,atol=1.e-12,rtol=0.)
            np.testing.assert_allclose(a.sum(1),z['active'],atol=1.e-12,rtol=0.)
            np.testing.assert_allclose(toll,z['toll'][:,None]*m.mix,atol=1.e-12,rtol=0.)
            if t>=69:
                for i,r in zip(RUN['probes'],mc.fa.audit(m,x[RUN['probes']],f),strict=True):
                    tests.append(dict(t=t,path=i,peak=r['peak'],floor=r['floor'],
                                      settlement=r['settlement'],binding=r['binding']))
            for i in range(256):
                item = dict(role=role,path=i,t=t,month=DATES[t-65],sign=int(tape[i,t]),
                            peak=float(book['peak'][i]),floor=float(book['floor'][i]),
                            settlement=float(abs(z['settlement_error'][i])),due=float(z['due'][i]),
                            lag=float(x[i,19]),gross=float(z['q'][i]))
                for name,values in [('q',q),('active',a),('capacity',capacity),('toll',toll),
                                    ('arrival',incoming),('before',before),('after',after)]:
                    item.update({name+'_'+ROUTES[j]:float(value) for j,value in enumerate(values[i])})
                detail.append(item)
        if t<tape.shape[1]-1:
            x = m.successors(x,z)[np.arange(256),tape[:,t+1]]
    require(error<1.e-11 and len(tests)==20 and len(detail)==256*9,'Old path and node counts')
    return dict(policy=ref['policy'],correction=ref['frozen'],panel=info['rows'],old_error=error,
                tests=tests,dedicated=(m.ded*m.mix/m.shares).tolist(),ceiling=float(m.usable)),detail


def archive(base,out):
    private_directory(out)
    metadata = origin()
    details = []
    metadata['cases'] = {}
    for role in RUN['roles']:
        metadata['cases'][role],data = simulate(base,role)
        details.extend(data)
    return finish(out,metadata,{'flows.csv':details})


PLAN = dict(simulation=RUN, rounding=5., rate_pp=.5, clocks=['month','daily'], horizons=[3,8],
            keys=['fixed','pooled','sc_only','linked'], restore=[0,1], probes=RUN['probes'],
            scope='Retrospective physical feasibility. Self-owned ores, brine and customer inputs '
                  'never pooled. June normalization by process, synthetic panels kept separate. '
                  'Additional customer orders are scenarios, not estimated historical orders.')


def survey(base):
    src = base/'第一阶段_产业依据与方程检验/研究复核/来源原件/TH2603.pdf'
    index = obs.source_index()[1]['TH2603']
    require(index['sha256']==digest(src) and index['pages']=='14,15','Original report')
    pages = subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(src),'-'],
                                    stderr=subprocess.DEVNULL).decode('utf8').split('\f')
    require('20260312' in re.sub(r'\D','',pages[0]),'Release date')
    parts = []
    for p,n in ((14,7),(15,5)):
        text = pages[p-1]
        require(all(k in ''.join(text.split()) for k in ('锂辉石','锂云母','盐湖')),'Routes')
        table = {}
        for line in text.splitlines():
            a = re.search(r'(20\d\d)/(\d{1,2})/(\d{1,2})\s+(.*)$',line)
            if not a:
                continue
            y,m,d = map(int,a.groups()[:3])
            date = f'{y}-{m:02}'
            if date in DATES:
                fields = a[4].split()
                require(len(fields)==n and d==monthrange(y,m)[1] and date not in table,'Printed date')
                table[date] = list(map(float,fields))
        require(sorted(table)==DATES,'All nine observations')
        parts.append(np.array([table[t] for t in DATES]))
    production,rates = parts
    q,u = production[:,-4:-1],rates[:,-3:]
    require(np.min(q)>5. and np.min(u)>.5 and np.max(u)<=100. and
            np.all(production[:,0]==q.sum(1)+production[:,-1]),'No recycled input in the sum')
    earlier = mapped(la.sr.cost.panel(base),'month')
    for i,t in enumerate(DATES[:4]):
        row = earlier[t]
        require(row['report']=='TH2603' and
                all(q[i,j]==float(row[r+'_t']) and u[i,j]==float(row[r+'_pct'])
                    for j,r in enumerate(ROUTES)) and
                production[i,-1]==float(row['recycle_t']),'Overlap with section 179')
    chart = [dict(month=t,total=a[0],sc=a[-4],mica=a[-3],salt=a[-2],recycle=a[-1],
                  sc_rate=b[-3],mica_rate=b[-2],salt_rate=b[-1])
             for t,a,b in zip(DATES,production,rates,strict=True)]
    return q,u,chart,index


def days():
    return np.array([monthrange(*map(int,k.split('-')))[1] for k in DATES],float)/30.


def tape_book(raw,metadata,role):
    doc = metadata['cases'][role]
    ref = read(la.OUT)['cases'][role]['replay']
    require(all(doc[k]==ref[k] for k in ('policy','correction','panel','ceiling')) and
            doc['old_error']<1.e-11,'Unchanged rules and original replay')
    table = [r for r in raw if r['role']==role]
    require([(int(r['path']),r['month'],int(r['t'])) for r in table]==
            [(i,d,t+65) for t,d in enumerate(DATES) for i in range(256)],'Panel coverage')
    def col(k):
        return np.array([float(r[k]) for r in table]).reshape(9,256).T
    def cube(k):
        return np.stack([col(k+'_'+j) for j in ROUTES[:2 if k in ('arrival','before','after') else 3]],
                        axis=2)
    np.testing.assert_array_equal(col('sign'),tapes()[:,65:])
    q,a,k,t,r,b,e = [cube(name) for name in ('q','active','capacity','toll','arrival','before','after')]
    np.testing.assert_allclose(q.sum(2),col('gross'),atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(e[:,:-1],b[:,1:],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(b+r-(q-t)[:,:,:2],e,atol=1.e-12,rtol=0.)
    m = mc.fa.fj.model(mc.fa.fj.CASES[RUN['roles'][role]])
    due = col('due')
    bill = m.tau*((1.-m.e)*due[:,:-1]+m.e*due[:,1:]/m.p.inventory_survival)
    np.testing.assert_allclose(t[:,:-1],bill[:,:,None]*m.mix,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(t,t.sum(2,keepdims=True)*m.mix,atol=1.e-12,rtol=0.)
    d = np.array(doc['dedicated'])
    np.testing.assert_allclose(d,m.ded*m.mix/m.shares,atol=1.e-12,rtol=0.)
    require(np.all(t<m.usable*a*d) and np.all(q-t<m.usable*a*(1.-d)) and
            np.all(a<k) and np.all(q>t) and min(y.min() for y in (a,t,r,b,e))>0.,'Ledger domain')
    probes = doc['tests']
    require([(s['t'],s['path']) for s in probes]==[(j,i) for j in range(69,74)
            for i in RUN['probes']],'Named checks')
    checks = dict(dynamic=len(probes),static=len(table),old_error=doc['old_error'],
                  policy=doc['policy'],correction=doc['correction'],panel=doc['panel'])
    for key,op in [('peak',max),('floor',min),('settlement',max)]:
        checks[key] = float(op(op(col(key).flat),op(r[key] for r in probes)))
    return dict(q=q,active=a,cap=k,toll=t,arrivals=r,opening=b[:,1],d=d,
                usable=float(m.usable)),checks


def prepare(batch,q,n,clock):
    """Each route uses its own June total as unit. Opening raw material is a stock."""
    den = batch['q'][:,[0]]
    size = days()[1:n+1] if clock=='daily' else np.ones(n)
    def scale(name):
        x = batch[name][:,1:n+1]
        return x*size[:,None]/den[:,:,:x.shape[-1]]
    a = batch['usable']*scale('active')
    k = batch['usable']*scale('cap')
    t = scale('toll')
    r = scale('arrivals')
    b = batch['opening']/den[:,0,:2]
    eps = PLAN['rounding']
    lo,hi = [(q[1:n+1]+e)/(q[0]-e) for e in (-eps,eps)]
    require(np.all(t<lo) and np.all(hi[:,1]<t[:,:,1]+r[:,:,1]) and
            np.all(lo[:,0]>t[:,:,0]+r[:,:,0]),'Line direction including rounding')
    # Processing orders consume their own input. Only the remaining own tonnes use stock.
    short = np.cumsum(lo[:,0]-t[:,:,0]-r[:,:,0],axis=1)
    surplus = np.sum(t[:,:,1]+r[:,:,1]-hi[:,1],axis=1)
    return dict(a=a,k=k,t=t,r=r,b=b,lo=lo,hi=hi,d=batch['d'],short=short,surplus=surplus)


def limits(data,mode,lam,relax=False):
    """Admissible added customer batches, in June spodumene units."""
    c = data['a']+lam[:,None,None]*(data['k']-data['a'])
    t,d,q = data['t'],data['d'],data['lo']
    if mode in ('fixed','pooled'):
        slack = c-q if mode=='pooled' else np.minimum(c*d-t,c*(1.-d)-q+t)
        z = np.zeros_like(t[:,:,0])
        return np.all(slack>=-1.e-13,axis=(1,2)),z,z
    factor = np.ones_like(t)*[1.,0.,0.] if mode=='sc_only' else t/t[:,:,[0]]
    allowed = factor>0.
    need = q-t-(1.-d)*c
    ceiling = np.minimum(d*c-t,(data['hi'] if relax else q)-t)
    low = np.maximum(np.where(allowed,need/np.where(allowed,factor,1.),0.).max(2),0.)
    high = np.where(allowed,ceiling/np.where(allowed,factor,1.),np.inf).min(2)
    ok = (np.where(allowed,0.,need).max((1,2))<=1.e-13)&((high-low).min(1)>=-1.e-13)
    return ok,low,high


def requirement(data,restore):
    rhs = data['short']-data['b'][:,[0]]
    if restore:
        rhs[:,-1] = data['short'][:,-1]
    return rhs


def assess(data,mode,lam,rhs):
    fit,low,high = limits(data,mode,lam)
    # A single supplementary own delivery can be available at the first date.
    purchase = np.maximum((rhs-np.cumsum(high,axis=1)).max(1),0.)
    return fit,purchase,low,high


def solve(data,mode,restore,client_only):
    """First minimize utilization of idle capability. At that value minimize additional
    own purchases, then the total of extra customer tonnes. Never combine paths."""
    rhs = requirement(data,restore)
    zero = np.zeros(len(rhs))
    left,right = zero.copy(),np.ones_like(zero)
    def feasible(lam):
        ok,purchase,_,_ = assess(data,mode,lam,rhs)
        return ok & (purchase<=1.e-12 if client_only else True)
    possible = feasible(right)
    require(np.all(possible),'Even all equipment insufficient; record a new infeasible scenario')
    for _ in range(48):
        mid = (left+right)*.5
        ok = feasible(mid)
        left,right = np.where(ok,left,mid),np.where(ok,mid,right)
    lam = right
    ok,buy,low,high = assess(data,mode,lam,rhs)
    require(ok.all(),'Feasible schedule')
    _,_,relaxed = limits(data,mode,lam,True)
    # Exact favorable corner. The output cap must not be what binds the customer ceiling.
    np.testing.assert_allclose(high,relaxed,atol=1.e-11,rtol=0.)
    if client_only:
        buy = zero.copy()
    # Allocate mandatory new orders first, then fill earlier months up to their ceilings.
    need = np.maximum(0.,(rhs-buy[:,None]-np.cumsum(low,axis=1)).max(1))
    residual = np.minimum(need[:,None],np.cumsum(np.maximum(high-low,0.),axis=1))
    y = low+np.diff(residual,axis=1,prepend=0.)
    company = data['b'][:,[0]]+buy[:,None]+np.cumsum(y,axis=1)-data['short']
    require(np.all(y<=high+1.e-10) and company.min()>=-1.e-10 and
            np.all(company[:,-1]>=restore*data['b'][:,0]-1.e-10),'Prefix and ending stocks')
    other = (data['t']/data['t'][:,:,[0]])[:,:,1]*y if mode=='linked' else np.zeros_like(y)
    # The date of the first need for own supplements holds this shift ceiling fixed.
    crossing = rhs-np.cumsum(high,axis=1)>1.e-9
    first = np.where(crossing.any(1),np.argmax(crossing,axis=1)+1,0)
    return dict(idle=lam,buy=buy,clients=y.sum(1),balance=company[:,-1],
                mandatory=low.sum(1),mica_defer=data['surplus']+other.sum(1),first=first),y


def scenarios():
    for n in PLAN['horizons']:
        for clock in PLAN['clocks']:
            for restore in PLAN['restore']:
                for mode in PLAN['keys']:
                    for clients in ([False,True] if mode in ('sc_only','linked') else [False]):
                        name = f'{n}_{clock}_{restore}_{mode}'+('_orders' if clients else '')
                        yield name,n,clock,restore,mode,clients


def profile(q,u):
    d = days()
    total = q.sum(1)
    low,hi = q-PLAN['rounding'],q+PLAN['rounding']
    # No period-by-period market quantities enter the portable audit.
    def aggregate(n):
        head = q[1:n+1].sum(0)
        return dict(total=float(head.sum()/(total[0]*d[1:n+1].sum())-1.),
                    contributions=((head/d[1:n+1].sum()-q[0])/total[0]).tolist())
    t = int(np.argmax(total))
    return dict(peak=DATES[t],peak_relative=float(total[t]/total[0]-1.),
                february=float(total[-1]/total[0]-1.),february_daily=float(total[-1]/total[0]/d[-1]-1.),
                final_capacity_low=(low[-1]/hi[0]*(u[0]-.5)/(u[-1]+.5)-1.).tolist(),
                final_capacity_high=(hi[-1]/low[0]*(u[0]+.5)/(u[-1]-.5)-1.).tolist(),
                same_side=int(((q[1:,0]>q[0,0])&(q[1:,1]<q[0,1])).sum()),
                sep=aggregate(3),feb=aggregate(8))


def summaries(batch,q,role):
    results,plans,allocations = {},[],[]
    prior = read(la.OUT)['cases'][role]['ledger']
    for key,n,clock,restore,mode,clients in scenarios():
        data = prepare(batch,q,n,clock)
        result,y = solve(data,mode,restore,clients)
        if n==3 and mode=='fixed' and restore==0:
            np.testing.assert_allclose(la.box(result['buy']),prior[clock]['sc']['need'],
                                       atol=1.e-11,rtol=0.)
            np.testing.assert_allclose(la.box(result['mica_defer']),prior[clock]['mica']['unused'],
                                       atol=1.e-11,rtol=0.)
        record = {k:la.box(x) for k,x in result.items() if k!='first'}
        record['first_need'] = np.bincount(result['first'],minlength=n+1).tolist()
        record['draw'] = la.box(data['short'][:,-1])
        record['opening'] = la.box(data['b'][:,0])
        record['need_paths'] = int(np.sum(result['buy']>1.e-9))
        results[key] = record
        for i in range(256):
            plans.append(dict(role=role,case=key,path=i,**{k:v[i] for k,v in result.items()}))
        # Keep the actual feasible assignment, including timing, on the licensed machine.
        for month in range(n):
            for i in range(256):
                allocations.append(dict(role=role,case=key,path=i,date=DATES[1+month],
                                        extra_sc=y[i,month]))
    return results,plans,allocations


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['simulation']==RUN and list(v['cases'])==list(RUN['roles'])
            and v['source']==obs.source_index()[1]['TH2603'] and len(v['archive'])==64,
            'Study and source signatures')
    for period in ['sep','feb']:
        a = v['quantity'][period]
        require(abs(sum(a['contributions'])-a['total'])<1.e-12,'Three-route aggregate')
    for role,doc in v['cases'].items():
        checks = doc['checks']
        require(checks['static']==9*256 and checks['dynamic']==20 and
                checks['old_error']<1.e-11 and checks['peak']<=RUN['limits'][0] and
                checks['settlement']<=RUN['limits'][1] and checks['floor']>0.,'Replay acceptance')
        records = doc['results']
        require(list(records)==[r[0] for r in scenarios()],'All sensitivity cases')
        for key,n,clock,restore,mode,clients in scenarios():
            rec = records[key]
            for field,b in rec.items():
                if field not in ('first_need','need_paths'):
                    require(len(b)==3 and np.isfinite(b).all() and b==sorted(b) and
                            b[0]>=-1.e-9,'Bounds '+field)
            first = rec['first_need']
            require(len(first)==n+1 and sum(first)==256 and min(first)>=0 and
                    first[0]==256-rec['need_paths'] and rec['idle'][-1]<=1.,'Timing and counts')
            if clients:
                require(rec['buy'][-1]==0.,'No extra own supply')
            if mode in ('fixed','pooled'):
                require(rec['clients'][-1]==0.,'No new orders')
            reference = records[f'{n}_{clock}_{restore}_pooled']
            require(np.all(np.array(rec['idle'])>=np.array(reference['idle'])-1.e-10),
                    'Pure equipment bound')
    return v


def run(base,src,out):
    private_directory(out)
    prior = read(src/'audit.json')
    require(all(prior[k]==v for k,v in origin().items()),'Raw replay signature')
    table = rows(src/'flows.csv',prior['local_sha256']['flows.csv'])
    q,u,obs_rows,index = survey(base)
    result = dict(plan=PLAN,simulation=RUN,sha256_lf=fingerprints(FILES),archive=digest(src/'audit.json'),
                  source=index,quantity=profile(q,u),cases={})
    all_rows,allocation = [],[]
    for role in RUN['roles']:
        batch,checks = tape_book(table,prior,role)
        score,plans,actions = summaries(batch,q,role)
        result['cases'][role] = dict(checks=checks,results=score)
        all_rows.extend(plans)
        allocation.extend(actions)
    return finish(out,validate(result),{'plans.csv':all_rows,'orders.csv':allocation,
                                       'survey.csv':obs_rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--src',type=Path,required=True)
    cli.add_argument('--simulate',action='store_true')
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.simulate:
        require(args.out is None and not args.publish,'Separate raw replay')
        archive(args.base,args.src)
    else:
        require(args.out is not None,'Output folder')
        v = run(args.base,args.src,args.out)
        if args.publish:
            write_json(OUT,v)
