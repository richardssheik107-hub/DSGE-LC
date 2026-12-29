"""#777. Dated reservations by production route on the original D siblings."""
import argparse
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import (dispatch_native_observed as native, dispatch_pair_inputs as pair,
               dispatch_plan_table as table)
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_line_reserve_20261229.json'
PUBLIC = VERIFY/REG.name
plan,clock = pair.prior,native.clock
FILES = list(dict.fromkeys([*native.FILES,*pair.FILES,*table.FILES,table.PUBLIC,
                            *table.pair.one.FILES,REG,Path(__file__).resolve()]))
DAYS = ('2025-03','2025-05','2025-07','2025-08','2025-09','2026-03')
ROUTES = ('sc','mica','salt')
CLOCK = ('monthly','daily')
RESERVE = ('installed','line','pool','both')
ORE = ('keep','free')
EVIDENCE = ('steel','joint','route')
DIAG = ('toll_over','installed_over','month_line_over','day_line_over','ore_over',
        'ore_above_installed','ore_above_month_line','ore_above_day_line')
KEYS = ('w','q','toll','toll_need','own','slots','installed','ore_floor','low','previous',
        'steel','rates','sign','day_ratio','anchor')
TOL = 1.e-8
METHODS = {'A':'highs-ds','B':'phase1'}


def signature():
    s = read(REG)
    require(s['id']==777 and s['basis']==[320,607,707,711,751,755,758,766]
            and (s['roots'],s['parents'],s['addresses'])==(48,104,832)
            and (s['rule'],s['arm'],s['tolerance'])==('i1_near','both',TOL)
            and tuple(s['days'])==DAYS and tuple(s['routes'])==ROUTES==native.ROUTES==pair.ROUTES
            and tuple(s['clock'])==CLOCK and tuple(s['reserve'])==RESERVE and tuple(s['ore'])==ORE
            and tuple(s['evidence'])==EVIDENCE and set(DAYS)<=set(plan.DAYS),'Registered #777 design')
    return pair.fingerprint(fingerprints(FILES))


def observations(study,edition):
    """Signed route levels and directions by the previous calendar endpoint."""
    route,market = read(clock.routes.OUT),read(clock.market.OUT)
    clock.routes.validate(route)
    clock.market.validate(market)
    needed = set(DAYS)|set(map(clock._previous,DAYS))
    levels,public = clock._read(study,edition,route,market,needed)
    clock._window(levels,public,DAYS)
    result = {}
    for day in DAYS:
        prior,now = levels[clock._previous(day)],levels[day]
        rates = np.stack(((now-.5)/(prior+.5),(now+.5)/(prior-.5)))
        days = table.ratio(day,day)
        sign = (rates[0]>days).astype(int)-(rates[1]<days).astype(int)
        result[day] = dict(rates=rates,sign=sign,day_ratio=days)
    return result


def upstream(lab,edition):
    return {'755':digest(lab/'plan755'/(edition+'.npz')),
            '758':digest(pair.directory(lab,edition)/'manifest.json')}


def inputs(study,lab,edition):
    """Read original six single-date panels in signed parent and child order."""
    table.verify(read(table.PUBLIC))
    ref = table.pair.one.get_panel(lab,edition)
    route = observations(study,edition)
    observed = plan.prior.forecast.load(study,edition)['production']
    printed = np.column_stack([observed[k] for k in ('q0','h','q1','q0_half','h_half','q1_half')])
    separate = {day:panels['first'] for day,panels in pair.load(lab,edition) if day in DAYS}
    require(set(separate)==set(DAYS)-{'2025-03'},'Existing #758 single-date anchors')
    seq = plan.archive.generate(study/'交付与存量_20261226',study/'交付与货权_20261227',
                                'i1_near',edition,0,1)
    for day in plan.DAYS:
        selected = day in DAYS
        parts = []
        for k in range(8):
            d,p,j,t,(x,v),seal = next(seq)
            require((d,p,j,seal['id'],seal['rule'],seal['arm'],seal['sign'])
                    ==(day,k,2 if day=='2026-03' else 1,607,'i1_near','both',2*k+1),
                    'Complete signed parent order and delayed layer')
            if selected:
                with plan.archive.market.model.installed(t,'both'):
                    old = t.allocation(x[j-1],v[j-1])
                    previous = pair.cells._routes(old,len(old['q']))/old['q'][:,None]
                    row = pair.stage(t,x,v,j,0,old['q'])
                    toll = row['toll'][...,None]
                    row.update(previous=previous,toll_route=toll*t.m.mix,
                               toll_need=toll*t.m.other/t.m.ded)
                parts.append(row)
        if not selected:
            continue
        p = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        pair.link755(p,ref,day)
        if day in separate:
            for k in pair.FIELDS:
                plan.close(p[k],separate[day][k])
        idx = ref['day']==day
        reported = printed[plan.DAYS.index(day)]
        plan.close(ref['observed'][idx],np.tile(reported,(int(idx.sum()),1)))
        values,half = reported[:3],reported[3:]
        steel = np.stack(((values-half)/values[0],(values+half)/values[0]))
        result = {k:p[k] for k in ('w','q','toll_need','own','slots','installed','ore_floor','previous')}
        result.update(toll=p['toll_route'],low=ref['low'][idx],steel=steel,**route[day],
                      anchor=ref['pass_joint'][idx][:,[1,3],:])
        yield day,validate_input(result,day)
    require(next(seq,None) is None,'All original signed roots')


def validate_input(r,day):
    n = 64 if day=='2026-03' else 8
    require(set(r)==set(KEYS) and all(np.isfinite(np.asarray(q)).all() for q in r.values()),
            'Complete finite #777 input')
    for name in ('toll','toll_need','own','slots','installed'):
        require(r[name].shape==(n,8,3) and (r[name]>=-TOL).all(),'Line quantities '+name)
    require(r['ore_floor'].shape==(n,8,2) and (r['ore_floor']>0.).all()
            and r['previous'].shape==(n,3) and (r['previous']>0.).all()
            and r['steel'].shape==r['rates'].shape==(2,3) and r['sign'].shape==(3,)
            and r['anchor'].shape==(n,2,8) and r['anchor'].dtype.kind=='b'
            and r['day_ratio']==table.ratio(day,day),'Original support shapes and date')
    for name in ('w','q','low'):
        require(r[name].shape==(n,8) and (r[name]>0.).all(),'Sibling array '+name)
    for name in ('steel','rates'):
        require((r[name][0]>0.).all() and (r[name][0]<=r[name][1]).all(),'Ordered printed box '+name)
    ratio = r['day_ratio']
    require(np.array_equal(r['sign'],(r['rates'][0]>ratio).astype(int)-(r['rates'][1]<ratio).astype(int))
            and (r['toll_need']<=r['slots']+TOL).all() and (r['own']<=r['slots']+TOL).all()
            and (r['slots']<=r['installed']+TOL).all() and (r['low']<=r['q']+TOL).all(),
            'Native line capacities and conservative direction')
    plan.close(r['w'].sum(1),np.ones(n))
    plan.close(r['previous'].sum(1),np.ones(n))
    plan.close((r['own']+r['toll']).sum(-1),r['q'])
    return r


def reservation(installed,slots,clock_factor,mode):
    """Shared component ceilings and the optional pooled running budget."""
    require(mode in RESERVE and np.isfinite(clock_factor) and clock_factor>0.,'Registered reservation')
    roof = installed.max(0)
    if mode in ('line','both'):
        roof = np.minimum(roof,slots.max(0)*clock_factor)
    pool = slots.sum(1).max()*clock_factor if mode in ('pool','both') else None
    return roof,pool


# The coordinates are p, three shared reservation amounts, then eight rows
# of three own-route outputs in #607 order.
N = 28
P, B, Y = np.eye(N)[0],np.eye(N)[1:4],np.eye(N)[4:].reshape(8,3,N)


def feasible_system(r,j,clock_kind,mode,ore,evidence):
    """Construct one LP in output units normalized by the printed prior p."""
    factor = 1. if clock_kind=='monthly' else r['day_ratio']
    installed,slots = r['installed'],r['slots']
    roof,budget = reservation(installed,slots,factor,mode)
    cap = installed.copy()
    if ore=='keep':
        cap[:,:2] = np.minimum(cap[:,:2],r['own'][:,:2]+r['ore_floor'])
    ready = r['toll']
    total = Y+ready[...,None]*P
    branch = total.sum(1)
    rhs = []
    lhs = []

    def bound(rows,value=0.):
        rows = np.atleast_2d(rows)
        lhs.append(rows)
        rhs.append(np.broadcast_to(value,(len(rows),)))

    bound((Y-B[None]).reshape(-1,N))
    bound((Y-cap[...,None]*P).reshape(-1,N))
    bound(B-roof[:,None]*P)
    bound(r['toll_need'].max(0)[:,None]*P-B)
    bound(r['low'][:,None]*P-branch)
    if budget is not None:
        bound(B.sum(0)-budget*P)
    if evidence=='route':
        lower,upper = r['rates']*r['previous']
        bound(lower[:,None]*P-total[j])
        bound(total[j]-upper[:,None]*P)
        p = (1.,1.)
    else:
        p0,h,q = r['steel'].T
        p = tuple(p0)
        H = r['w']@branch
        bound(-H,-h[0])
        bound(H,h[1])
        bound(-branch[j],-q[0])
        bound(branch[j],q[1])
        if evidence=='joint':
            observed = r['previous'][:,None]*r['day_ratio']*P
            bound(r['sign'][:,None]*(observed-total[j]))
    return np.concatenate(lhs),np.concatenate(rhs),[p]+[(0.,None)]*(N-1)


def feasible(system,method):
    a,b,bounds = system
    if method=='phase1':
        return phase_one(a,b,bounds)
    res = linprog(np.zeros(N),A_ub=a,b_ub=b,bounds=bounds,method=method,
                  options=dict(threads=1,primal_feasibility_tolerance=1.e-9,
                               dual_feasibility_tolerance=1.e-9))
    if res.status==2:
        return False
    require(res.success and np.isfinite(res.x).all() and np.max(a@res.x-b)<=TOL
            and res.x[1:].min()>=-TOL and bounds[0][0]-TOL<=res.x[0]<=bounds[0][1]+TOL,
            'Successful audited feasible witness or formal infeasibility')
    return True


def phase_one(a,b,bounds):
    """Classify by the audited minimum common slack, including a dual bound."""
    matrix = np.column_stack((a,-np.ones(len(b))))
    cost = np.r_[np.zeros(N),1.]
    domain = bounds+[(0.,None)]
    result = linprog(cost,A_ub=matrix,b_ub=b,bounds=domain,method='highs-ds',
                     options=dict(threads=1,primal_feasibility_tolerance=1.e-9,
                                  dual_feasibility_tolerance=1.e-9))
    require(result.success and np.isfinite(result.x).all(),'Phase I always has a feasible relaxation')
    x,slack = result.x[:-1],result.x[-1]
    require(np.max(matrix@result.x-b)<=TOL and x[1:].min()>=-TOL and slack>=-TOL
            and bounds[0][0]-TOL<=x[0]<=bounds[0][1]+TOL,'Phase I primal certificate')
    inequality,lower,upper = result.ineqlin.marginals,result.lower.marginals,result.upper.marginals
    lower_bound = b@inequality+bounds[0][0]*lower[0]+bounds[0][1]*upper[0]
    require(max(inequality.max(),-lower.min(),upper.max())<=TOL and np.max(abs(upper[1:]))<=TOL
            and np.max(abs(matrix.T@inequality+lower+upper-cost))<=TOL
            and abs(lower_bound-slack)<=TOL,'Phase I dual certificate and gap')
    if slack<=TOL and np.max(a@x-b)<=TOL:
        return True
    require(lower_bound>TOL,'Phase I cannot classify a numerical boundary')
    return False


def line_bounds(r):
    """Single-line necessary magnitude bounds independent of the Steel ledger."""
    wanted = r['previous'][:,None,:]*r['rates'][:,None,None,:]
    required = np.maximum(wanted[0]-r['toll'],0.)
    installed = r['installed']
    running = r['slots'].max(1)[:,None,:]
    monthly = np.minimum(installed,running)
    daily = np.minimum(installed,r['day_ratio']*running)
    limit = r['own']+np.concatenate((r['ore_floor'],np.zeros_like(required[...,:1])),axis=-1)
    ore = required>limit+TOL
    ore[...,2] = False
    redundant = []
    for cap in (installed,monthly,daily):
        can_drop = limit>=cap-TOL
        can_drop[...,2] = True
        redundant.append(can_drop)
    return dict(zip(DIAG,(r['toll']>wanted[1]+TOL,required>installed+TOL,
                          required>monthly+TOL,required>daily+TOL,ore,*redundant),strict=True))


def calculate_day(r,method='highs-ds'):
    """Run only small linear programs; this does not solve a model tree."""
    require(method in METHODS.values(),'Registered independent HiGHS implementations')
    n = len(r['w'])
    clocks = {t:{cap:{ore:{obs:np.empty((n,8),bool) for obs in EVIDENCE} for ore in ORE}
                 for cap in RESERVE} for t in CLOCK}
    per_parent = ('w','toll','toll_need','own','slots','installed','ore_floor','low','previous')
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for i in range(n):
            a = {k:r[k][i] if k in per_parent else r[k] for k in r}
            for j in range(8):
                for clock_kind in CLOCK:
                    for mode in RESERVE:
                        for ore in ORE:
                            for evidence in EVIDENCE:
                                cell = clocks[clock_kind][mode][ore][evidence]
                                if clock_kind=='daily' and mode=='installed':
                                    cell[i,j] = clocks['monthly'][mode][ore][evidence][i,j]
                                else:
                                    cell[i,j] = feasible(feasible_system(a,j,clock_kind,mode,ore,evidence),
                                                         method)
    result = dict(cases=clocks,lines=line_bounds(r))
    return check_detail(r,result)


def check_detail(r,detail):
    cases,lines = detail['cases'],detail['lines']
    require(tuple(cases)==CLOCK and tuple(lines)==DIAG,'Registered diagnostics and clocks')
    for k,y in line_bounds(r).items():
        require(lines[k].dtype.kind=='b' and np.array_equal(y,lines[k]),'Independent line bounds')
    for label,block in cases.items():
        require(tuple(block)==RESERVE,'Registered reservation order')
        for mode,rows in block.items():
            require(tuple(rows)==ORE,'Registered ore order')
            keep,free = (rows[k] for k in ORE)
            require(tuple(keep)==tuple(free)==EVIDENCE,'Registered evidence order')
            for key in EVIDENCE:
                small,big = keep[key],free[key]
                require(small.dtype.kind==big.dtype.kind=='b' and small.shape==big.shape==r['w'].shape
                        and np.all(small<=big),'Nested ore constraints')
                redundant = ('ore_above_installed' if mode in ('installed','pool')
                             else ('ore_above_month_line' if label=='monthly' else 'ore_above_day_line'))
                implied = lines[redundant].all(axis=(1,2))
                require(np.array_equal(small[implied],big[implied]),'Structurally redundant ore faces')
            for row in (keep,free):
                require((row['joint']<=row['steel']).all(),'Directions restrict the same steel box')
        for low,hi in (('both','line'),('both','pool'),('line','installed'),('pool','installed')):
            for ore in ORE:
                for k in EVIDENCE:
                    require(np.all(block[low][ore][k]<=block[hi][ore][k]),'Nested reservation limits')
        for i,ore in enumerate(ORE):
            require(np.array_equal(block['installed'][ore]['steel'],r['anchor'][:,i]),
                    'Installed steel case reproduces #755 with both ore choices')
    for ore in ORE:
        for key in EVIDENCE:
            require(np.array_equal(cases['monthly']['installed'][ore][key],
                                   cases['daily']['installed'][ore][key]),'No active reserve calendar in installed')
    return detail


def summarize(r,detail):
    cases = {}
    for date,clock_cases in detail['cases'].items():
        cases[date] = {mode:{ore:{label:int(x.sum()) for label,x in evidence.items()}
                             for ore,evidence in data.items()} for mode,data in clock_cases.items()}
    lines = {k:dict(zip(ROUTES,map(int,y.sum(axis=(0,1))),strict=True)) for k,y in detail['lines'].items()}
    return dict(parents=len(r['w']),addresses=r['w'].size,cases=cases,lines=lines)


def verify(body):
    require(set(body)=={'id','source','inputs','rows','fingerprint'} and body['id']==777
            and body['source']==signature() and tuple(body['rows'])==DAYS
            and _hash(body['inputs'])
            and body['fingerprint']==pair.fingerprint({k:y for k,y in body.items() if k!='fingerprint'}),
            'Portable aggregate fingerprint and original sources')
    for day,row in body['rows'].items():
        n = 64 if day=='2026-03' else 8
        count = 8*n
        require(set(row)=={'parents','addresses','cases','lines'} and (row['parents'],row['addresses'])==(n,count)
                and tuple(row['cases'])==CLOCK and tuple(row['lines'])==DIAG,'Portable counts by date')
        for lines in row['lines'].values():
            require(tuple(lines)==ROUTES and all(type(k) is int and 0<=k<=count for k in lines.values()),
                    'Aggregate line counts only')
        require(row['lines']['ore_over']['salt']==0 and
                all(row['lines'][name]['salt']==count for name in DIAG[-3:]),'Salt lake has no native ore bound')
        for clocks in row['cases'].values():
            require(tuple(clocks)==RESERVE,'Aggregate cases')
            for group in clocks.values():
                require(tuple(group)==ORE,'Aggregate ore choices')
                for counts in group.values():
                    require(tuple(counts)==EVIDENCE and all(type(v) is int and 0<=v<=count for v in counts.values())
                            and counts['joint']<=counts['steel'],'Feasibility counts only')
                require(all(group['keep'][k]<=group['free'][k] for k in EVIDENCE),'Aggregate ore ordering')
            for low,hi in (('both','line'),('both','pool'),('line','installed'),('pool','installed')):
                require(all(clocks[low][ore][k]<=clocks[hi][ore][k] for ore in ORE for k in EVIDENCE),
                        'Aggregate reservation ordering')
        require(row['cases']['monthly']['installed']==row['cases']['daily']['installed'],
                'Installed counts independent of calendar benchmark')
    return body['fingerprint']


def _hash(s):
    return isinstance(s,str) and len(s)==64 and set(s)<=set('0123456789abcdef')


def _serial(obj):
    if isinstance(obj,dict):
        return {k:_serial(value) for k,value in obj.items()}
    return obj.tolist() if isinstance(obj,np.ndarray) else obj


def _arrays(r):
    return {k:float(y) if k=='day_ratio' else np.asarray(y) for k,y in r.items()}


def _detail(data):
    return dict(cases={clock:{mode:{ore:{k:np.asarray(y) for k,y in e.items()} for ore,e in o.items()}
                                  for mode,o in m.items()} for clock,m in data['cases'].items()},
                lines={k:np.asarray(y) for k,y in data['lines'].items()})


def directory(lab):
    lab = Path(lab).resolve()
    path = lab/'reserve777'/'certified'
    require(not lab.is_relative_to(ROOT) and path.resolve()==path,'Dedicated private #777 directory')
    return path


def manifest(lab,edition):
    require(edition in METHODS,'Registered archive edition')
    path = directory(lab)/(edition+'.json')
    require(path.resolve()==path,'Dedicated #777 archive')
    signed = read(path)
    require(set(signed)=={'id','source','upstream','rows','seal','edition','method'}
            and signed['id']==777 and signed['edition']==edition and signed['method']==METHODS[edition]
            and signed['source']==signature() and signed['upstream']==upstream(Path(lab),edition)
            and tuple(signed['rows'])==DAYS and signed['seal']==pair.fingerprint(signed['rows']),
            'Complete signed #777 edition and input anchors')
    return signed


def load(lab,edition):
    """Yield a date, validated original input panel and audited address masks."""
    archive = manifest(lab,edition)
    for day,record in archive['rows'].items():
        require(set(record)=={'input','detail'},'Dedicated private record')
        inp = validate_input(_arrays(record['input']),day)
        yield day,inp,check_detail(inp,_detail(record['detail']))


def run(lab,edition,publish=False,study=None):
    lab = Path(lab).resolve()
    require(edition in METHODS and (not publish or edition=='B'),'Publication uses independent B')
    study = lab.parent.parent if study is None else Path(study).resolve()
    folder = directory(lab)
    source,anchors = signature(),upstream(lab,edition)
    earlier = manifest(lab,'A') if edition=='B' else None
    folder.mkdir(parents=True,exist_ok=True)
    rows,aggregates = {},{}
    for day,r in inputs(study,lab,edition):
        detail = calculate_day(r,METHODS[edition])
        record = dict(input=_serial(r),detail=_serial(detail))
        if earlier is not None:
            require(record==earlier['rows'][day],'Independent input and solution-mask equality '+day)
        rows[day] = record
        aggregates[day] = summarize(r,detail)
        print(edition,day,'line reservations',flush=True)
    require(tuple(rows)==DAYS and (source,anchors)==(signature(),upstream(lab,edition)),
            'Six complete stable date panels')
    seal = pair.fingerprint(rows)
    archive = dict(id=777,source=source,upstream=anchors,rows=rows,seal=seal,edition=edition,
                   method=METHODS[edition])
    output = folder/(edition+'.json')
    require(output.resolve()==output,'Dedicated line certificate path')
    if not output.exists():
        write_json(output,archive)
    require(read(output)==archive,'Immutable line certificate')
    body = dict(id=777,source=source,inputs=seal,rows=aggregates)
    result = dict(body,fingerprint=pair.fingerprint(body))
    verify(result)
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if PUBLIC.exists():
        require(result==read(PUBLIC),'Consistent public aggregation')
    return result['fingerprint']


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--study',type=Path)
    cli.add_argument('--edition',choices=tuple(METHODS))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.lab is None:
        require(args.study is None and args.edition is None and not args.publish,'Portable evidence check')
        print('Checked #777',verify(read(PUBLIC)))
    else:
        print('Checked #777',run(args.lab,args.edition,args.publish,args.study))
