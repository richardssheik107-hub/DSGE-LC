"""Who bears an initial ore surprise? Deterministic, matched-wealth comparisons.

Re-solve each model at zero continuation risk with zero old and new positions.
A transfer is an exogenous, zero-sum addition to first-date liquid wealth.
There is no intervention on any positive-risk policy or any equilibrium price.
"""
import argparse
import csv
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

from model.dsge import linear_re
from . import feed_boundary as b
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_feed_settlement_20261223.json'
FILES = list(dict.fromkeys([*b.FILES,b.OUT,Path(linear_re.__file__).resolve(),Path(__file__).resolve()]))
RULES = ['flow','reserve']
SOURCES = ['zero',*RULES]
CLOSURES = ['log','level']
DATES = b.HORIZONS
DONOR_DATE = DATES[-1]
METRICS = [f'{k}_{n}' for n in b.AREAS for k in ['price','loss']]+['price_first','loss_first']
PHYSICAL = ['divert','draw','use_cut','total','other','toll','flexible','ordered','inventory','decay']
FIELDS = ['steps','residual','unscaled','ledger','closure','log_gap','settlement',
          'slack','headroom','consumption','funds','debt','net_transfer','balance']
LIMIT = dict(raw=b.LIMIT['raw'],settlement=b.LIMIT['settlement'],solver=b.LIMIT['solver'],
             tail=b.LIMIT['tail'],front=b.LIMIT['months'],annuity=1.e-8,graph=1.e-8)
PLAN = dict(keys=b.KEYS,rules=RULES,transfers=SOURCES,terminal=CLOSURES,horizons=DATES,
            donor_horizon=DONOR_DATE,metrics=METRICS,channels=PHYSICAL,checks=FIELDS,
            limits=LIMIT,scenarios=[list(z) for z in b.SCENARIOS],family=b.PLAN['family'],
            bridge=['nonterminal','terminal','observable_first36','coordinates_all_dates'],
            translation=['residual','ledger','coordinates_all_dates','observable_all_dates',
                         'bond_consumption','slack','funds','debt'],
            units='Relative to anchor: price excess and output shortfall. Signed sum from notice '
                  'for 12, 24 or 36 observations. First refers to first disrupted date. '
                  'Channels are 12-date signed shares of the physical deficit.',
            initial='Liquid transfer in anchor wealth units, producer, downstream, financial. '
                    'Zero balance change for workers and zero net supply.',
            note='Deterministic after announcement. Zero old and new positions. Both recipients '
                 'start under the same three alternative zero-sum balance changes. No choice or '
                 'repricing of a positive-risk hedge. Level closure applies only to the three '
                 'trading sectors at the terminal date, with the same first derivative.')
peak = b.peak


def payment(parent,key,i,rule,h=DONOR_DATE):
    """Observed first-date distribution from an existing simulated case, order I,D,F."""
    model = parent['models'][b.title(key,rule=='reserve')]
    p = model['pairs'][i]['paths'][str(h)]
    volume = np.array(model['hedge'])
    w = volume*model['p0']*p['finite'][0][b.REPORTED.index('spot')]
    close(w[0],p['audit']['funding']['producer_transfer'],1.e-12)
    close(w.sum(),0.,1.e-13)
    require(p['audit']['funding']['later']<LIMIT['settlement'],'Later surprise')
    return w


def check_graph(s):
    """Response to a unit of I or D wealth financed by F in level units."""
    m,p = s.m,s.m.p
    require(tuple(p.gamma[1:])==(2.,2.,2.) and m.hslice==slice(14,16) and
            (s.hedge==0.).all() and m.npositive==24 and m.nu==26,'Deterministic sectors')
    shift = np.zeros((m.ns,2))
    shift[12:14] = np.diag(1./m.scale[12:14])
    target = np.zeros((m.npositive,2))
    target[8:11] = ((1.-p.beta)*np.array([[1.,0.],[0.,1.],[-1.,-1.]])/
                     m.c0.consumption[1:,None])
    return dict(controls=peak(s.G@shift-target),wealth=peak(s.T@shift-shift))


class Rule:
    """Independent graph for zero holdings. Expose only deterministic path routines."""

    decode = b.feed.Access.decode
    transition = b.feed.Access.transition
    conditions = b.feed.Access.conditions
    residual = b.feed.Access.residual
    factor = b.feed.Access.factor

    def __init__(self,key,rule):
        require(key in b.KEYS and rule in RULES,'Design')
        m = self.m = b.feed.Materials(key,PLAN['family'],rule=='reserve')
        sol = linear_re.solve_linear(m,holdings=(0.,0.))
        self.hedge = sol['holdings']
        self.center = m.center.copy()
        self.center[m.hslice] = 0.
        self.G,self.T = sol['policy'],sol['transition']
        self.width = m.ns+m.npositive
        self.keep = np.r_[0:11,13:m.nu]
        self.factors = {}
        self.J = sol['derivatives']
        self.anchor = self.decode(np.zeros((1,self.width)),np.zeros((1,2)))[1]
        ev = sol['closed_eigenvalues']
        self.quality = dict(ns=m.ns,steady=m.stationary_check(sol),
                            linear=float(sol['linear_equation_max_residual']),
                            neutral=int(sum(abs(ev-1.)<2.e-7)),radius=float(max(abs(ev))),
                            graph=float(sol['graph_condition_number']),**check_graph(self))


class Problem:
    """Initial boundary and terminal choice for a given deterministic equilibrium."""

    def __init__(self,rule,w,closure):
        require(closure in CLOSURES and w.shape==(3,) and np.isfinite(w).all()
                and abs(w.sum())<1.e-12,'Unbalanced settlement')
        self.rule,self.closure,self.w = rule,closure,w.copy()
        self.m,self.width,self.G = rule.m,rule.width,rule.G
        self.hedge,self.anchor = rule.hedge,rule.anchor
        self.decode,self.transition = rule.decode,rule.transition
        self.conditions,self.factor = rule.conditions,rule.factor
        # b.audit reads this explicit initial target. All dates still decode
        # with respect to the same stationary center, without a permanent subsidy.
        self.center = rule.center.copy()
        self.center[12:14] += w[:2]
        self.offset = (self.center-rule.center)/rule.m.scale
        self.ids = slice(self.m.ns+8,self.m.ns+11)

    def residual(self,v,d):
        u = self.rule.residual(v,d)
        u[0,:self.m.ns] -= self.offset
        if self.closure=='level':
            # exp(relative log) - 1 and the log have the same derivative at zero.
            u[-1,self.ids] = np.expm1(v[-1,self.ids])-self.G[8:11]@v[-1,:self.m.ns]
        return u


def annuity(q,beta):
    """Cost and declining balances of one common growth-adjusted annuity."""
    require(q.ndim==1 and len(q)>1 and np.isfinite(q).all() and min(q)>0. and 0.<beta<1.,
            'Positive discount curve')
    growth = np.r_[1.,np.cumprod(np.sqrt(beta/q))]
    discounts = np.r_[1.,np.cumprod(q)]
    cost = float(discounts[:-1]@growth[:-1]+discounts[-1]*growth[-1]/(1.-beta))
    coupon = growth/cost
    balances = np.r_[1.,1.-np.cumsum(coupon[:-1]*discounts[:-1])]/discounts
    require(min(coupon)>0. and min(balances)>0.,'Positive annuity account')
    close(peak(balances[:-1]-coupon[:-1]-q*balances[1:],
               coupon[-1]-(1.-beta)*balances[-1]),0.,1.e-12)
    return coupon,balances


def translate(s,v,d,w):
    """Construct an alternative level-closure solution without a new root solve.

    Consumption, unlike its log, is additive. Include the third trading party
    explicitly in consumption, implicitly as residual bond supply.
    """
    require(s.closure=='level' and (s.w==0.).all() and abs(w.sum())<1.e-12,'Translation base')
    _,z = s.decode(v,d)
    pay,bal = annuity(z['bond_price'][:-1],s.m.p.beta)
    moved = v.copy()
    moved[:,12:14] += bal[:,None]*w[:2]/s.m.scale[12:14]
    change = pay[:,None]*w[None,:]
    positive = z['consumption'][:,1:]
    require((positive+change>0.).all(),'Translated consumption')
    moved[:,s.ids] += np.log1p(change/positive)
    return moved,pay,bal


def measured(s,z,case):
    view = b.view(s,z)
    values = []
    for n in b.AREAS:
        values.extend([float(sum(view[:n,0])),-float(sum(view[:n,2]))])
    first = case[1]
    values.extend([float(view[first,0]),-float(view[first,2])])
    return values


def diagnostic(s,case,d,v,trace):
    """Recheck all dated equations and the actual boundary separately."""
    x,z,a = b.audit(s,d,v)
    f = s.residual(v,d)
    # b.audit reports the parent log closure even for the supplementary
    # level problem. Keep it as a diagnostic, not a dated Euler equation.
    raw = a['error']
    old = raw['terminal']
    if s.closure=='log':
        close(old,peak(f[-1,s.m.ns:]),1.e-13)
    err = max(k for name,k in raw.items() if name!='terminal')
    w = np.column_stack([x[:1,11:14],-x[:1,11:14].sum(1)])
    transfer_error = peak(w[0]-np.array(s.m.p.anchor_bonds)-np.r_[0.,s.w])
    flow = b.cumulative(s,z,case,12)
    checks = [len(trace)-1,peak(f),raw['raw'],err,peak(f[-1,s.m.ns:]),old,
              max(a['settlement'],a['funding']['later']),min(a['slack'].values()),
              1.-max(a['intensity'],a['hours']),b.floor(z['consumption']),
              a['funding']['wealth'],a['funding']['credit'],transfer_error,b.area_error(flow)]
    close(checks[1],trace[-1],1.e-12)
    record = dict(values=measured(s,z,case),checks=checks,channels=[flow[k] for k in PHYSICAL])
    return record,x,z


def checks(row,closure):
    require(closure in CLOSURES and len(row['values'])==len(METRICS) and len(row['channels'])==len(PHYSICAL)
            and len(row['checks'])==len(FIELDS) and np.isfinite([*row['values'],*row['checks'],
                                                                  *row['channels']]).all(),'Row')
    v = dict(zip(FIELDS,row['checks'],strict=True))
    require(min(v.values())>=0. and isinstance(v['steps'],int) and
            0<v['steps']<=b.LIMIT['chord']+b.LIMIT['newton'] and
            min(v['slack'],v['headroom'],v['consumption'],v['funds'],v['debt'])>0.
            and v['residual']<LIMIT['solver'] and v['settlement']<LIMIT['settlement']
            and max(v['unscaled'],v['ledger'],v['closure'],v['net_transfer'],v['balance'])<LIMIT['raw']
            and (closure!='log' or v['log_gap']<LIMIT['solver']),'Boundary or feasibility')
    a = dict(zip(PHYSICAL,row['channels'],strict=True))
    close(a['divert']+a['draw']+a['use_cut'],1.,LIMIT['raw'])
    close(a['total']+a['other']+a['toll'],a['use_cut'],LIMIT['raw'])
    close(sum(a[k] for k in PHYSICAL[-4:]),a['total'],LIMIT['raw'])


def projected(source,prefix,s,d,v):
    """Replace old positions with the same first-date net liquidation proceeds."""
    require(s.closure=='log','Compare original closure')
    earlier = source[prefix+'v'].copy()
    require(peak(earlier[:,14:16])<LIMIT['settlement'] and
            np.array_equal(source[prefix+'d'],d),'No change of old holdings')
    # Original state coordinates use deviations from the selected portfolio.
    # The new zero anchor therefore drops the positions automatically.
    earlier[0,:s.m.ns] += s.offset
    u = s.residual(earlier,d)
    _,z = s.decode(v,d)
    front = LIMIT['front']
    actual = source[prefix+'finite']
    return [peak(u[:-1],u[-1,:s.m.ns]),peak(u[-1,s.m.ns:]),
            peak((b.view(s,z)-actual)[:front]),peak(v-earlier)]


def witness(base,target,original,moved,d):
    """Verify the annuity translation separately from the endpoint root solve."""
    guess,pay,bal = translate(base,original,d,target.w)
    a,z = base.decode(original,d)
    x,y,c = b.audit(target,d,guess)
    implied = np.column_stack([x[:,12:14]-a[:,12:14],-(x[:,11:14]-a[:,11:14]).sum(1)])
    err = max(x for name,x in c['error'].items() if name!='terminal')
    return [peak(target.residual(guess,d)),err,peak(guess-moved),
            peak(b.view(target,y)-b.view(base,z)),
            peak(implied-bal[:,None]*target.w,y['consumption'][:,1:]-
                 z['consumption'][:,1:]-pay[:,None]*target.w),
            min(c['slack'].values()),c['funding']['wealth'],c['funding']['credit']]


def stats(parent,key,i):
    """Original §144 price and quantity areas for the primary horizon only."""
    rows = []
    for rule in RULES:
        row = parent['models'][b.title(key,rule=='reserve')]['pairs'][i]['paths'][str(DONOR_DATE)]
        fields = [row['areas'][str(n)][k] for n in b.AREAS for k in ('price_area','quantity_loss')]
        first = dict(zip(b.REPORTED,row['finite'][1],strict=True))
        fields.extend([first['spot'],-first['q']])
        rows.append(fields)
    return np.array(rows)


def comparison(table):
    """Symmetric difference and the interaction, in observable units."""
    y = np.array([[row['values'] for row in table[rule]] for rule in RULES])
    matched = y[1,2]-y[0,1]
    common = y[1]-y[0]
    effect = (common[1]+common[2])*.5
    wealth = (y[:,2]-y[:,1]).mean(0)
    close(peak(matched-effect-wealth),0.,1.e-13)
    return dict(zero=common[0],from_flow=common[1],from_reserve=common[2],
                diagonal=matched,rule=effect,transfer=wealth,interaction=common[2]-common[1])


def check_reference(parent,key,i,record):
    require(record['scenario']==list(b.SCENARIOS[i]) and list(record['periods'])==list(map(str,DATES)),
            'Scenario calendars')
    w = np.array([np.zeros(3)]+[payment(parent,key,i,r) for r in RULES])
    close(peak(w-np.array(record['initial'])),0.,1.e-14)
    require(list(record['bridge'])==RULES,'Matched original cases')
    for p in record['bridge'].values():
        require(len(p)==len(PLAN['bridge']) and np.isfinite(p).all() and
                0.<=min(p)<=max(p)<LIMIT['annuity'],'Projection of issued claims')
    for h,data in record['periods'].items():
        require(list(data)==CLOSURES,'Both terminal conditions')
        for terminal,table in data.items():
            require(list(table)==RULES,'No missing model')
            for name,cases in table.items():
                require(len(cases)==len(SOURCES),'No missing transfer')
                for k,z in enumerate(cases):
                    checks(z,terminal)
                    if terminal=='level' and k:
                        a = z['annuity']
                        require(len(a)==len(PLAN['translation']) and np.isfinite(a).all() and min(a)>=0. and
                                max(a[:5])<LIMIT['annuity'] and min(a[5:])>0.,
                                'Feasible translation')
                        close(peak(np.array(z['values'])-cases[0]['values']),0.,LIMIT['annuity'])
                    else:
                        require('annuity' not in z,'No translation outside level alternatives')
            comparison(table)
    values = record['periods'][str(DONOR_DATE)]['log']
    archival = stats(parent,key,i)
    for j,name in enumerate(RULES):
        close(peak(values[name][j+1]['values']-archival[j]),0.,LIMIT['annuity'])
    require(list(record['tails'])==CLOSURES,'Tail coverage')
    for k,v in record['tails'].items():
        require(len(v)==len(RULES)*len(SOURCES) and np.isfinite(v).all() and
                0.<=min(v)<=max(v)<LIMIT['tail'],
                'Same transfer and different end dates')
        for j,r in enumerate(RULES):
            for col in range(len(SOURCES)):
                a0,a1 = [np.array(item[k][r][col]['values']) for item in record['periods'].values()]
                n = np.repeat(b.AREAS+[1],2)
                require(peak((a0-a1)/n)<=v[3*j+col]+1.e-12,'Tail bound by observable')


def input_data():
    parent = b.validate(read(b.OUT))
    require(not parent['failed'] and DATES==[68,100] and b.AREAS==[12,24,36],
            'Section 144 checks and calendars required')
    return parent


def table_sha(rows):
    """Match record.write_csv on the public diagnostics without writing files."""
    f = io.StringIO(newline='')
    writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return hashlib.sha256(f.getvalue().encode('utf-8-sig')).hexdigest()


def validate(v):
    check_hashes(v,FILES)
    p = input_data()
    require(v['plan']==PLAN and v['source_paths']==p['archive_sha256'] and
            len(bytes.fromhex(v['paths']))==32 and list(v['designs'])==b.KEYS,'Inputs')
    for name,entry in v['designs'].items():
        require(list(entry['quality'])==RULES and len(entry['pairs'])==len(b.SCENARIOS),'Coverage')
        for rule,t in entry['quality'].items():
            require(t['ns']==25+2*(rule=='reserve') and t['neutral']==3 and
                    t['radius']<1.00002 and 1.<=t['graph']<1.e5 and
                    max(t[k] for k in ['steady','linear','controls','wealth'])<LIMIT['graph'],
                    'Stable graph and transfer directions')
        for i,row in enumerate(entry['pairs']):
            check_reference(p,name,i,row)
    require(v['local_sha256']=={k:table_sha(x) for k,x in traces(v,p).items()},'Tables')
    return v


def traces(v,parent):
    rows,ledger,details = [],[],[]
    for key,entry in v['designs'].items():
        for i,pair in enumerate(entry['pairs']):
            r,l,u,d = pair['scenario']
            reference = stats(parent,key,i)
            for h,period in pair['periods'].items():
                for closure,table in period.items():
                    left = dict(key=key,ore=r,lead=l,duration=u,loss=d,horizon=h,terminal=closure)
                    result = comparison(table)
                    for j,field in enumerate(METRICS):
                        # Original reference always uses H=100, even for the sensitivity rows.
                        rows.append(dict(**left,field=field,original100=reference[1,j]-reference[0,j],
                                         **{k:v[j] for k,v in result.items()}))
                    for rule,data in table.items():
                        for source,y in zip(SOURCES,data,strict=True):
                            info = dict(**left,rule=rule,source=source)
                            ledger.append(dict(**info,**dict(zip(PHYSICAL,y['channels'],strict=True))))
                            details.append(dict(**info,**dict(zip(FIELDS,y['checks'],strict=True))))
    return {'comparison.csv':rows,'channels.csv':ledger,'checks.csv':details}


def boundary(s,d,archive,key,replay):
    if replay:
        v,t = archive[key],archive[key+'_norm']
        require(v.shape==(len(d),s.width) and np.isfinite(v).all() and
                t.ndim==1 and np.isfinite(t).all() and (np.diff(t)<0.).all(),
                'Invalid archive dimensions or iteration trace')
        return v,t
    v,info = b.solve(s,d)
    require(info['status']=='solved','No convergence for '+key)
    trace = np.array(info['trace'])
    # Write one path at a time. Fixed metadata keeps the signed archive deterministic.
    for label,array in [(key,v),(key+'_norm',trace)]:
        with archive.open(zipfile.ZipInfo(label+'.npy'),'w') as f:
            np.save(f,array,allow_pickle=False)
    return v,trace


def study(key,i,rules,parent,source,archive,replay):
    scenario = b.SCENARIOS[i]
    transfers = [np.zeros(3)]+[payment(parent,key,i,r) for r in RULES]
    record = dict(scenario=list(scenario),initial=[w.tolist() for w in transfers],
                  bridge={},periods={},tails={})
    panels = {}
    for h in DATES:
        d = b.forcing(*scenario,h)
        window = record['periods'][str(h)] = {}
        for mode in CLOSURES:
            table = window[mode] = {}
            trajectories = []
            for j,name in enumerate(RULES):
                rows = table[name] = []
                prefix = f'{key}_{name}_{i}_{h}_{mode}_'
                for k,(tag,transfer) in enumerate(zip(SOURCES,transfers,strict=True)):
                    s = Problem(rules[name],transfer,mode)
                    v,trace = boundary(s,d,archive,prefix+tag,replay)
                    item,_,z = diagnostic(s,scenario,d,v,trace)
                    checks(item,mode)
                    if k==0:
                        reference = s,v
                    elif mode=='level':
                        item['annuity'] = witness(reference[0],s,reference[1],v,d)
                    elif h==DONOR_DATE and k==j+1:
                        original = b.title(key,bool(j))+str(i)+'_'+str(h)+'_'
                        record['bridge'][name] = projected(source,original,s,d,v)
                    rows.append(item)
                    trajectories.append(b.view(s,z)[:LIMIT['front']])
            if h==DATES[0]:
                panels[mode] = trajectories
            else:
                record['tails'][mode] = [peak(p-q) for p,q in zip(panels[mode],trajectories,strict=True)]
    check_reference(parent,key,i,record)
    return record


def compute(source,archive,parent,replay=False):
    require(digest(source/'paths.npz')==parent['archive_sha256'] and
            read(source/'audit.json')==parent,'Need complete section 144 archive')
    designs = {}
    stream = np.load(archive,allow_pickle=False) if replay else zipfile.ZipFile(archive,'x')
    with stream as paths,np.load(source/'paths.npz',allow_pickle=False) as saved:
        for key in b.KEYS:
            rules = {r:Rule(key,r) for r in RULES}
            item = designs[key] = dict(quality={r:s.quality for r,s in rules.items()},pairs=[])
            for i in range(len(b.SCENARIOS)):
                item['pairs'].append(study(key,i,rules,parent,saved,paths,replay))
            print(key,len(item['pairs']),'pairs',flush=True)
    return designs


def run(source,out):
    parent = input_data()
    out = private_directory(out)
    path = out/'paths.npz'
    record = dict(plan=PLAN,sha256_lf=fingerprints(FILES),source_paths=parent['archive_sha256'],
                  designs=compute(source,path,parent),paths=digest(path))
    return validate(finish(out,record,traces(record,parent)))


def verify(source,archive,v):
    require(read(archive/'audit.json')==v and digest(archive/'paths.npz')==v['paths'],'Private replay')
    for name,sha in v['local_sha256'].items():
        require(digest(archive/name)==sha,'Local table mismatch')
    rebuilt = compute(source,archive/'paths.npz',input_data(),replay=True)
    require(rebuilt==v['designs'],'Private path diagnostics differ')


if __name__=='__main__':
    cmd = argparse.ArgumentParser()
    for key in ['source','out','archive']:
        cmd.add_argument('--'+key,type=Path)
    cmd.add_argument('--publish',action='store_true')
    args = cmd.parse_args()
    if args.out:
        require(args.source and not args.archive,'Fresh output and original paths required')
        values = run(args.source,args.out)
        if args.publish:
            write_json(OUT,values)
    else:
        require(not args.publish and bool(args.archive)==bool(args.source),'Need both archives')
        values = validate(read(OUT))
        if args.archive:
            verify(args.source,args.archive,values)
    print('Verified paired settlement calculations')
