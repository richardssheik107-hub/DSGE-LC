"""#465. Fixed one- and two-quote responses against matched plant inventory and basis targets."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import live_joint_quotes as jq, live_month_bound as mb
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_joint_inventory_20261225.json'
require(digest(DOC,True)=='42f189ee2de62017878ecb5c4b51476f631c2ed308f5a0a9ef624371788a1e64',
        'Registered custody and market comparison')
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*mb.FILES,mb.OUT,*jq.FILES,jq.OUT,DOC,Path(__file__).resolve(),
                             ROOT/'tests/test_lc_live_joint_inventory.py']))
EPS = P['numerics']['margin']
SUBSETS = dict(pair=P['pair'],seven=list(range(7)))
STATES = ('excluded','feasible','undetermined')
TABLES = {'individual.csv':126,'proof.csv':96}
SAME = mb.same


def pin():
    require(digest(mb.OUT,True)==P['pins']['live_month_bound'] and
            digest(jq.DOC,True)==P['pins']['joint_protocol'] and
            P['methods']==jq.NEW,'Locked parent comparisons')
    mb.validate(read(mb.OUT))
    return jq.validate(read(jq.OUT))


def inputs(study,version):
    ref = pin()
    names,r,old,moves,_ = mb.data(study,version)
    _,_,_,_,levels,_ = mb.stock.load(study,version)
    # 14 monthly levels. Use the same month weights for SMM coverage and growth.
    _,left,center,right = levels[:,:14]
    keep = np.flatnonzero(left!=right)
    cal = (center-left)[keep]/(right-left)[keep]
    require(len(cal)==11 and cal.min()>=-1.e-11 and cal.max()<=1.+1.e-11,'Calendar chronology')
    cal = np.clip(cal,0.,1.)
    months = mb.stock.T[:12]
    ix = [mb.stock.LEVELS.index(t) for t in months]
    SAME(r[1]+moves@cal,center[ix]-center[np.array(ix)-1])
    fn = 'response.csv'
    items = rows(study/'实据校核_20261225'/('两约联合'+version)/fn,ref['local_sha256'][fn])
    box = [x for x in items if x['quote']=='spot_close' and x['leg']=='same' and x['month'] in months]
    db = {(z['method'],z['name'],z['month']):z for z in box}
    require(len(box)==len(db)==14*12*3 and len(items)==ref['total'][0],'One quote assignment per cell')
    forecasts,support = {},{}
    for kind in P['methods']:
        cells = [db[kind,n,t] for n in names for t in months]
        forecast = np.asarray([[float(z[k]) for k in ('quantity','stock','basis')] for z in cells])
        forecasts[kind] = forecast.reshape(14,12,3)
        require(np.isfinite(forecast).all() and all(float(z['ess'])>0. and float(z['fraction'])>0.
                for z in cells),'No screening on weight concentration')
        support[kind] = dict(outside=sum(float(z['nearest_squared'])>9. for z in cells),
                             small=sum(float(z['fraction'])<.01 for z in cells),
                             underflow=sum(int(z['underflow']) for z in cells))
    SAME(forecasts['kernel'],old)
    forecasts['pooled'] = np.concatenate(list(forecasts.values()))
    return names,r,moves,cal,forecasts,support


def vectors(forecast):
    y,u,b = forecast.transpose(2,0,1)
    d = np.stack([u,u,u,u,y,y,b])
    h = np.zeros_like(d)
    h[2:4] = -y
    return d,h


def problem(r,moves,cal,forecast,clock):
    """Use fixed denominators to preserve linearity of the loss in shared log levels."""
    d,h = vectors(forecast)
    l,q,e = mb.forms(r,d,h,moves)
    require(clock in P['clocks'],'Survey clock')
    start = cal if clock=='calendar' else np.zeros_like(cal)
    return dict(r=r,d=d,h=h,moves=moves,x=start,free=clock=='movable',
                l=l+e@start,q=q,e=e if clock=='movable' else np.zeros_like(e))


def optimum(data,w):
    # Both changing survey objectives add the same U prediction to their own benchmark.
    if data['free']:
        return ((w@data['d'][1])@data['moves']>0.).astype(float)
    return data['x']


def losses(data,w,alpha,x):
    """Re-evaluate all seven SSEs directly, with the same H on both coverage sides."""
    require(np.min(w)>=0. and abs(sum(w)-1.)<1.e-11 and 0.<alpha<=1.,'One response and scale')
    require(x.min()>=0. and x.max()<=1.,'Endpoint enclosure')
    if not data['free']:
        SAME(x,data['x'])
    r = data['r'].copy()
    r[[1,3]] += data['moves']@x
    old = r-alpha*(w@data['h'])
    new = old-alpha*(w@data['d'])
    gap = np.square(new).sum(1)-np.square(old).sum(1)
    base,here = [np.square(t).sum(1) for t in [data['r'],r]]
    require(min(base.min(),here.min())>0.,'Strictly positive baseline normalization')
    linear = data['l']+data['e']@x
    SAME(gap/base,alpha*(linear@w+alpha*((data['q']@w)@w)))
    return gap/base,gap/here


def individuals(names,r,moves,cal,forecasts):
    rec,counts = [],{}
    for method in P['methods']:
        for clock in P['clocks']:
            a = problem(r,moves,cal,forecasts[method],clock)
            wins = []
            for n,w in zip(names,np.eye(len(names)),strict=True):
                x = optimum(a,w)
                left,right = losses(a,w,1.,x)
                win = np.maximum(left,right)<-EPS
                wins.append(win)
                rec.append(dict(name=n,method=method,clock=clock,choice=json.dumps(x.tolist()),
                                fixed=json.dumps(left.tolist()),own=json.dumps(right.tolist())))
            wins = np.array(wins)
            for scope in P['scopes']:
                pick = [scope=='all' or k.endswith('_6_3') for k in names]
                group = wins[pick]
                counts['_'.join([method,clock,scope])] = (group.sum(0).tolist()+
                    [int(group[:,ids].all(1).sum()) for ids in SUBSETS.values()])
    return rec,counts



def certify(data,ids,flexible):
    """Only a checked strictly positive lower bound proves exclusion.

    An LP exit flag, a nonpositive bound or unsuccessful witness search cannot
    imply either joint feasibility or exclusion. The released cases all admit
    the stronger, direct finite inequalities, so no witness search is needed.
    """
    sharp,i,j,scales,_ = mb.lower_coefficients(data['l'],data['q'],data['e'],flexible)[2:]
    dual = mb.optimize(sharp,ids)
    mb.check_dual(dual,ids)
    # Reconstruct each weighted pair from dot products before taking the
    # endpoint minimum. Do not pick separate SMM dates for the two forecasts.
    den = np.square(data['r']).sum(1)
    w = dual/den
    d,h = data['d'],data['h']
    r = data['r'].copy()
    r[[1,3]] += data['moves']@data['x']
    linear = -np.einsum('k,kit,kt->i',w,d,r)
    quadratic = np.einsum('k,kit,kjt->ij',w,d+h,d+h)-np.einsum('k,kit,kjt->ij',w,h,h)
    direct = linear[i]+linear[j]+scales*quadratic[i,j]
    if data['free']:
        exposure = -(w[1]+w[3])*(d[1]@data['moves'])
        direct += np.minimum(0.,exposure[i]+exposure[j]).sum(1)
    SAME(direct,dual@sharp)
    margin = float(direct.min())
    return ('excluded' if margin>EPS else 'undetermined'),dual,margin,len(i)


def compute(study,version):
    names,r,moves,cal,forecasts,support = inputs(study,version)
    rec,counts = individuals(names,r,moves,cal,forecasts)
    scores,ledger = {},[]
    for pool,group in forecasts.items():
        for scope in P['scopes']:
            pick = [scope=='all' or n.endswith('_6_3') for n in names*(len(group)//len(names))]
            expected = (14 if scope=='all' else 4)*(3 if pool=='pooled' else 1)
            require(sum(pick)==expected,'All registered responses, no screening')
            for clock in P['clocks']:
                a = problem(r,moves,cal,group[pick],clock)
                for scale in P['scales']:
                    panel = '_'.join((pool,scope,clock,scale))
                    scores[panel] = {}
                    for key,ids in SUBSETS.items():
                        decision,p,lower,n = certify(a,ids,scale=='flexible')
                        scores[panel][key] = decision
                        ledger.append(dict(pool=pool,scope=scope,clock=clock,scale=scale,targets=key,
                                           state=decision,weights=json.dumps(p.tolist()),min_bound=lower,pairs=n))
    public = dict(sha256_lf=fingerprints(FILES),records=TABLES,support=support,individual=counts,
                  decisions=scores,totals={k:sum(r['state']==k for r in ledger) for k in STATES},
                  coefficients=sum(r['pairs'] for r in ledger))
    tables = dict(zip(TABLES,[rec,ledger],strict=True))
    require(all(len(tables[k])==TABLES[k] for k in TABLES),'All tables')
    return public,tables


def validate(c):
    pin()
    check_hashes(c,FILES)
    require(set(c)=={'sha256_lf','records','local_sha256','support','individual','decisions',
                     'totals','coefficients'} and c['records']==TABLES and set(c['local_sha256'])==set(TABLES)
            and all(len(x)==64 and set(x)<=set('0123456789abcdef') for x in c['local_sha256'].values()),
            'Only aggregate outcomes and fingerprints')
    require(list(c['support'])==P['methods'],'Three conditioning methods')
    for row in c['support'].values():
        require(set(row)=={'outside','small','underflow'} and all(type(x) is int and x>=0 for x in row.values())
                and max(row['small'],row['outside'])<=168,'Distance and concentration counters')
    require(list(c['individual'])==['_'.join((p,t,s)) for p in P['methods'] for t in P['clocks']
                                   for s in P['scopes']],'All unmixed counts')
    for panel,row in c['individual'].items():
        require(len(row)==9 and all(type(x) is int and 0<=x<=(4 if panel.endswith('_dynamic') else 14)
                for x in row) and row[7]<=min(row[1],row[6]) and row[8]<=min(row[:8]),'Nested pure gains')
        if panel.endswith('_all'):
            part = c['individual'][panel[:-3]+'dynamic']
            require(all(0<=a-b<=10 for a,b in zip(row,part,strict=True)),'Subset of continuations')
    cases = c['decisions']
    require(list(cases)==['_'.join((p,s,t,a)) for p in P['pools'] for s in P['scopes']
                          for t in P['clocks'] for a in P['scales']],'Complete prespecified comparisons')
    total = dict.fromkeys(STATES,0)
    n = 0
    for key,row in cases.items():
        require(list(row)==list(SUBSETS) and all(x in ('excluded','undetermined') for x in row.values()),
                'Direct separation or no decision')
        p,s,t,a = key.split('_')
        count = (14 if s=='all' else 4)*(3 if p=='pooled' else 1)
        n += count*(count+1)*(2 if a=='flexible' else 1)
        for target,value in row.items():
            total[value] += 1
            if value=='excluded':
                choices = P['methods'] if p=='pooled' else [p]
                for k in choices:
                    result = c['individual']['_'.join((k,t,s))]
                    require(result[7 if target=='pair' else 8]==0,'No conflicting pure witness')
    require(c['totals']==total and sum(total.values())==96 and c['coefficients']==n,'Counts of finite inequalities')
    return c


def run(study,version,dest):
    require(not dest.resolve().is_relative_to(ROOT),'Private detailed results only')
    public,tables = compute(study,version)
    return validate(finish(private_directory(dest),public,tables))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    report = run(args.study,args.version,args.dest)
    if args.public:
        write_json(OUT,report)
    elif OUT.exists():
        require(read(OUT)==report,'Independent run matches published summary')
    print(args.version,report['totals'],report['coefficients'])
