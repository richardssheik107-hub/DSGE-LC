"""Price and stock accounting on fixed common windows. No model selection or estimation."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import policy_calendar as pc, price_installments as third
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

pi = pc.pi
FILES = list(dict.fromkeys([*pc.FILES,*pc.OUT.values(),*third.separate().FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_price_report_20261223.json'
PLAN = dict(keys=pc.PLAN['cases'],dates=pc.PLAN['dates'],batches=['matched','second'],
            residual='Producer E22 divided by E[M]. Also compare log(F/Ep) with the '
                     'log difference after a one-equation correction, no re-solve.',
            limits=dict(exog=1.e-13,level=pi.PLAN['limit'],account=1.e-9),
            aggregation='Changes and basis divided by their common log mean. '
                        'Common denominator for each covariance decomposition. '
                        'Within-history centering. No causal shares.')
COLS = dict(production=['labor','constant','processing','procurement','current_output','next_output',
                        'off_schedule','rush','mismatch','error'],
            basis=['loss','discount','storage','rush','future_rush','inventory','expected_inventory','error'],
            stock=['free','own','client'])
COEFS = dict(pq='production',ps='stock',qs='stock',now='basis',future='basis')


def check_inputs(m,data,tape):
    """Independently regenerate every exogenous coordinate from the complete sign histories."""
    order = list(np.ndindex(tape.shape))
    require([(r['path'],r['t']) for r in data]==order,'Sequence')
    states = np.array([json.loads(r['state']) for r in data]).reshape(*tape.shape,m.ns)
    require(np.isfinite(states).all(),'Missing coordinates')
    signs = m.eps[tape]
    err = pc.known(states,m,signs)
    predicted = np.zeros((len(tape),3))
    for j in range(tape.shape[1]):
        predicted = (predicted*m.p.shock_persistence[1:]+signs[:,j,1:]*m.p.shock_scales[1:])
        err = max(err,float(abs(states[:,j,1:4]-predicted).max()))
    require(err<PLAN['limits']['exog'],'Innovations')
    return err


def sd(x):
    return float(np.linalg.norm(pc.dj.centered(x)))


def contribution(y,x,parts):
    # A second calculation: use the unnormalized, within-path covariance numerators.
    dx = x-x.mean(axis=1,keepdims=True)
    dy = y-y.mean(axis=1,keepdims=True)
    den = np.sqrt((dx**2).sum()*(dy**2).sum())
    require(np.isfinite(den) and den>0.,'Dispersion')
    c = {k:float((z*dx).sum()/den) for k,z in parts.items()}
    close(float(abs(y-sum(parts.values())).max()),0.,1.e-11)
    close(sum(c.values()),float((dy*dx).sum()/den),1.e-10)
    return c


def log_mean_inv(a,b):
    rel = (a-b)/b
    return np.divide(np.log1p(rel),a-b,out=1./b,where=(rel!=0.))


def account(obs,terms,e22,dates):
    lo,hi = dates
    P,Q,S,F,G = [obs[k] for k in ['spot','q','physical','forward','forecast']]
    i = np.s_[:,lo:hi]
    j = np.s_[:,lo-1:hi-1]
    def growth(y):
        return np.log(y[i]/y[j])
    def pieces(cols,y):
        scale = log_mean_inv(y[i],y[j])
        return {k:scale*(a[i]-a[j]) for k,a in cols.items()}
    p,q,s = map(growth,(P,Q,S))
    future = np.log(P[:,lo+1:hi+1]/P[i])
    b = np.log(F[i]/P[i])
    scale = log_mean_inv(F[i],P[i])
    cost = pieces(terms['production'],P)
    carry = {k:scale*a[i] for k,a in terms['basis'].items()}
    bins = pieces(terms['stock'],S)
    g = np.log(G[i]/P[i])
    h = np.log(F[i]/G[i])
    dr = dict(expectation=g,premium=h)
    # discount = (1-bond) P / bond. Producer futures FOC is E[M(P'-F)].
    bond = P[i]/(P[i]+terms['basis']['discount'][i])
    require(bond.min()>0.,'Bond price')
    step = e22[i]/bond
    correction = np.log1p(step/F[i])
    close(float(abs(h+correction-np.log((F[i]+step)/G[i])).max()),0.,1.e-14)
    sd_h,sd_b = sd(h),sd(b)
    require(sd_h>0. and sd_b>0.,'Dispersion')
    v = dict(pq=contribution(p,q,cost),ps=contribution(s,p,bins),qs=contribution(s,q,bins),
             now=contribution(b,p,carry),future=contribution(b,future,carry),
             today=contribution(b,p,dr),next=contribution(b,future,dr))
    v['risk'] = dict(sd_premium=sd_h,sd_basis=sd_b,sd_expectation=sd(g),sd_error=sd(correction),
                     min_abs=float(abs(F[i]-G[i]).min()),max_abs=float(abs(F[i]-G[i]).max()),
                     e22=float(abs(e22[i]).max()),max_step=float(abs(step).max()),
                     unresolved=int((abs(F[i]-G[i])<=abs(step)).sum()))
    v['output'] = dict(sd_spot=sd(p),sd_q=sd(q),sd_s=sd(s),
                       sd_free=sd(bins['free']),sd_reserved=sd(bins['own']+bins['client']))
    return v

def restore(data,ledger,shape):
    want = list(np.ndindex(shape))
    require([(int(z['path']),int(z['t'])) for z in ledger]==want,'Accounting order')
    def field(table,k):
        a = np.array([float(r[k]) for r in table]).reshape(shape)
        require(np.isfinite(a).all(),k)
        return a
    obs = {k:field(data,k) for k in ['spot','q','physical','forward','forecast','premium',
                                    'inv','client','earmarked']}
    require(min(obs[k].min() for k in obs if k!='premium')>0.,'Log levels')
    parts = {name:{k:field(ledger,name+'_'+k) for k in keys} for name,keys in COLS.items()}
    risk = field(ledger,'risk')
    close(abs(risk-obs['premium']).max(),0.,1.e-12)
    close(abs(obs['forecast']-obs['forward']-risk).max(),0.,1.e-12)
    for a,b in [('inv','free'),('client','client'),('earmarked','own')]:
        close(abs(obs[a]-parts['stock'][b]).max(),0.,1.e-12)
    for name,y in [('production',obs['spot']),('basis',obs['forward']-obs['spot']),
                   ('stock',obs['physical'])]:
        close(abs(sum(parts[name].values())-y).max(),0.,1.e-12)
    e22 = np.array([json.loads(row['raw'])['E22.futures_I'] for row in data]).reshape(shape)
    return obs,parts,e22


def collect(root,ledger,group,key,calendar):
    driver = pc.MODULE[group].driver()
    folder = root/pc.FOLDER[group][1]/key
    rec,series = driver.archive(folder)
    source = ledger/group/key
    raw = (third.separate() if group=='t' else pi).validate(read(source/'audit.json'))
    require(raw['key']==key and raw['group']==group and
            rec['policy']==raw['policy']==calendar['policy'] and
            rec['accepted']==calendar['accepted']==raw['accepted'] and
            calendar['archive']==raw['archive']==digest(folder/'audit.json'),'Frozen chain')
    item = dict(policy=rec['policy'],archive=raw['archive'],accepted=raw['accepted'],
                accounting=digest(source/'audit.json'),local=raw['local_sha256'],results={})
    if not rec['accepted']:
        return item
    table = rows(source/'terms.csv',raw['local_sha256']['terms.csv'])
    require(len(table)==sum(r['rows'] for r in raw['cases'].values()),'Ledger coverage')
    model = pc.instance(group,key)
    for tag,tape in driver.tapes():
        facts = sorted(series[tag],key=lambda z:(z['path'],z['t']))
        err = check_inputs(model,facts,tape)
        if tag=='impact':
            item['impact'] = err
            continue
        ledger_rows = [r for r in table if r['batch']==tag]
        obs,parts,e22 = restore(facts,ledger_rows,tape.shape)
        old = raw['cases'][tag]
        close(max(abs(old['risk_min']-obs['premium'].min()),abs(old['risk_max']-obs['premium'].max())),
              0.,1.e-12)
        # Original unequal windows are kept separate. Recheck the old decomposition as well.
        old_terms = {n:{k:z.ravel() for k,z in u.items()} for n,u in parts.items()}
        ver = pi.summarize(len(tape),obs,old_terms,np.array([float(a['risk']) for a in ledger_rows]))
        for metric in ['price','stock_p','stock_q','basis','expectation']:
            require(ver[metric]==old[metric],'Prior accounting')
        periods = {k:account(obs,parts,e22,scope) for k,scope in PLAN['dates'].items()}
        item['results'][tag] = dict(inputs=err,peak=old['peak'],periods=periods,
                                    previous={k:old[k]['correlation'] for k in
                                              ['price','stock_p','stock_q','basis']})
    return item


def check_month(block,obs,n):
    for key,kind in COEFS.items():
        require(list(block[key])==COLS[kind],'Components')
        close(sum(block[key].values()),obs['cor'][key],PLAN['limits']['account'])
    for name,k in zip(['sd_spot','sd_q','sd_s'],range(3)):
        close(block['output'][name],obs['sd'][k],1.e-12)
    r = block['risk']
    close(r['sd_basis'],obs['sd'][3],1.e-12)
    require(0.<r['sd_premium'] and 0.<=r['min_abs']<=r['max_abs'] and
            0.<=r['sd_error'] and 0<=r['unresolved']<=n and
            max(r['e22'],r['max_step'])<=PLAN['limits']['level'],'Price units')
    require(abs(r['sd_expectation']-r['sd_basis'])<=r['sd_premium']+1.e-12,'Triangle')
    for leg,key in [('today','now'),('next','future')]:
        close(sum(block[leg].values()),obs['cor'][key],PLAN['limits']['account'])
        require(abs(block[leg]['premium'])*r['sd_basis']<=r['sd_premium']+1.e-12,'Cauchy')


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['groups'])==list(pc.MODULE),'Design')
    for group,table in v['groups'].items():
        ref = pc.validate(read(pc.OUT[group]))['cases']
        require(list(table)==list(ref),'All policies')
        for key,x in table.items():
            old = ref[key]
            require(all(x[k]==old[k] for k in ['accepted','policy','archive']) and
                    list(x['results'])==(PLAN['batches'] if x['accepted'] else []),'Cohort')
            if not x['accepted']:
                continue
            require(0.<=x['impact']<PLAN['limits']['exog'],'Initial news')
            for tag,z in x['results'].items():
                require(0.<=z['inputs']<PLAN['limits']['exog'] and
                        0.<=z['peak']<=PLAN['limits']['level'] and
                        list(z['periods'])==list(PLAN['dates']),'Exact checks')
                for label,block in z['periods'].items():
                    u = old['batches'][tag]['results']['periods'][label]
                    n = u['nonlinear']['n']
                    require((u['flips']-abs(u['nonlinear']['count']-u['linear']['count']))%2==0,
                            'Paired switches')
                    lo,hi = PLAN['dates'][label]
                    check_month(block,u['nonlinear'],n*(hi-lo))
    return v


def run(root,ledger,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),groups={})
    log = []
    for g in PLAN['keys']:
        group = v['groups'][g] = {}
        ref = pc.validate(read(pc.OUT[g]))['cases']
        for key,x in ref.items():
            r = group[key] = collect(root,ledger,g,key,x)
            print(g,key,r['accepted'],flush=True)
            for tag,z in r['results'].items():
                for period,block in z['periods'].items():
                    log.append(dict(group=g,key=key,tag=tag,period=period,
                               **{k+'_'+name:a for k,t in block.items() for name,a in t.items()}))
    return finish(out,validate(v),{'common.csv':log} if log else {})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for a in ('root','ledger','out'):
        p.add_argument('--'+a,type=Path)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    if args.root is None:
        require(not args.publish and args.out is None and args.ledger is None,'Arguments')
        validate(read(OUT))
    else:
        record = run(args.root,args.ledger,args.out)
        if args.publish:
            write_json(OUT,record)
