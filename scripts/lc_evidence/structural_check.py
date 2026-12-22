"""Re-read the private frozen histories; publish only cross-window summaries."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import transmission_paths as tp, marginal_timing as mt
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

mr,dj,pa,qa,qr = tp.mr,tp.mr.dj,tp.pa,tp.qa,tp.qr
FILES = list(dict.fromkeys([*mr.FILES,*pa.FILES,*qr.FILES,*mt.FILES,mt.OUT,mr.OUT,Path(__file__).resolve()]))
FOLDER = dict(p=['各线决策','各线冻结'],q=['分期政策','分期冻结'],r=['修订政策','修订冻结'])
MODULE = dict(p=pa,q=qa,r=qr)
SOURCE = dict(p=pa.pj.FILES,q=qa.qp.FILES,r=qr.FILES)
OUT = {k:VERIFY/f'lc_evidence_structural_{k}_20261223.json' for k in MODULE}


def compare_tech(m,items,n):
    g = sorted(items,key=lambda r:(r['path'],r['t']))
    def mat(k):
        return np.array([z[k] for z in g]).reshape(n,69)[:,36:64]
    def growth(a):
        return np.diff(np.log(a),axis=1)
    p,q = growth(mat('spot')),growth(mat('q'))
    mi,sc = [mat('q_'+k) for k in ['mica','sc']]
    rel = growth(mi/sc)
    hours = growth(mat('a_mica')/mat('a_sc'))
    run = rel-hours
    def sigma(x):
        return float(np.linalg.norm(dj.centered(x)))
    def parts(x):
        den = sigma(x)*sigma(rel)
        return [float(dj.centered(x)@dj.centered(u)/den) for u in [hours,run]]
    weighted = sum(w*mat('a_'+k) for w,k in zip(m.shares,pa.pd.LABELS,strict=True))
    close(abs(weighted-mat('active')).max(),0.,1.e-12)
    return dict(rise=dj.cor(rel,p),output=dj.cor(rel,q),relative_sd=sigma(rel),
                hours_sd=sigma(hours),run_sd=sigma(run),terms_p=parts(p),terms_q=parts(q),
                total_hours=float(np.mean(weighted/mat('capacity'))))


def verify_states(m,items,tape,group):
    x = np.empty((*tape.shape,m.ns))
    for item in items:
        x[int(item['path']),int(item['t'])] = json.loads(item['state'])
    shock = m.eps[tape]
    m0 = np.zeros(tape.shape)
    w = getattr(m,'now',1.)
    s = getattr(m,'later',0.)
    previous = np.zeros(len(tape))
    announced = np.zeros(len(tape))
    for i in range(tape.shape[1]):
        z = shock[:,i,0]*m.risk_scale
        old = previous*m.p.shock_persistence[0]+s*announced
        if group!='p':
            close(max(abs(x[:,i,21]-old)),0.,1.e-13)
        previous = old+w*z
        announced = z
        m0[:,i] = previous
    gap = abs(m0-x[:,:,0]).max()
    require(gap<1.e-13,'Incorrect known and surprise components')
    if group=='p':
        for k,j in enumerate(pa.pd.LABELS):
            a = np.empty(tape.shape)
            for item in items:
                a[int(item['path']),int(item['t'])] = item['a_'+j]
            close(max(abs(x[:,0,20+k]-m.A)),0.,1.e-12)
            if tape.shape[1]>1:
                close(abs(x[:,1:,20+k]-a[:,:-1]).max(),0.,1.e-12)
    return float(gap)


def collect(group,key,root,market,surveys):
    choice = MODULE[group]
    driver = choice.driver()
    a,b = FOLDER[group]
    rec,series = driver.archive(root/b/key)
    path = root/a/key/'order6.npz'
    details = read(path.with_suffix('.json'))
    check_hashes(details,SOURCE[group])
    require(details['order']==6 and details['case']==choice.PLAN['designs'][key]
            and details['policy_sha256']==digest(path)==rec['policy'] and rec['name']==key,'Policy')
    if group=='p':
        m = pa.pd.Plants(key)
    elif group=='q':
        m = qa.qp.Queued(details['case'])
    else:
        m = qr.isolated().Queued(details['case'])
    out = dict(policy=rec['policy'],accepted=rec['accepted'],archive=digest(root/b/key/'audit.json'),
               metadata=digest(path.with_suffix('.json')),local_sha256=rec['local_sha256'],groups={},
               direct=rec['direct'])
    log = []
    for tag,tape in driver.tapes():
        item = rec['groups'][tag]
        result = out['groups'][tag] = {k:v for k,v in item.items() if k not in ('descriptive','first')}
        if item['passed']!=tape.size:
            continue
        data = series[tag]
        result['state_error'] = verify_states(m,data,tape,group)
        if tag=='impact':
            result['score'] = dj.impact(data,m)
            continue
        stats,records = dj.moments(data,len(tape),m,market,surveys)
        if group=='p':
            stats['relative'] = compare_tech(m,data,len(tape))
        else:
            stats['relative'] = mr.shares(m,data,len(tape))
        # The rest of the sector comparisons use the fixed survey panel, never a fitted level.
        if group!='p':
            rule = details['case']
            i = mt.PLAN['spec'].index({k:v for k,v in rule.items() if k!='name'})
            name = rule['name']
            result['tangent'] = [name,i]
        result['score'] = stats
        log.extend(dict(case=key,group=tag,**r) for r in records)
    return out,log


def validate(v):
    check_hashes(v,FILES)
    group = v['kind']
    choice = MODULE[group]
    require(v['plan']==choice.PLAN and list(v['cases'])==list(v['plan']['designs']) and
            v['estimated'] is False and v['market']==dj.validate(read(dj.OUT))['market'],'Provenance')
    driver = choice.driver()
    require(len(set(item['policy'] for item in v['cases'].values()))==len(v['cases']),'Reused policy')
    for k,item in v['cases'].items():
        require(driver.passed(item)==item['accepted'],'Acceptance')
        for tag,tape in driver.tapes():
            z = item['groups'][tag]
            require(z['attempted']+z['after_stop']==tape.size==z['requested'] and
                    z['attempted']==z['passed']+z['failed_rows'] and
                    ('score' in z)==(z['passed']==tape.size),'Complete windows only')
            if 'score' not in z:
                continue
            require(z['peak']<=choice.PLAN['limit'] and z['settlement']<=choice.PLAN['settlement']
                    and z['minimum_slack']>0 and z['state_error']<1.e-13,'Policy checks')
            s = z['score']
            if tag=='impact':
                for d in s.values():
                    close(d['due'],0.)
                    close(d['q'],sum(d['q_'+j] for j in pa.pd.LABELS))
                continue
            if group!='p':
                name,i = z['tangent']
                require(name==choice.PLAN['designs'][k]['name'] and
                        dict(mt.PLAN['spec'][i],name=name)==choice.PLAN['designs'][k],'Regime')
            close(sum(s['jobs'].values()),1.)
            close(sum(s['inventory'].values()),s['stock']['inventory_output'])
            close(sum(s['relative']['terms_p']),s['relative']['rise'],1.e-10)
            close(sum(s['relative']['terms_q']),s['relative']['output'],1.e-10)
            require(s['cash']['gap']<=1.e-12 and s['cash']['count']==len(tape)*67,'Settlement')
    return v


def run(kind,base,e,d,root,out):
    private_directory(out)
    market = dj.targets(base,e,d)
    require(market==dj.validate(read(dj.OUT))['market'],'Changed inputs')
    surveys = dj.observations(base,e,market)
    v = dict(kind=kind,plan=MODULE[kind].PLAN,market=market,cases={},estimated=False,
             sha256_lf=fingerprints(FILES))
    data = []
    for key in v['plan']['designs']:
        v['cases'][key],logs = collect(kind,key,root,market,surveys)
        data.extend(logs)
        print(kind,key,v['cases'][key]['accepted'],flush=True)
    return finish(out,validate(v),{'contracts.csv':data} if data else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--kind',choices=MODULE,required=True)
    for key in ('base','e','d','root','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.kind,args.base,args.e,args.d,args.root,args.out)
    if args.publish:
        write_json(OUT[args.kind],v)
