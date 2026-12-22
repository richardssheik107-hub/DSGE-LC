"""Independent scalar-ray control check and signed R6 path summaries."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import dispatch_joint as dj, operating_crosscheck as cross, wealth_tail_runs as runs
from .record import (VERIFY, check_hashes, close, digest, fingerprints, read,
                     require, write_json)

OUT = VERIFY/'lc_evidence_wealth_tail_20261223.json'
FILES = list(dict.fromkeys([*runs.FILES,*cross.FILES,*dj.FILES,dj.OUT,Path(__file__).resolve()]))
PLAN = dict(runs=runs.PLAN,probe_indices=[0,28,42,56,68],
            probes=[['constant',4,68],['constant',11,68],['turn',4,34],['fresh',0,119]],
            future=6,agreement=1.e-11,window=69,threshold=1.e-8,
            note='Old-state probes are development diagnostics only. Full histories '
                 'start from the original anchor. New and prior tapes are reported separately.')


def reduce_ray(a):
    """No denominator or matrix assembly routines of the proposed rule."""
    require(a.shape==(22,7,7),'T6 ray')
    d = np.ones(1)
    for j in (8,9,10):
        c = a[j,0].copy()
        c[0] += 1
        require(sum(c)>0,'Consumption')
        d = np.convolve(d,c)
    power = d.copy()
    result = a[:,0].sum(1)
    for k in (2,4,6):
        for i in range(22):
            extent = (7 if i<20 else 6)-k
            result[i] += np.convolve(power,a[i,k])[:extent].sum()/power.sum()
        power = np.convolve(power,np.convolve(d,d))
    return result


def oracle(m,x):
    z = cross.base_coords(m,x)
    init = z[11:13].copy()
    for it in range(4):
        a = reduce_ray(cross.ray(m,z))
        y = m.positive_anchor*(1+a[:20])
        if it<3:
            z[11:13] = init+(x[14:16]-m.base[14:16])*(y[4]-x[16])/m.widths[12:14]
    h = m.base[14:16]+a[20:]
    return np.r_[y,h,-h.sum()]


def point_check(m,rule,groups,oracle_fn=oracle):
    gaps = []
    for tag,i,t in PLAN['probes']:
        row = next(r for r in groups[tag] if r['t']==t and r['path']==i)
        x = np.array(json.loads(row['state']))
        a = rule(x[None])
        y = m.successors(x[None],a)[0,PLAN['future']]
        for point in (x,y):
            actual = cross.control_vector(m,rule(point[None]),0)
            gaps.append(float(max(abs(oracle_fn(m,point)-actual))))
        close(float(a['q'][0]),row['q'],1.e-12)
    require(max(gaps)<PLAN['agreement'],'Control ray')
    return max(gaps)


def tally(rows):
    require(all(not z['error'] for z in rows),'Domain stop requires separate review')
    bad = [z for z in rows if z['valid']!='True']
    return dict(count=len(rows),failed=len(bad),paths=sorted({z['path'] for z in bad}),
                first=min((z['t'] for z in bad),default=None),
                peak=max(float(z['peak']) for z in rows),floor=min(float(z['floor']) for z in rows),
                settlement=max(float(z['settlement']) for z in rows))


def windows(record,groups,plan):
    target = {}
    for tag,tape in runs.tapes():
        data = groups[tag]
        require(len(data)==tape.size,'Incomplete history')
        selected = [z for z in data if z['t']<plan['window']]
        target[tag] = dict(full=tally(data),first69=tally(selected))
        if tag=='impact':
            continue
        times = sorted(set([*plan['runs']['checks'],tape.shape[1]-1]))
        probe = record['direct'] if tag=='matched' else record['additional'][tag]
        require([q['t'] for q in probe]==times and all(q['branches']==256 for q in probe),
                'Direct branches')
        target[tag]['direct'] = probe
    return target


def measures(name,groups,prior):
    output = {}
    for tag in ('matched','second'):
        new = runs.dp.oi.measured(groups[tag],runs.PLAN['base'][tag])
        orig = prior['cases'][name]['groups'][tag]['score']
        def pick(x):
            return np.array([x['route']['pq'],x['route']['lag'],x['stock']['ps'],
                             x['chain']['now'],x['chain']['future']])
        old = pick(orig)
        output[tag] = dict(r6=pick(new).tolist(),max_delta=float(max(abs(pick(new)-old))))
    return output


def compare(name,root,old,folder,prior):
    mod = runs.module(name)
    record,groups = mod.archive(folder/name)
    m,path,sha = mod.frozen(name,root/'政策',old)
    rule = runs.wt.Rule(m)
    require(name==record['name'] and sha==record['policy']==prior['cases'][name]['policy'] and
            runs.table_signature(rule.tables)==record['transformed'] and rule.meta==record['series'],
            'Frozen rule')
    old_info,past = runs.dr.driver(name).archive(root/'压力'/name)
    require(sha==old_info['policy'],'Old state source')
    probes = []
    evaluate = mod.au.replay().au.audit
    for t in PLAN['probe_indices']:
        x = np.array([json.loads(z['state']) for z in past['matched'] if z['t']==t])
        require(len(x)==16,'Stress probe')
        probes.append(float(max(z['peak'] for z in evaluate(m,x,rule))))
    require(digest(path)==sha,'Changed policy')
    return dict(policy=sha,session=digest(folder/name/'audit.json'),
                local_sha256=record['local_sha256'],series=rule.meta,transformed=record['transformed'],
                old_states=probes,control_gap=point_check(m,rule,groups),
                windows=windows(record,groups,PLAN),moments=measures(name,groups,prior))


def check_windows(summary,plan):
    require(list(summary)==[k for k,_ in runs.tapes()],'Groups')
    for tag,tape in runs.tapes():
        for key,expected in [('full',tape.size),('first69',tape[:,:plan['window']].size)]:
            s = summary[tag][key]
            require(s['count']==expected and len(s['paths'])<=s['failed']<=expected and
                    (not s['paths'])==(s['failed']==0)==(s['first'] is None),'Failures')
            ok = (s['peak']<=plan['threshold'] and s['floor']>0 and
                  s['settlement']<=plan['runs']['settlement'])
            require(ok==(s['failed']==0),'Declared result')
        if tag!='impact':
            times = sorted(set([*plan['runs']['checks'],tape.shape[1]-1]))
            probe = summary[tag]['direct']
            require([q['t'] for q in probe]==times and all(q['branches']==256 and
                    0<=q['absolute']<=plan['threshold'] for q in probe),'Two-step probe')


def validate(v):
    check_hashes(v,FILES)
    prior = dj.validate(read(dj.OUT))
    require(v['plan']==PLAN and list(v['cases'])==runs.PLAN['names'],'Scope')
    for name,case in v['cases'].items():
        require(case['policy']==prior['cases'][name]['policy'] and len(case['transformed'])==64 and
                max(case['series'].values())<1.e-13 and case['control_gap']<PLAN['agreement'],
                'Series or controls')
        check_windows(case['windows'],PLAN)
        for tag,x in case['moments'].items():
            orig = prior['cases'][name]['groups'][tag]['score']
            known = [orig['route']['pq'],orig['route']['lag'],orig['stock']['ps'],
                     orig['chain']['now'],orig['chain']['future']]
            close(max(abs(np.array(x['r6'])-known)),x['max_delta'],1.e-12)
    return v


def gather(root,old,folder):
    prior = dj.validate(read(dj.OUT))
    cases = {name:compare(name,root,old,folder,prior) for name in runs.PLAN['names']}
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','old','folder'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    result = gather(a.root,a.old,a.folder)
    if a.publish:
        write_json(OUT,result)
    else:
        require(result==read(OUT),'Different R6 aggregation')
