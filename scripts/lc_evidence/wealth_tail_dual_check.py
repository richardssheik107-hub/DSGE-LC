"""Independent control and support checks for the two-center evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import wealth_tail_dual as dual
from .record import VERIFY,check_hashes,close,digest,fingerprints,read,require,write_json

blend = dual.blend
review = blend.review
OUT = VERIFY/'lc_evidence_wealth_tail_dual_20261223.json'
FILES = [*dual.FILES,review.OUT,Path(__file__).resolve()]
PLAN = dict(dual=dual.PLAN,inherited=['impact','matched','second','fresh','turn'],
            probe_ids=[['matched',4,68],['reverse68',0,68],['random60',0,95]],
            threshold=1.e-8,tolerance=1.e-11,
            note='Check inactive support on every earlier current/child state, and on every '
                 'two-step pricing probe. Active trajectories require a fresh simulation.')


def distance(rule,x):
    a,b = rule.policies
    return (a.base[12]-x[:,12])/(a.base[12]-b.base[12])


def inherited(m,rule,records):
    # Prove identical prior policy calls by checking all reached arguments,
    # not just the realized histories. Includes the t+2 direct branches.
    results = {}
    f = rule.policies[0]
    for tag in PLAN['inherited']:
        records0 = records[tag]
        x = np.array([json.loads(row['state']) for row in records0])
        max_t = max(z['t'] for z in records0)
        times = set([0,34,68,max_t]) if tag!='impact' else set()
        before = [i for i,z in enumerate(records0) if z['path']==0 and z['t'] in times]
        u,v = [-np.inf,-np.inf]
        children = []
        for i in range(0,len(x),128):
            s = x[i:i+128]
            choices = f(s)
            ref = records0[i:i+len(s)]
            for key in ('spot','q','physical','forward'):
                close(max(abs(choices[key]-[z[key] for z in ref])),0.,1.e-12)
            y = m.successors(s,choices)
            flat = y.reshape(-1,m.ns)
            u = max(u,float(distance(rule,flat).max()))
            children.extend(y[j-i] for j in before if i<=j<i+len(s))
        if children:
            y = np.vstack(children)
            z = m.successors(y,f(y)).reshape(-1,m.ns)
            v = float(distance(rule,z).max())
        peak = max(float(distance(rule,x).max()),u,v)
        require(len(children)==len(times) and peak<=blend.PLAN['interval'][0],'Active history')
        results[tag] = dict(states=len(x),branches=16*len(x),grandchildren=256*len(times),max_s=peak)
    return results


def probe(m,rule,samples):
    checks = []
    ids = list(PLAN['probe_ids'])
    # Include the first two-chart evaluation on constant sign four.
    seq = [z for z in samples['matched'] if z['path']==4]
    u = distance(rule,np.array([json.loads(z['state']) for z in seq]))
    a,b = blend.PLAN['interval']
    select = next(z for z,w in zip(seq,u) if a<w<b)
    ids.append(['matched',4,select['t']])
    for tag,path,t in ids:
        row = next(z for z in samples[tag] if z['path']==path and z['t']==t)
        x = np.array(json.loads(row['state']))
        z = rule(x[None])
        close(z['spot'][0],row['spot'],1.e-12)
        y = m.successors(x[None],z)[0,6]
        for point in (x,y):
            value = review.cross.control_vector(m,rule(point[None]),0)
            checks.append(float(max(abs(value-blend.directional(rule,point)))))
    return dict(count=len(checks),peak=max(checks),first_overlap=select['t'])


def zones(rows,s):
    a,b = blend.PLAN['interval']
    info = {}
    for label,chosen in [('primary',s<=a),('overlap',(s>a)&(s<b)),('second',s>=b)]:
        part = [r for r,on in zip(rows,chosen) if on]
        if not part:
            info[label] = dict(count=0,failed=0)
            continue
        summary = review.tally(part)
        worst = max(part,key=lambda r:float(r['peak']))
        summary['worst'] = [worst['t'],worst['path']]
        raw = json.loads(worst['raw'])
        # Keep economic conditions separate from a redundant maximum.
        first = max((k for k in raw if k!='raw_reduced'),key=lambda k:abs(raw[k]))
        x = json.loads(worst['state'])
        summary['top'] = dict(condition=first,absolute=abs(raw[first]),
                              bonds=[*x[11:14],-sum(x[11:14])],exogenous_state=x[:4],
                              inventory=x[18],price=worst['spot'])
        summary['e35_failed'] = sum(max(abs(v) for k,v in json.loads(r['raw']).items()
                                         if k.startswith('E35.'))>PLAN['threshold'] for r in part)
        info[label] = summary
    return info


def analyze(root,old,center,folder,source):
    previous = review.validate(read(review.OUT))['cases']['split']
    m,rule,ids = dual.load(root,old,center)
    require(ids['primary']==previous['policy'] and ids['tables'][0]==previous['transformed'],
            'Different initial policy')
    r6,base = dual.runs.module('split').archive(source/'split')
    require(digest(source/'split'/'audit.json')==previous['session'],'Source path receipt')
    reuse = inherited(m,rule,base)
    del base
    rec,samples = dual.module().archive(folder)
    require(rec['ids']==ids and rec['name']=='split','Dual receipt')
    cases = {}
    for tag,tape in dual.tapes():
        rows = samples[tag]
        require(len(rows)==tape.size,'All paths')
        s = distance(rule,np.array([json.loads(z['state']) for z in rows]))
        a,b = blend.PLAN['interval']
        probe0 = rec['direct'] if tag=='matched' else rec['additional'][tag]
        cases[tag] = dict(summary=review.tally(rows),zones=zones(rows,s),
                          first69=review.tally([z for z in rows if z['t']<69]),
                          direct=probe0,overlap=int(np.sum((s>a)&(s<b))),low=int(np.sum(s>=b)),
                          lowest_bond=min(json.loads(z['state'])[12] for z in rows))
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),ids=ids,prior=reuse,
                         direct_controls=probe(m,rule,samples),cases=cases,
                         receipt=digest(folder/'audit.json'),local_sha256=rec['local_sha256']))


def validate(v):
    check_hashes(v,FILES)
    ref = review.validate(read(review.OUT))['cases']['split']
    require(v['plan']==PLAN and list(v['cases'])==[k for k,_ in dual.tapes()] and
            v['ids']['primary']==ref['policy'] and v['ids']['tables'][0]==ref['transformed'] and
            len(v['ids']['extra'])==64 and v['ids']['extra']!=v['ids']['primary'] and
            max(max(k.values()) for k in v['ids']['series'])<1.e-13,'Dual charts')
    require(v['direct_controls']['count']==8 and v['direct_controls']['peak']<PLAN['tolerance'],
            'Independent direct calculation')
    require(list(v['prior'])==PLAN['inherited'],'Previously tested groups')
    for tag,q in v['prior'].items():
        require(q['max_s']<=PLAN['dual']['blend']['interval'][0] and
                q['branches']==16*q['states'] and
                q['states']==ref['windows'][tag]['full']['count'] and
                q['grandchildren']==256*len(ref['windows'][tag].get('direct',[])),
                'Inactive support')
    for tag,tape in dual.tapes():
        rec = v['cases'][tag]
        require(0<rec['overlap'] and 0<=rec['low'] and rec['overlap']+rec['low']<=tape.size,
                'Center exposure')
        zones0 = rec['zones']
        require(set(zones0)=={'primary','overlap','second'} and
                zones0['overlap']['count']==rec['overlap'] and
                zones0['second']['count']==rec['low'] and
                sum(q['count'] for q in zones0.values())==tape.size and
                sum(q['failed'] for q in zones0.values())==rec['summary']['failed'] and
                all(0<=q.get('e35_failed',0)<=q['failed'] for q in zones0.values()),'Zones')
        require([z['t'] for z in rec['direct']]==PLAN['dual']['checks'] and
                all(z['branches']==256 and z['absolute']<=PLAN['threshold'] for z in rec['direct']),
                'Direct orders')
        for key,n in [('summary',tape.size),('first69',tape[:,:69].size)]:
            s = rec[key]
            good = (s['peak']<=PLAN['threshold'] and s['floor']>0 and
                    s['settlement']<=PLAN['dual']['settlement'])
            require(s['count']==n and good==(s['failed']==0)==(s['first'] is None) and
                    (not s['paths'])==good,'Decision count')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','old','center','folder','source'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = vars(cli.parse_args())
    publish = args.pop('publish')
    result = analyze(**args)
    if publish:
        write_json(OUT,result)
    else:
        require(result==read(OUT),'Different two-center verification')
