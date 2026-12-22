"""Independent chart checks and finite-horizon support accounting, without refitting."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import wealth_atlas_runs as ex, wealth_atlas_parts as parts
from .record import (VERIFY,check_hashes,close,digest,fingerprints,read,require,write_json)

atlas = ex.atlas
prior = atlas.blend.review
OUT = VERIFY/'lc_evidence_wealth_atlas_20261223.json'
FILES = [*ex.FILES,Path(parts.__file__).resolve(),Path(__file__).resolve()]
PLAN = dict(design=ex.PLAN,windows=[69,96,120],tolerance=1.e-11,
            inherited=['impact','matched','second','fresh'],
            reference_probes=[[4,42],[4,68],[11,68],[4,95],[11,95]],
            reference_child=6,threshold=ex.PLAN['limit'],settlement=ex.PLAN['settlement'],
            note='Intervals are prefixes of each tape, never selected by outcome. '
                 'Check every transition and one-step support. Probe SDF at worst rows '
                 'after evaluation for attribution only. No corrections or state changes.')


def directional(rule,x):
    """Scalar direct ray, vector projection rebuilt from the actual three debt centers."""
    p,b,s = rule.policies
    ref = p.m
    c = ref.c0.consumption[:3]
    dr = (b.base[11:14]-s.base[11:14])/(2*c)
    v = ((x[11:14]-p.base[11:14])/c)@dr/(dr@dr)
    t = min(1.,max(0.,(abs(v)-.25)*2))
    share = 10*t**3*(1-t)**2+5*t**4*(1-t)+t**5
    price = x[16]
    for _ in range(4):
        controls = np.zeros(23)
        for chart,w in [(ref,1-share),((b if v>=0 else s).m,share)]:
            if w==0:
                continue
            z = prior.cross.base_coords(chart,x)
            z[11:13] += (x[14:16]-chart.base[14:16])*(price-x[16])/chart.widths[12:14]
            raw = prior.reduce_ray(prior.cross.ray(chart,z))
            h = chart.base[14:16]+raw[20:]
            controls += w*np.r_[chart.positive_anchor*(1+raw[:20]),h,-h.sum()]
        price = controls[4]
    return controls


def probes(m,rule,rows):
    selected = {(z['path'],z['t']):z for z in rows}
    gaps = []
    unavailable = []
    for i,t in PLAN['reference_probes']:
        if (i,t) not in selected:
            unavailable.append([i,t])
            continue
        x = np.array(json.loads(selected[i,t]['state']))
        child = m.successors(x[None],rule(x[None]))[0,PLAN['reference_child']]
        for point in (x,child):
            controls = prior.cross.control_vector(m,rule(point[None]),0)
            gaps.append(float(max(abs(directional(rule,point)-controls))))
    return dict(count=len(gaps),peak=max(gaps),unavailable=unavailable)


def score_zones(s):
    a,b = PLAN['design']['atlas']['span']
    return np.sign(s)*np.where(abs(s)<=a,0,np.where(abs(s)<b,1,2))


def trace(m,rule,rows,tape,prior_only=False):
    """Check every attempted state. A domain error stops just that history."""
    n,T = tape.shape
    order = sorted(rows,key=lambda z:(z['path'],z['t']))
    x = np.array([json.loads(z['state']) for z in order])
    who = np.array([z['path'] for z in order])
    at = np.array([z['t'] for z in order])
    domain = np.array([bool(z['error']) for z in order])
    first = at==0
    require(np.array_equal(who[first],np.arange(n)) and len(rows)<=n*T and
            all(int(z['sign'])==tape[i,t] for z,i,t in zip(order,who,at,strict=True)),
            'Independent starts and shocks')
    last = np.r_[np.diff(who)!=0,True]
    require(np.array_equal(last,(at==T-1)|domain),'Stopped histories')
    initial = np.tile(m.base,(n,1))
    initial[:,:4] += m.eps[tape[:,0]]*np.array(m.p.shock_scales)
    gap = float(np.max(abs(initial-x[first])))
    s = atlas.scores(m,x)
    y = []
    steps = 0
    f = rule.policies[0] if prior_only else rule
    for start in range(0,len(x),48):
        sample = x[start:start+48]
        rec = order[start:start+len(sample)]
        z = f(sample)
        for k in ('q','spot','forward','physical','planned','c','j'):
            gap = max(gap,float(max(abs(z[k]-[float(a[k]) for a in rec]))))
        children = m.successors(sample,z)
        y.append(atlas.scores(m,children.reshape(-1,m.ns)).reshape(len(sample),16))
        k = np.arange(start,start+len(sample))
        alive = ~last[k]
        if np.any(alive):
            dest = k[alive]+1
            want = children[alive,tape[who[dest],at[dest]]]
            gap = max(gap,float(np.max(abs(want-x[dest]))))
            steps += len(dest)
    u = np.vstack(y)
    span = [float(min(s.min(),u.min())),float(max(s.max(),u.max()))]
    levels = score_zones(s)
    outcome = dict(states=len(x),remaining=n*T-len(x),transitions=steps,branches=16*len(x),
                   gap=gap,span=span,changes=int(np.sum((np.diff(levels)!=0)&~last[:-1])),
                   outer=int(np.sum(abs(levels)==2)),blend=int(np.sum(abs(levels)==1)),
                   visits=[int(np.sum(levels==v)) for v in (-2,-1,0,1,2)])
    peaks = np.array([float(z['peak']) if not z['error'] else np.nan for z in order])
    failed = np.array([z['valid']!='True' for z in order])
    outcome['failures'] = [int(np.sum((levels==j)&failed)) for j in range(-2,3)]
    outcome['maxima'] = [float(np.max(peaks[(levels==j)&~domain],initial=0.)) for j in range(-2,3)]
    if not prior_only:
        audited = [r for r in order if not r['error']]
        outcome['industry'] = parts.summarize(m,rule,x[~domain],audited,levels[~domain],
                                              score_zones(u[~domain]))
    if prior_only:
        require(not domain.any(),'Earlier domain')
        times = sorted(set([0,34,68,T-1])) if T>1 else []
        if times:
            start = x[times]
            a = m.successors(start,f(start)).reshape(-1,m.ns)
            b = m.successors(a,f(a)).reshape(-1,m.ns)
            v = atlas.scores(m,b)
            outcome['span'] = [min(span[0],float(v.min())),max(span[1],float(v.max()))]
        outcome['grandchildren'] = len(times)*256
        require(max(map(abs,outcome['span']))<=atlas.PLAN['span'][0],'Active old states')
    return outcome


def euler_bound(price,mean,gamma):
    """Necessary relative consumption accuracy at a fixed price, no evaluation changes."""
    require(min(price,mean,gamma)>0,'Positive bond relation')
    r = (price/mean)**(1/gamma)
    return float(abs(r-1)/(r+1))


def detail(m,rule,z):
    """Independent weighting of the dominant owner's marginal utility ratio."""
    x = np.array(json.loads(z['state']))[None]
    raw = json.loads(z['raw'])
    key = max((k for k in raw if k!='raw_reduced'),key=lambda k:abs(raw[k]))
    a = rule(x)
    next_states = m.successors(x,a)[0]
    f = rule(next_states)
    discount = m.p.beta*(a['consumption'][0]/f['consumption'])**m.p.gamma
    mean = np.mean(discount,axis=0)
    q = a['bond_price'][0]
    error = q-mean
    expected = [raw['E35.bond_euler_WID['+str(i)+']'] for i in range(3)]+[raw['E35.bond_euler_F']]
    gap = float(max(abs(error-expected)))
    j = int(np.argmax(abs(error)))
    bonds = x[0,11:14]
    return dict(t=z['t'],path=z['path'],sign=int(z['sign']),
                zone=float(atlas.scores(m,x)[0]),bonds=np.r_[bonds,-sum(bonds)].tolist(),
                owner='WIDF'[j],consumption=float(a['consumption'][0,j]),
                price=float(q),mu=float(mean[j]),check_gap=gap,
                necessary_relative_move=euler_bound(q,mean[j],m.p.gamma[j]),
                top=key,signed_raw=raw[key],peak=float(z['peak']))


def debt(m,rule,row,tape):
    """Do not evaluate the missing dates. Trace only the failed conditional kernel."""
    x = np.array(json.loads(row['state']))[None]
    old = json.loads(row['raw'])
    a = rule(x)
    y = m.successors(x,a)[0]
    close(float(abs(y-np.array(old['successors'])).max()),0.,1.e-12)
    f = rule(y)
    floor = np.asarray(m.p.debt_floors)
    b = f['next_bonds'][:,:3]
    slack = b-floor
    hits = np.flatnonzero(np.min(slack,axis=1)<-PLAN['threshold'])
    reported = [f'branch {j}: Successor debt limit violated' for j in hits]
    require(len(hits)>0 and str(reported)==row['error']==old['message'],'Unclassified domain stop')
    worst,j = np.unravel_index(np.argmin(slack),slack.shape)
    i,t = row['path'],row['t']
    future = int(tape[i,t+1]) if t+1<tape.shape[1] else None
    # Check the worker budget directly when the violation concerns that owner.
    worker_gap = y[:,11]+f['w']*f['nw']-f['consumption'][:,0]-b[:,0]*f['bond_price']
    return dict(t=t,path=i,sign=int(row['sign']),owner='WID'[j],floor=float(floor[j]),
                inherited=float(x[0,11+j]),current=float(a['next_bonds'][0,j]),
                conditional=b[:,j].tolist(),hits=hits.tolist(),worst=int(worst),
                over=float(-slack[worst,j]),tape_next=future,
                worker_budget_gap=float(max(abs(worker_gap))),
                primary_slack=float(min(a['next_bonds'][0,:3]-floor)))


def limits(rows,n):
    sample = [z for z in rows if z['t']<n]
    valid = [z for z in sample if not z['error']]
    info = prior.tally(valid)
    v = max(valid,key=lambda z:float(z['peak']))
    info['worst'] = [v['path'],v['t']]
    info.update(audited=len(valid),count=len(sample),stops=len(sample)-len(valid),
                numerical=info['failed'],first_numerical=info['first'])
    bad = [z for z in sample if z['valid']!='True']
    info['failed'] = len(bad)
    info['paths'] = sorted({z['path'] for z in bad})
    info['first'] = min((z['t'] for z in bad),default=None)
    info['euler_failed'] = sum(max(abs(v) for k,v in json.loads(z['raw']).items()
                                     if k.startswith('E35.'))>PLAN['threshold'] for z in bad
                               if not z['error'])
    return info


def anchors(m,rule):
    """Contrast a pure annuity transfer with fully solved centers, in primary primitives."""
    checks = []
    for chart in rule.policies[1:]:
        b = chart.m
        x = m.base.copy()
        y = m.positive_anchor.copy()
        x[11:14] = b.base[11:14]
        y[7:11] += (1-m.p.beta)*(b.s0.bonds-m.s0.bonds)
        def evaluate(state,choice):
            hh = state[14:16]
            a = m.recover(state[None],choice[None],np.r_[hh,-sum(hh)][None])
            f = {k:t[:,None] for k,t in a.items()}
            eq = m.conditions(state[None],a,f,False,np.ones(1))
            actual = m.prob@m.successors(state[None],a)[0]
            return float(eq[1]),float(max(max(abs(eq)),max(abs(actual-state))))
        bad,gap = evaluate(x,y)
        good,peak = evaluate(b.base,b.positive_anchor)
        checks.append(dict(simple_labor=bad,simple_peak=gap,solved_labor=good,solved_peak=peak))
    return checks


def verify_case(name,root,old,charts,out,source):
    m,rule,meta = atlas.load(name,root,old,charts)
    earlier = prior.validate(read(prior.OUT))['cases'][name]
    require(earlier['session']==digest(source/name/'audit.json'),'Earlier run receipt')
    _,old_data = atlas.runs.module(name).archive(source/name)
    identical = {k:trace(m,rule,old_data[k],dict(atlas.runs.tapes())[k],True)
                 for k in PLAN['inherited']}
    del old_data
    cases = {}
    for tag,tape in ex.tapes():
        folder = out/name/tag
        rpt,raw = ex.module(name,tag).archive(folder)
        require(rpt['name']==name and rpt['ids']==meta and rpt['policy']==meta['primary'],'Charts')
        data = raw[tag]
        for z in data:
            z['path'],z['t'] = int(z['path']),int(z['t'])
        stops = [debt(m,rule,z,tape) for z in data if z['error']]
        receipt = dict(stops=stops,sha256=digest(folder/'audit.json'),local_sha256=rpt['local_sha256'],
                       summary=rpt['groups'][tag],direct=rpt['direct'],accepted=rpt['accepted'],
                       trace=trace(m,rule,data,tape),
                       windows=[limits(data,t) for t in PLAN['windows']])
        worst = max((v for v in data if not v['error']),key=lambda a:float(a['peak']))
        receipt['worst'] = detail(m,rule,worst)
        bad = [v for v in data if v['valid']!='True' and not v['error']]
        if bad:
            receipt['first_numerical'] = detail(m,rule,min(bad,key=lambda v:(v['t'],v['path'])))
        if tag=='constant':
            receipt['direct_controls'] = probes(m,rule,data)
        cases[tag] = receipt
        print(name,tag,receipt['trace']['gap'],[v['failed'] for v in receipt['windows']],flush=True)
        del data,raw
    require(meta['tables']==atlas.ids(rule),'Changed tables')
    return dict(charts=meta,anchors=anchors(m,rule),prior=identical,cases=cases)


def assess_trace(t,n,T):
    require(t['states']+t['remaining']==n*T and t['transitions']==t['states']-n and
            t['branches']==16*t['states'] and
            0<=t['gap']<=PLAN['tolerance'] and len(t['span'])==2 and t['span'][0]<=t['span'][1],
            'State trace')
    vals = t['visits']
    require(len(vals)==len(t['failures'])==len(t['maxima'])==5 and sum(vals)==t['states'] and
            t['outer']==vals[0]+vals[4] and t['blend']==vals[1]+vals[3] and
            all(0<=bad<=count for bad,count in zip(t['failures'],vals)) and
            all(np.isfinite(t['maxima'])) and all(q>=0 for q in t['maxima']),'Weights')


def assess_stops(g,tape):
    n,T = tape.shape
    require(len({r['path'] for r in g['stops']})==len(g['stops']),'Duplicated stop')
    for r in g['stops']:
        i,t = r['path'],r['t']
        require(0<=i<n and 0<=t<T and r['sign']==tape[i,t] and
                r['tape_next']==(tape[i,t+1] if t+1<T else None),'Stopped tape')
        amounts = np.array(r['conditional'])
        require(r['owner'] in 'WID' and r['floor']==-.5 and r['primary_slack']>0 and
                r['worker_budget_gap']<1.e-12 and r['inherited']>=r['floor'] and
                r['current']>r['floor'] and len(amounts)==16 and
                np.flatnonzero(amounts<r['floor']-PLAN['threshold']).tolist()==r['hits']
                and len(r['hits'])>0 and amounts[r['worst']]==min(amounts),'Conditional debt')
        close(r['floor']-min(amounts),r['over'],1.e-13)


def assess_case(g,tape):
    assess_stops(g,tape)
    n,T = tape.shape
    assess_trace(g['trace'],n,T)
    require(len(g['sha256'])==64 and set(g['local_sha256'])=={'rows.csv','tapes.csv'} and
            all(len(v)==64 for v in g['local_sha256'].values()),'Receipt')
    direct = g['direct']
    require([v['t'] for v in direct]==PLAN['design']['checks'] and
            all(v['branches']==256 and v['absolute']>=0 for v in direct),'Direct ordering')
    direct_pass = all(v['absolute']<=PLAN['threshold'] for v in direct)
    prev = None
    for length,s in zip(PLAN['windows'],g['windows'],strict=True):
        ok = (s['peak']<=PLAN['threshold'] and s['floor']>0 and
              s['settlement']<=PLAN['settlement'])
        skipped = sum(max(0,length-1-z['t']) for z in g['stops'])
        require(s['count']==n*length-skipped and s['audited']+s['stops']==s['count'] and
                s['stops']==sum(z['t']<length for z in g['stops']) and
                s['failed']==s['numerical']+s['stops'] and
                0<=s['euler_failed']<=s['numerical']<=s['audited'] and
                ok==(s['numerical']==0)==(s['first_numerical'] is None) and
                (s['failed']==0)==(s['first'] is None)==(not s['paths']) and
                (not s['failed'] or 0<=s['first']<length) and set(s['paths'])<=set(range(n)) and
                0<=s['worst'][0]<n and 0<=s['worst'][1]<length,'Window')
        if prev:
            require(prev['peak']<=s['peak'] and prev['failed']<=s['failed'] and
                    prev['settlement']<=s['settlement'] and prev['floor']>=s['floor'] and
                    (not prev['failed'] or prev['first']==s['first']),'Nested windows')
        prev = s
    domains = g['trace']['industry']
    require(set(domains)=={'central','single','overlap','switch'} and
            sum(z['count'] for z in domains.values())==s['audited'] and
            sum(z['failed'] for z in domains.values())<=s['euler_failed'] and
            all(0<=z['peak']<=s['peak'] and (z['peak']<=PLAN['threshold'])==(z['failed']==0)
                for z in domains.values()),'E35 support')
    overlap = domains['overlap']
    if overlap['count']:
        t = overlap['detail']
        require(0<t['share']<1 and 0<t['next_share']<1 and abs(t['signed'])==overlap['peak']
                and t['gap']<1.e-13,'Active controls')
        close(t['signed'],t['chart']+t['mixing']+t['motion'],1.e-13)
    h = g['summary']
    require(h['requested']==h['attempted']+h['after_stop']==n*T and
            h['after_stop']==g['trace']['remaining'] and h['domain_stops']==len(g['stops']) and
            h['audited']==s['audited'] and h['attempted']==s['count']==g['trace']['states'] and
            h['passed']+h['failed_rows']==s['count'] and
            h['failed_rows']==s['failed']==sum(g['trace']['failures']) and
            h['failed_paths']==s['paths'] and h['minimum_slack']==s['floor'] and
            h['settlement']==s['settlement'] and h['peak']==s['peak']==max(g['trace']['maxima'])
            and g['accepted']==(direct_pass and s['failed']==0),'Group result')
    require(g['worst']['peak']==h['peak'] and ('first_numerical' in g)==bool(s['numerical'])
            and (h['first'] is None)==(s['first'] is None),'Extrema')
    if s['failed']:
        first = min([a['t'] for a in g['stops']]+[g.get('first_numerical',{}).get('t',T)])
        require(first==s['first']==h['first']['t'] and h['first']['path'] in s['paths'],
                'First failure')
    if s['numerical']:
        require(g['first_numerical']['t']==s['first_numerical'],'Numerical failure')
    for key in ('first_numerical','worst'):
        if key not in g:
            continue
        row = g[key]
        gamma = 1 if row['owner']=='W' else 2
        require(abs(sum(row['bonds']))<1.e-13 and abs(row['signed_raw'])<=row['peak']
                and row['check_gap']<PLAN['tolerance'] and row['owner'] in 'WIDF','E35')
        close(euler_bound(row['price'],row['mu'],gamma),row['necessary_relative_move'],1.e-15)


def validate(v):
    check_hashes(v,FILES)
    old = prior.validate(read(prior.OUT))
    require(v['plan']==PLAN and list(v['cases'])==atlas.centers.PLAN['versions'],'Design')
    for name,case in v['cases'].items():
        meta = case['charts']
        orig = old['cases'][name]
        require(meta['primary']==orig['policy'] and meta['tables'][0]==orig['transformed'] and
                len(set(meta['tables']))==3 and len(meta['series'])==3 and
                all(max(abs(y) for y in a.values())<1.e-13 for a in meta['series']) and
                list(meta['extra'])==list(atlas.centers.PLAN['sides']),'Charters')
        for sign,e,h in zip([1,-1],meta['extra'].values(),case['anchors'],strict=True):
            dist = np.array(e['bonds'][:3])-meta['origin']
            close(np.dot(dist,meta['direction']),sign,1.e-12)
            require(h['simple_peak']>=abs(h['simple_labor'])>PLAN['threshold'] and
                    h['solved_peak']<1.e-10 and e['steady']['peak']<1.e-11 and
                    min(e['consumption'])>0 and len(e['hash'])==64 and
                    [t['degree'] for t in e['history']]==list(range(2,7)) and
                    all(max(t['linear_solve_error'],t['wrong_parity'],t['portfolio_parity'])<1.e-11
                        for t in e['history']),'Anchor conditions')
        require(list(case['prior'])==PLAN['inherited'],'Original tapes')
        for k,t in case['prior'].items():
            assess_trace(t,*dict(atlas.runs.tapes())[k].shape)
            signed = orig['windows'][k]
            require(t['grandchildren']==256*len(signed.get('direct',[])) and
                    max(map(abs,t['span']))<=atlas.PLAN['span'][0] and
                    t['visits'][2]==signed['full']['count'] and max(t['maxima'])==signed['full']['peak']
                    and sum(t['failures'])==signed['full']['failed']==0,'Prior support')
        require(list(case['cases'])==list(dict(ex.tapes())),'Scenario names')
        for tag,tape in ex.tapes():
            assess_case(case['cases'][tag],tape)
        q = case['cases']['constant']['direct_controls']
        stops = {z['path']:z['t'] for z in case['cases']['constant']['stops']}
        missing = [[i,t] for i,t in PLAN['reference_probes'] if i in stops and t>stops[i]]
        require(q['unavailable']==missing and q['count']==2*(len(PLAN['reference_probes'])-len(missing))
                and 0<=q['peak']<PLAN['tolerance'],'Control comparison')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','old','charts','out','source'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = vars(cli.parse_args())
    publish = a.pop('publish')
    cases = {name:verify_case(name,**a) for name in atlas.centers.PLAN['versions']}
    result = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases))
    if publish:
        write_json(OUT,result)
    else:
        require(result==read(OUT),'Different atlas verification')
