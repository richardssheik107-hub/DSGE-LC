"""#405. Verify frozen trees and compare every accepted pair on the fixed #398 clock."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import live_flat_end as flat, live_opening_replay as replay
from .record import (VERIFY, check_hashes, digest, finish, fingerprints, private_directory, read,
                     require, write_json)

P, T = flat.P, flat.T
OUT = VERIFY/flat.DOC.name
# Use the individual certified source trees from #397; no dependence on its full d5 publication.
FILES = list(dict.fromkeys([*flat.FILES, *[p for p in replay.FILES if p!=flat.report.OUT],
                            Path(__file__).resolve()]))


def triples():
    return product(P['openings'],P['modes'],P['terms'])


def chronology(r):
    attempts = r['attempts']
    h,cap,floor,budget = P['increments']
    require(1<=len(attempts)<=budget+1, 'Direct problem plus scheduled continuation')
    weight = 0.
    for i,row in enumerate(attempts):
        planned = 1. if i==0 else min(1.,weight+h)
        require(row['step']==f'p{i:03}' and row['weight']==planned, 'Continuation schedule')
        if row['passed']:
            require(row['artifact'] and not row['error'] and row['branches']==16*(8**r['depth']-1)//7
                    and row['limit']<=T['raw'], 'Verified solution')
            weight = planned
            if row['iterations']<=5:
                h = min(cap,2*h)
        elif i:
            h = (planned-weight)/2
        require((i==len(attempts)-1)==(weight==1. or h<floor or i==budget), 'Incomplete attempts')
    require(r['complete']==(weight==1.), 'Count weight one only')


def check_one(t, home, r):
    """Read back every stored witness, even when it failed a gate."""
    chronology(r)
    check_hashes(r, flat.FILES)
    require([f.parent.name for f in sorted(home.glob('p*/audit.json'))]==
            [b['step'] for b in r['attempts']], 'Every trial recorded')
    checks = []
    final = None
    for attempt in r['attempts']:
        folder = home/attempt['step']
        info = read(folder/'audit.json')
        require(digest(folder/'audit.json')==attempt['archive'] and
                all(info[k]==r[k] for k in r if k not in ('complete','attempts')) and
                all(info.get(k)==attempt[k] for k in ('weight','passed','artifact','error')) and
                attempt['iterations']==max(0,len(info['trace'])-1), 'Trial identity')
        if attempt['artifact']:
            x,v = flat.reload(t,folder,info)
            if 'review' in info:
                require(flat.op.diagnose(t,x,v)==info['review'], 'Original tolerances and accounts')
            if 'check' in info:
                detail = flat.independent(t,x,v)
                require(detail==info['check'] and detail['branches']==attempt['branches'] and
                        bool(info['review']['passed'] and detail['ok'])==attempt['passed'],
                        'All sign pairs and terminal targets')
                checks.append(dict(step=attempt['step'],ok=detail['ok'],
                                   peak=max(detail['errors'].values()), floor=min(detail['minima'].values()),
                                   inventory=detail['errors']['flat_quantity'],
                                   scaled=detail['errors']['flat_scaled'],
                                   replacement=detail['errors']['replacement'],
                                   branches=detail['branches'],leaves=detail['leaf_signs']))
                if attempt['passed'] and attempt['weight']==1.:
                    final = x,v
        require('check' in info or (info.get('error') and not attempt['passed']), 'Unexplained missing data')
    require(r['complete']==(final is not None), 'Target witness')
    return checks,final


def direction(change):
    return dict(decrease=int(np.sum(change < -T['raw'])), increase=int(np.sum(change > T['raw'])),
                flat=int(np.sum(abs(change)<=T['raw'])), average=float(change.mean()))


def market(t, v, depth, label, mark, artifact, truth, sd, panel):
    x = t.state(v)
    path = flat.report.series(t, x, v)
    states, goods, root = replay.extract(t,v,depth,path)
    histories = replay.histories(t,states,goods,3)
    summary = {}
    for role in replay.P['signals']:
        identity = dict(mode=t.mode,term=t.closure,depth=depth,h=3,tag=mark,
                        boundary=label,solution=artifact)
        score,dated = replay.scores(truth,histories,sd,role,identity)
        panel.extend(dated)
        score['mean_fit'] = [float(np.mean([s[k] for s in dated])) for k in replay.P['variable']]
        summary[role] = score
    h3 = {}
    for key,begin in (('physical',root['opening']), ('inv',root['initial_free'])):
        a = goods[3][key]/t.m.c0.q
        b = np.repeat(goods[2][key],8)/t.m.c0.q
        h3[key] = dict(level=float(a.mean()), vs_inherited=direction(a-begin), monthly=direction(a-b))
    leaf = t.allocation(x[-1],v[-1])
    terminal_delta = (leaf['inv']-x[-1][:,18])/t.m.c0.q
    return dict(solution=artifact,root=root,h3=h3,scores=summary,terminal=direction(terminal_delta))


def compare(base,test):
    out = {}
    for label,k in [('physical','gross_change'),('inv','free_change')]:
        changes = {}
        for name,va,vb in [('root',base['root'][k],test['root'][k]),
                           ('h3',base['h3'][label]['vs_inherited']['average'],
                            test['h3'][label]['vs_inherited']['average'])]:
            changes[name] = dict(old=va,new=vb,shift=vb-va,
                                 relative=float(vb/va) if abs(va)>T['raw'] else None)
        out[label] = changes
    out['metrics'] = {}
    for role in replay.P['signals']:
        a,b = base['scores'][role],test['scores'][role]
        out['metrics'][role] = dict(joint=b['joint']-a['joint'],without_q=b['without_q']-a['without_q'],
                                    rmse=(np.array(b['rmse'])-a['rmse']).tolist(),
                                    cover=b['cover']['rmse']-a['cover']['rmse'])
    return out


def collect(study, dest, depth, scoring):
    observations,sd = replay.inputs(study)
    truth = observations[3]
    benchmark = np.sqrt((truth['actual']**2).mean(0))
    require(len(truth['dates'])==14 and np.all(benchmark>0.), 'Fixed #398 window')
    panel, records = [], []
    private_directory(scoring)
    for opening,mode,term in triples():
        home = flat.folder(dest,mode,term,depth,opening)
        run = read(home/'result.json')
        t,_,prior,origin = flat.source(study,mode,term,depth,opening)
        require((run['mode'],run['term'],run['tag'],run['depth'],run['opening'],run['source'],
                 run['parent'],run['origin'])==(mode,term,opening,depth,t.opening,t.artifact,origin,t.origin),
                'Exact pair identity')
        base = market(t,prior,depth,'original',opening,origin,truth,sd,panel)
        flat.attach(t)
        logs,answer = check_one(t,home,run)
        fields = {k:v for k,v in run.items() if k!='sha256_lf'}
        entry = dict(**fields, summary=digest(home/'result.json'), original=base, audits=logs)
        if answer is not None:
            x,v = answer
            np.testing.assert_array_equal(x[0],t.state(prior)[0])
            new = market(t,v,depth,'flat',opening,run['attempts'][-1]['artifact'],truth,sd,panel)
            entry.update(flat=new,differences=compare(base,new))
        print('verified',mode,term,opening,run['complete'],len(logs),flush=True)
        records.append(entry)
    obj = dict(plan=P, depth=depth, source=flat.P['parents'], sha256_lf=fingerprints(FILES),
               n=len(panel), bench=benchmark.tolist(), cases=records, h=3,estimated=False)
    return finish(scoring,obj,{'history.csv':panel,'june.csv':[a for a in panel if a['aligned']]})


def validate(obj):
    check_hashes(obj,FILES)
    depth = obj['depth']
    require(obj['plan']==P and not obj['estimated'] and depth in (4,5) and obj['h']==3 and
            set(obj['local_sha256'])=={'history.csv','june.csv'} and
            [(a['tag'],a['mode'],a['term']) for a in obj['cases']]==list(triples()), 'Prespecified pairs')
    bench = np.array(obj['bench'])
    require(bench.shape==(4,) and np.all(bench>0.), 'Four fixed benchmarks')
    n = 0
    for r in obj['cases']:
        chronology(r)
        require(r['depth']==depth and ('flat' in r)==('differences' in r)==r['complete'] and
                r['original']['solution']==r['parent'] and
                r['original']['root']['opening']==r['opening'], 'Matched eligibility')
        if depth==P['depth']:
            require(r['parent']==P['seeds_d4'][r['mode']+'_'+r['term']][P['openings'].index(r['tag'])],
                    'Source witness')
        if r['complete']:
            check = r['audits'][-1]
            require(check['ok'] and check['step']==r['attempts'][-1]['step'] and check['floor']>0.
                    and check['peak']<=T['raw'] and check['inventory']<=T['raw']
                    and check['scaled']<=T['scaled'] and check['replacement']<=T['raw'] and
                    check['branches']==16*(8**depth-1)//7 and check['leaves']==2*8**depth and
                    r['flat']['solution']==r['attempts'][-1]['artifact'], 'All conditions and signs')
            require(r['differences']==compare(r['original'],r['flat']) and
                    r['flat']['root']['initial_free']==r['original']['root']['initial_free'],
                    'Same starting quantities')
        for variant in ('original','flat') if r['complete'] else ('original',):
            path = r[variant]
            root = path['root']
            require(root['opening']==r['opening'] and
                    abs(root['gross_change']-root['gross']+root['opening'])<=T['state'] and
                    abs(root['free_change']-root['free']+root['initial_free'])<=T['state'],
                    'Root releases')
            for key,col in (('physical','opening'),('inv','initial_free')):
                z = path['h3'][key]
                for direction0 in ('vs_inherited','monthly'):
                    require(sum(z[direction0][k] for k in ('increase','decrease','flat'))==512,
                            'Full h3 directions')
                require(abs(z['level']-z['vs_inherited']['average']-root[col])<=T['state'], 'h3 change')
            require(list(path['scores'])==replay.P['signals'], 'Prior and both')
            for role,score in path['scores'].items():
                n += score['n']
                norm = np.asarray(score['rmse'])/bench
                require(score['role']==role and score['n']==14 and score['support']==512 and score['h']==3
                        and min(norm)>=0. and abs(score['joint']-np.linalg.norm(norm)/2.)<=T['state']
                        and abs(score['without_q']-np.linalg.norm(norm[[0,2,3]])/np.sqrt(3.))<=T['state'],
                        'Matched monthly error scores')
    require(n==obj['n'],'Dated comparisons')
    return obj


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('study','dest','scoring'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--depth',type=int,choices=[4,5],default=4)
    parser.add_argument('--public',action='store_true')
    parser.add_argument('--recheck',action='store_true')
    args = parser.parse_args()
    obj = validate(collect(args.study,args.dest,args.depth,args.scoring))
    if args.public:
        require(not args.recheck and args.depth==P['depth'],'Only the prespecified depth')
        write_json(OUT,obj)
    elif args.recheck:
        require(obj==read(OUT),'Recomputed aggregates and dated row hashes')
