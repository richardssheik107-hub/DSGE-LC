"""Matched frozen seventh-order comparisons and replay of sixth-order failures."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import common_operations as core
from .record import (VERIFY,read,rows,require,write_json,finish,check_hashes,
                     fingerprints,private_directory,digest,close)

rev,op,rr = core.rev,core.op,core.rr
FILES = [*core.FILES,core.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_common_seven_20261220.json'
PLAN = dict(**dict(core.PLAN,level=7),policy='R7',reference=op.PLAN)


def load(folder,name):
    if name=='R26':
        require(digest(folder)==read(rr.OUT)['support']['weights']['7'],'R26')
        m = rr.guard.engine().load(folder)
        return m,rr.base.rat.Frozen(m,True),rr
    if name=='O114':
        m = op.jets.load(folder)
        mod = op.replay()
    else:
        require(name=='R116','Design')
        m = rev.rule.engine().load(folder)
        mod = op.replay()
        mod.au = rev.SimpleNamespace(audit=rev.audit,two_step=op.au.old.two_step)
        mod.FIELDS = [*mod.FIELDS,'revision']
    require(len(m.real)==7,'Degree')
    return m,op.au.rat.Frozen(m,True),mod


def trace(source,record,group):
    file = source/'observations.csv'
    return [r for r in rows(file,record['local_sha256'][file.name]) if r['tag']==group]


def earlier(e,name):
    if name=='R116':
        ref = rev.validate(read(rev.OUT))
        src = e/'改排冻结'
        for group,s in ref['paths'].items():
            if s['failed_rows']:
                yield from trace(src,ref,group)
    else:
        ref = core.validate(read(core.OUT))
        if ref['cases'][name]['checks']['failed_rows']:
            fn = name+'.csv'
            yield from rows(e/'同路径'/fn,ref['local_sha256'][fn])


def prior(e,name,m,f,mod):
    old = [r for r in earlier(e,name) if r['valid']=='False']
    table = []
    for i in range(0,len(old),16):
        group = old[i:i+16]
        x = np.array([json.loads(p['state']) for p in group])
        _,audit = mod.evaluate(m,f,x)
        for u,r in zip(group,audit,strict=True):
            valid = (not r['raw'].get('message','') and r['peak']<=PLAN['limit'] and
                     r['settlement']<=PLAN['settle'] and r['floor']>0)
            table.append(dict(group=u['tag'],path=u['path'],t=u['t'],before=u['peak'],
                         state=u['state'],valid=valid,after=r['peak'],binding=r['binding'],
                         floor=r['floor'],raw=json.dumps(r['raw'],allow_nan=False)))
    require(len(old)==(3 if name=='R26' else 259),'Earlier failures')
    return table


def run(base,e,out,name):
    require(name in ('R116','R26'),'Fresh operating audit is separate')
    sig = fingerprints(FILES)
    private_directory(out)
    file = core.files(base,e)[PLAN['cases'].index(name)].with_name('order7.npz')
    m,f,mod = load(file,name)
    direct,checks,observed,signs = [],{},{},[]
    archive = []
    exp = prior(e,name,m,f,mod)
    print('old',len(exp),sum(not r['valid'] for r in exp),flush=True)
    hist = ([('impact',1,np.arange(16)[:,None]),*op.histories()] if name=='R116'
            else [('fresh',1,core.draw())])
    for group,z,tape in hist:
        signs.extend(dict(group=group,path=i,initial=z,tape=json.dumps(u.tolist()))
                     for i,u in enumerate(tape))
        history = []
        s = mod.follow(m,f,group,z,tape,history,direct)
        checks[group] = s
        if group=='fresh' and s['passed']==tape.size:
            observed,_ = core.report(core.fields(history))
        for t in history:
            t['raw'] = json.dumps(t['raw'],allow_nan=False)
        archive.extend(history)
        print(group,s['peak'],s['failed_rows'],flush=True)
    require(digest(file)==read(file.with_suffix('.json'))['policy_sha256'],'Frozen weights')
    v = dict(sha256_lf=sig,plan=PLAN,kind=name,policy=digest(file),reexpansion=f.meta,
             paths=checks,direct=direct,observations=observed,replay=dict(n=len(exp),
             failures=sum(not r['valid'] for r in exp),peak=max((x['after'] for x in exp
             if x['after'] is not None),default=None)))
    check_hashes(v,FILES)
    return finish(out,v,{'earlier.csv':exp,'observations.csv':archive,'tapes.csv':signs})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['cases'],'Scope')
    complete = True
    for k,u in v['cases'].items():
        s = u['paths']['fresh']
        require(s['requested']==2208==s['attempted']+s['after_stop'] and
                s['attempted']==s['passed']+s['failed_rows'] and
                bool(u['observations'])==(s['passed']==2208),'Sample')
        complete = complete and s['passed']==2208
        for label,r in u['paths'].items():
            n = {'impact':16,'stress':17*69,'fresh':32*69}.get(label,8*69)
            require(r['requested']==n==r['attempted']+r['after_stop'] and
                    r['audited']+r['domain_stops']==r['attempted']==r['passed']+r['failed_rows'],
                    'Coverage')
            if r['passed']==n:
                require(r['minimum_slack']>0 and r['peak']<=1.e-8 and r['settlement']<=1.e-12,'Accepted')
        if k in ('O114','R116'):
            require(set(u['paths'])=={'impact','anchor','initial_0','initial_1','initial_1.5',
                    'fresh','stress','turn_34','turn_54'},'Groups')
            good = ([r['t'] for r in u['direct']]==op.PLAN['times'] and
                    all(r['absolute']<=1e-8 and r['branches']==256 for r in u['direct']))
            require(u['complete']==(good and all(r['requested']==r['passed'] for r in
                    u['paths'].values())),'All groups')
        if k!='O114':
            r = u['replay']
            require(r['n']==(3 if k=='R26' else 259) and 0<=r['failures']<=r['n'] and
                    (r['failures']>0 or r['peak']<=PLAN['limit']),'Earlier rows')
        if s['passed']==2208:
            for clock in ('now','lag'):
                h = u['observations'][clock]
                close(h['total'],h['plan']+h['miss'])
                close(h['total'],h['effective']+h['load'])
    require(v['matched']==complete and len(v['pairs'])==(3 if complete else 0),'Paired')
    return v


def combine(base,e,out):
    private_directory(out)
    sig = fingerprints(FILES)
    cases,by,pairs,flow = {},{},{},[]
    files = core.files(base,e)
    for i,name in enumerate(PLAN['cases']):
        source = e/['参照七阶同路径','产线冻结','改排七阶冻结'][i]
        data = read(source/'audit.json')
        w = digest(files[i].with_name('order7.npz'))
        if name=='O114':
            require(op.validate(data)==read(op.OUT) and data['weights']['7']==w,'O114')
            case = dict(paths=dict(impact=data['impact']['R7'],**data['paths']),complete=data['joint'],
                        direct=data['direct'],observations={},policy=w,reexpansion=data['reexpansion'])
        else:
            check_hashes(data,FILES)
            require(data['plan']==PLAN and data['kind']==name and data['policy']==w,'Identity')
            case = {k:data[k] for k in ['paths','direct','observations','policy','reexpansion','replay']}
            if name=='R116':
                case['complete'] = (len(data['direct'])==3 and all(r['absolute']<=1.e-8
                   for r in data['direct']) and all(r['failed_rows']==0 for r in data['paths'].values()))
        for f,sha in data['local_sha256'].items():
            require(digest(source/f)==sha,'Archive')
        paths = trace(source,data,'fresh')
        if case['paths']['fresh']['passed']==2208:
            z = core.fields(paths)
            report,by[name] = core.report(z)
            if name!='O114':
                require(report==case['observations'],'Recount')
            case['observations'] = report
            for n in range(len(by[name])):
                flow.append(dict(policy=name,path=n,now=by[name][n,0],lag=by[name][n,1]))
        case['archive'] = digest(source/'audit.json')
        cases[name] = case
    if len(by)==3:
        for a,b in [('O114','R26'),('R116','O114'),('R116','R26')]:
            d = by[a]-by[b]
            pairs[a+'_'+b] = dict(now=core.margins(d[:,0]),lag=core.margins(d[:,1]))
    v = validate(dict(plan=PLAN,sha256_lf=sig,cases=cases,matched=len(by)==3,pairs=pairs))
    return finish(out,v,{'paths.csv':flow} if flow else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--name',choices=['R26','R116','merge'],required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.name=='merge':
        v = combine(a.base,a.e,a.out)
        if a.publish:
            write_json(OUT,validate(v))
    else:
        require(not a.publish,'Only publish merged comparisons')
        run(a.base,a.e,a.out,a.name)
