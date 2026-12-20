"""Paired Euler diagnostics on the first and worst failed states of each stress group."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import firm_recount as source
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,
                     private_directory,read,require,rows,write_json)

val = source.val
FILES = [*source.FILES,source.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_firm_stress_map_20261220.json'
KEY = 'E35.bond_euler_WID[1]'
PLAN = dict(sample=['first','worst'],recheck='All failing groups. Parent and corrected policy '
            'at identical corrected-path states. Each policy generates its own 16 successors. '
            'No selection of a different policy within a path. Diagnostic only.',
            threshold=val.PLAN['limit'],owner=1,identity=1.e-11)


def choose(table):
    """Earliest timestamp and largest numeric peak. Keep the first row on ties."""
    def score(row):
        if row['peak'] in ('',None):
            return -1.
        x = float(row['peak'])
        require(np.isfinite(x) and x>=0,'Invalid peak')
        return x
    out = {}
    for r in table:
        name = r['group']
        v = out.setdefault(name,{'first':r,'worst':r})
        if int(r['time'])<int(v['first']['time']):
            v['first'] = r
        if score(r)>score(v['worst']):
            v['worst'] = r
    return out


def euler(B,c,next_c,beta,gamma):
    a = np.asarray(next_c,dtype=float)
    params = np.asarray((B,c,beta,gamma),dtype=float)
    require(params.shape==(4,) and np.isfinite(params).all() and np.all(params>0) and
            a.shape==(16,) and np.isfinite(a).all() and np.all(a>0),'Euler support')
    with np.errstate(over='ignore',divide='ignore',invalid='ignore',under='ignore'):
        m = beta*(c/a)**gamma
        marginal = np.mean(m)
        # Derivative of the expected discount factor. The residual derivative has opposite sign.
        sensitivity = gamma*marginal/c
    require(np.isfinite(m).all() and np.all(m>0) and np.isfinite([marginal,sensitivity]).all()
            and sensitivity>0,'Euler arithmetic')
    return dict(value=float(B-marginal),bond=float(B),consumption=float(c),
                marginal=float(marginal),low=float(np.min(a)),high=float(np.max(a)),
                sensitivity=float(sensitivity))


def inspect(m,f,x):
    z,checks = val.rr.evaluate(m,f,x)
    nxt = m.successors(x,z)
    require(len(checks)==len(x) and nxt.shape==(len(x),16,m.ns) and
            np.array_equal(m.prob,np.full(16,1./16)),'Branches')
    u = f(nxt.reshape(-1,m.ns))
    consumption = u['consumption'][:,1].reshape(len(x),16)
    report = []
    for j,r in enumerate(checks):
        if r['raw'].get('message'):
            report.append(dict(domain=r['raw']['message'],passed=False))
            continue
        d = euler(z['bond_price'][j],z['consumption'][j,1],consumption[j],m.p.beta,m.p.gamma[1])
        close(d['value'],r['raw'][KEY],1.e-13)
        report.append(dict(**d,passed=bool(val.verdict(r)),peak=float(r['peak']),reason=r['binding'],
                           margin=float(r['floor']),settlement=float(r['settlement'])))
    return report


def classification(d):
    """Match the failure order in firm_recount. A binding row need not trigger a stop."""
    if 'domain' in d:
        require(set(d)=={'domain','passed'} and isinstance(d['domain'],str)
                and bool(d['domain'].strip()) and d['passed'] is False,'Domain evidence')
        return 'domain'
    positive = [d[k] for k in ('bond','consumption','marginal','low','high','sensitivity')]
    peak,margin,settlement = d['peak'],d['margin'],d['settlement']
    require(np.isfinite([*positive,peak,margin,settlement,d['value']]).all() and
            min(positive)>0 and d['low']<=d['high'] and 0<=settlement<=peak and
            abs(d['value'])<=peak+1.e-13,'Euler record')
    close(d['value'],d['bond']-d['marginal'],1.e-13)
    cause = (d['reason'] if peak>PLAN['threshold'] else 'margin' if margin<=0 else
             'settlement' if settlement>val.PLAN['settlement'] else '')
    require(d['reason'] and d['reason']!='domain' and d['passed'] is (not cause),'Verdict')
    return cause


def witness(row,d):
    raw = json.loads(row['raw'])
    require(classification(d)==row['reason'] and bool(raw.get('message'))==('domain' in d),
            'Changed witness class')
    if 'domain' in d:
        require(row['peak'] in ('',None) and d['domain']==raw['message'],'Different domain stop')
    else:
        close(float(row['peak']),d['peak'],PLAN['identity'])
        close(raw[KEY],d['value'],PLAN['identity'])


def validate(v):
    check_hashes(v,FILES)
    previous = source.validate(read(source.OUT))
    audit = read(val.OUT)  # The recount above has already checked the signed group summaries.
    require(v['corrected']==previous['weights']==audit['weights'] and
            v['parent']==audit['original'] and
            v['failure_table']==previous['local_sha256']['failures.csv'],'Witness provenance')
    require(v['plan']==PLAN and v['groups']==[k for k,r in previous['groups'].items() if r['failed']],
            'Every failed group')
    require([(r['group'],r['type']) for r in v['pairs']]==
            [(k,label) for k in v['groups'] for label in PLAN['sample']],'Paired scope')
    for r in v['pairs']:
        a,b = r['parent'],r['frozen']
        key = r['group']
        group = previous['groups'][key]
        history = audit['groups'][key]
        classification(a)
        cause = classification(b)
        require(cause and cause in history['reasons'],'Missing failure')
        require(type(r['t']) is int and group['first_time']<=r['t']<history['months'],'Timing')
        if r['type']=='first':
            require(r['t']==group['first_time'] and cause==history['first']['cause'],'First failure')
        else:
            # Only a raw-threshold failure is guaranteed to attain the group-wide
            # peak. A margin/settlement failure can be smaller than a passing row.
            peak = max(group['maximum'].values(),default=0.)
            if peak>PLAN['threshold']:
                require('domain' not in b,'Lost numeric maximum')
                close(b['peak'],peak,PLAN['identity'])
            elif 'domain' in b:
                require(set(history['reasons'])=={'domain'},'Lost numeric witness')
        if 'domain' not in a and 'domain' not in b:
            close(b['value']-a['value'],b['bond']-a['bond']-b['marginal']+a['marginal'],1.e-13)
    return v


def run(base,e,out):
    private_directory(out)
    src = source.validate(read(source.OUT))
    f = e/'冻结复核/failures.csv'
    records = rows(f,src['local_sha256']['failures.csv'])
    require(len(records)==src['failure_rows'],'Recount required')
    targets = choose(records)
    m,corrected,meta = val.fp.load(base,e/'修正政策')
    _,parent = val.nodes.load(base)
    v,table = [],[]
    for group,t in targets.items():
        x = np.stack([json.loads(t[k]['state']) for k in PLAN['sample']])
        a = inspect(m,parent,x)
        b = inspect(m,corrected,x)
        for j,k in enumerate(PLAN['sample']):
            r = t[k]
            witness(r,b[j])
            v.append(dict(group=group,type=k,t=int(r['time']),frozen=b[j],parent=a[j]))
            table.append(dict(group=group,kind=k,time=r['time'],state=r['state'],prefix=r['prefix'],
                              frozen=json.dumps(b[j]),parent=json.dumps(a[j])))
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),groups=list(targets),pairs=v,
                  parent=meta['weight'],corrected=meta['policy'],failure_table=digest(f))
    return finish(out,validate(result),{'paired.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    rec = run(a.base,a.e,a.out)
    if a.publish:
        write_json(OUT,rec)
