"""Repackage original T6 simulation packets after fixing a missing summary import.

The numerical rows and their original signatures are immutable. Recompute current
decisions and the successor chosen by the saved sign at every visited point.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import operating_response as ir
from .record import (ROOT,read,require,finish,check_hashes,fingerprints,private_directory,
                     write_json,digest,close)

FILES = [*ir.FILES,Path(__file__).resolve()]
LEGACY = 'a75ee1a820f0722907640ed79a4358d8c14baf9c80657f14bf7019df77c349b9'
PLAN = dict(tolerance=1.e-11,signals=ir.PLAN['columns'],labels=['demand','material','construction','collateral'],
            clocks=['current','next'],key=['spot','forward','q','c','inv','physical','capacity','j','risk'],
            note='Only an omitted file writer import changed after the first run. Verify every packet, '
                 'decision and realized transition from the archived four-sign kernel.')


def checked_header(source,m,file,name):
    h = read(source/'start.json')
    key = Path(ir.__file__).resolve().relative_to(ROOT).as_posix()
    current = fingerprints(ir.FILES)
    actual = h['sha256_lf'][key]
    if actual!=current[key]:
        code = Path(ir.__file__).read_text(encoding='utf-8')
        old = 'write_json,write_csv,read,rows,require)'
        phrase = old[:-1]+',finish)'
        require(code.count(phrase)==1 and sha256(code.replace(phrase,old).encode()).hexdigest()==
                actual==LEGACY,'Unrecognized packet generator')
        current[key] = actual
    require(h==dict(design=ir.PLAN,case=name,weights=digest(file),fields=ir.NAMES,sha256_lf=current)
            and read(source/'signs.json')==dict(at_zero=m.eps.tolist(),continuations=ir.tapes().tolist()),
            'Version or signs')
    return h


def checkpoint(m,f,x,y,tape):
    n = len(x)
    state = x.reshape(-1,m.ns)
    outputs = y.reshape(len(state),-1)
    discrepancy = transition = 0.
    for start in range(0,len(state),128):
        a = slice(start,start+128)
        now = state[a]
        z = f(now)
        z.update(R=z.get('revision',now[:,17]),S=now[:,17],producer=z['h'][:,0],
                 service=z['h'][:,1],wallet=z['h'][:,2])
        for k in [*ir.core.rr.FIELDS,'active','line_expense','R','S','producer','service','wallet']:
            discrepancy = max(discrepancy,float(np.max(abs(z[k]-outputs[a,ir.NAMES.index(k)]))))
        delta = m.successors(now,z)
        ix = np.arange(start,start+len(now))
        use = ix//16<n-1
        if np.any(use):
            choice = tape[ix[use]//16]
            compare = delta[use,choice] - state[ix[use]+16]
            transition = max(transition,float(np.max(abs(compare))))
    require(max(discrepancy,transition)<=PLAN['tolerance'],'Frozen policies')
    return discrepancy,transition


def audit(path,m,f,stock,tape):
    entry = read(path.with_suffix('.json'))
    require(digest(path)==entry['digest'],'Damaged packet')
    with np.load(path,allow_pickle=False) as z:
        x,y,r = z['states'],z['levels'],z['residuals']
        fields = z['fields'].tolist()
        require(x.shape==(len(x),16,m.ns) and y.shape==(len(x),16,len(ir.NAMES)) and
                r.shape==(len(x),16,len(fields)) and len(x)*16==entry['attempted'] and
                entry['requested']==16*ir.PLAN['dates'],'Packet size')
        init = np.tile(m.base,(16,1))
        init[:,18] *= stock
        init[:,:4] += m.eps*np.asarray(m.p.shock_scales)
        require(np.array_equal(init,x[0]),'Initial state')
        if not entry['failed']:
            require(len(x)==ir.PLAN['dates'] and np.isfinite(r).all() and
                    abs(r).max()<=ir.PLAN['limit'] and z['slack'].min()>0 and
                    abs(r[:,:,fields.index('settlement')]).max()<=ir.PLAN['settlement'],'Gate')
        decision,motion = checkpoint(m,f,x,y,tape)
    return (path,entry),decision,motion


def contrasts(records):
    table = {}
    by = {(r['model'],r['initial'],r['target'],r['variable'],r['h']):r for r in records}
    for target in PLAN['signals']:
        table[target] = {}
        for k in PLAN['key']:
            p = {}
            for name in ir.PLAN['models']:
                a = [by[(name,1.,target,k,h)] for h in range(ir.PLAN['dates'])]
                p[name] = dict(impact=a[0]['response'],next=a[1]['response'],
                               end=a[-1]['response'],peak=int(np.argmax([abs(r['response']) for r in a])))
            lo,hi = p['O114']['impact'],p['R116']['impact']
            table[target][k] = dict(**p,change=float(hi-lo))
    return table


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['reports'])==ir.PLAN['models'],'Versions')
    for name,z in v['reports'].items():
        require(ir.validate(z)['case']==name and z['generator'] in
                [LEGACY,fingerprints(ir.FILES)['scripts/lc_evidence/operating_response.py']],'Source')
        require(max(z['decision'],z['transition'])<PLAN['tolerance'],'Reconstruction')
    states = [r for p in v['reports'].values() for r in p['states']]
    require(sum(t['requested'] for t in states)==62464 and v['passed']==all(t['complete'] for t in states),
            'Scope')
    require(('contrast' in v)==v['passed'],'Combined results')
    if v['passed']:
        for a in v['contrast'].values():
            for r in a.values():
                close(r['R116']['impact']-r['O114']['impact'],r['change'],1.e-14)
    return v


def run(base,e,out):
    private_directory(out)
    reports,records = {},[]
    for name,folder in zip(ir.PLAN['models'],['改排响应','产线响应'],strict=True):
        source = e/folder
        file = ir.core.files(base,e)[ir.core.PLAN['cases'].index(name)]
        m,f,_ = ir.core.policy(file,name)
        h = checked_header(source,m,file,name)
        table,summary = [],[]
        delta = transition = 0.
        for i,initial in enumerate(ir.PLAN['initial'][name]):
            data = []
            for j,tape in enumerate(ir.tapes()):
                path = source/f'packet{i}_{j:02}.npz'
                row,d,mv = audit(path,m,f,initial,tape)
                delta,transition = max(delta,d),max(transition,mv)
                data.append(row)
            summary.append(ir.reduce(data,m,initial,table))
            print(name,initial,delta,transition,flush=True)
        final = dict(h,sha256_lf=fingerprints(ir.FILES),states=summary,signals=digest(source/'signs.json'))
        if (source/'audit.json').exists():
            earlier = read(source/'audit.json')
            require({k:earlier[k] for k in final}==dict(final,sha256_lf=h['sha256_lf']),
                    'Published packet mismatch')
        final.update(generator=h['sha256_lf']['scripts/lc_evidence/operating_response.py'],
                     decision=delta,transition=transition)
        reports[name] = ir.validate(final)
        records.extend(dict(model=name,**v) for v in table)
    passed = all(t['complete'] for p in reports.values() for t in p['states'])
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),reports=reports,passed=passed)
    if passed:
        v['contrast'] = contrasts(records)
    return finish(out,validate(v),{'girf.csv':records} if records else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    result = run(a.base,a.e,a.out)
    if a.publish:
        write_json(ir.OUT,result)
