"""Separate regression on inherited states from dynamic continuation under the new rule."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_paired as pair, sc_solution as sol
from .record import VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json

t = pair.t
rule = t.rule
PLAN = t.PLAN
OUT = VERIFY/'lc_evidence_sc_tail_read_20261225.json'
FILES = list(dict.fromkeys([*sol.FILES,sol.OUT,*pair.FILES,Path(__file__).resolve()]))


def verify(supply,out,l):
    src = t.location(supply,4,l)
    d = t.location(out,4,l)
    m,f,c = t.frozen(supply,out,l)
    require(c['prior']==digest(src/'training.npz') and c['previous']==digest(src/'rule.npz'),'Reference')
    with np.load(src/'training.npz',allow_pickle=False) as a,np.load(d/'training.npz',allow_pickle=False) as b:
        np.testing.assert_array_equal(a['tape'],rule.fp.tapes())
        np.testing.assert_array_equal(t.spread(a['states'],m.base),b['added'])
        for k in ('now','after','errors'):
            np.testing.assert_array_equal(a[k],b[k][:6144])
        require(b['errors'].shape==(6656,26) and np.isfinite(b['errors']).all(),'Projection inputs')
    with np.load(src/'rule.npz',allow_pickle=False) as a,np.load(d/'rule.npz',allow_pickle=False) as b:
        np.testing.assert_array_equal(a['proj'],b['proj'])
    return m,f,c


def audit(file):
    with np.load(file,allow_pickle=False) as z:
        raw,labels = z['raw'],z['labels']
        k = list(labels).index('E35.bond_euler_WID[1]')
        peak = abs(raw).max(2)
        np.testing.assert_array_equal(peak,z['peak'])
        valid = (peak<=PLAN['raw'])&(z['floor']>0)&(z['settlement']<=PLAN['cash'])
        bad = [str(i) for i,r in zip(labels,abs(raw).max((0,1)),strict=True) if r>PLAN['raw']]
        require(np.isfinite(raw).all(),'Residuals')
        ex = abs(raw[:,:,k])
        return valid,peak,ex,bad


def ledger(supply,out,l,d,h,c,z):
    tables = []
    blocks = []
    failed = [set(),set()]
    for i in range(0,PLAN[d][1],12):
        a = supply/'histories'/l/d/f't{i}.npz'
        b = out/'common'/l/d/a.name
        rec = read(b.with_suffix('.json'))
        require(rec==dict(archive=h['archive'],correction=c['correction'],start=i,file=digest(b)),'Block')
        u,v = audit(a),audit(b)
        np.testing.assert_array_equal(z['passed'][:,i:i+12].T,u[0])
        for k,w in enumerate((u,v)):
            failed[k].update(w[3])
        for j,p in np.argwhere(~u[0]|~v[0]):
            tables.append(dict(case=l,design=d,path=int(p),month=int(i+j),old_peak=u[1][j,p],new_peak=v[1][j,p],
                         old_ok=u[0][j,p],new_ok=v[0][j,p],old_bond=u[2][j,p],new_bond=v[2][j,p]))
        blocks.append((u,v,rec['file']))
    x,y = [np.vstack([r[k][0] for r in blocks]) for k in (0,1)]
    return dict(design=d,n=int(x.size),before=int((~x).sum()),after=int((~y).sum()),gained=int((~x&y).sum()),
                lost=int((x&~y).sum()),old_peak=float(max(r[0][1].max() for r in blocks)),
                peak=float(max(r[1][1].max() for r in blocks)),before_equations=sorted(failed[0]),
                after_equations=sorted(failed[1]),blocks=[r[2] for r in blocks]),tables


def compare(supply,out,l,ref):
    m,f,c = verify(supply,out,l)
    inherited,dynamic,changed,errors = [],[],[],[]
    for d in t.DESIGNS:
        h,z,detail = pair.unpack(out,l,d)
        errors.extend(detail)
        h['balance'] = sol.sr.inputs(m,z)
        # Replay without the coordinate cache at all initial states, the last
        # month and a midpoint. This never alters a saved decision.
        gaps = []
        for j in [0,PLAN[d][1]//2,PLAN[d][1]-1]:
            u,y,r = rule.evaluate(m,f,z['state'][:,j])
            for k in sol.PLAN['observables']:
                gaps.append(float(abs(u[k]-z[k][:,j]).max()))
            gaps.append(float(abs(z['peak'][:,j]-np.array([s['peak'] for s in r])).max()))
        h['unpaired_check'] = max(gaps)
        if d!='independent':
            o,w,_ = rule.unpack(supply,l,d)
            require(o['archive']==next(a['archive'] for a in ref if a['label']==l and a['design']==d),
                    'Inherited path')
            np.testing.assert_array_equal(z['sign'],w['sign'])
            np.testing.assert_array_equal(z['state'][:,0],w['state'][:,0])
            h['relative_level_difference'] = {k:float(abs(z[k]/w[k]-1.).max()) for k in sol.PLAN['observables']}
            item,rows = ledger(supply,out,l,d,o,c,w)
            inherited.append(item)
            changed.extend(rows)
        dynamic.append(h)
        print(l,d,h['failures'],h['peak'],flush=True)
    info = {k:c[k] for k in ('policy','previous','prior','correction','sample','metrics')}
    return dict(label=l,**info,inherited=inherited,dynamic=dynamic),changed,errors


def validate(v):
    check_hashes(v,FILES)
    ref = sol.validate(read(sol.OUT))['paths']
    require(v['plan']==PLAN and [r['label'] for r in v['cases']]==PLAN['labels'],'Cases')
    for c in v['cases']:
        l = c['label']
        require(c['previous']!=c['correction'] and c['metrics']['width']==442
                and [r['design'] for r in c['inherited']]==['first','long']
                and [r['design'] for r in c['dynamic']]==list(t.DESIGNS),'One replacement')
        for u in c['inherited']:
            h = next(r for r in ref if r['design']==u['design'] and r['label']==l)
            require(c['policy']==h['policy'] and c['previous']==h['correction'] and u['n']==h['points']
                    and len(u['blocks'])*12==PLAN[u['design']][1] and u['before']==h['failures']
                    and u['old_peak']==h['peak'] and 0<=u['gained']<=u['before']
                    and 0<=u['lost']<=u['n']-u['before'] and u['after']==u['before']-u['gained']+u['lost'],
                    'Same state comparison')
        for h in c['dynamic']:
            n,T,_ = PLAN[h['design']]
            sol.sr.limits(h,'failures')
            require(h['policy']==c['policy'] and h['correction']==c['correction'] and h['training']==c['sample']
                    and h['balance']<1.e-12 and h['unpaired_check']<1.e-12 and h['points']==n*T
                    and 0<=h['complete']<=n==h['paths'] and n-h['complete']<=h['failures']<=(n-h['complete'])*T
                    and ((h['first'] is None)==(h['failures']==0)),'Rerun')
    return v


def run(supply,source,out):
    private_directory(out)
    ref = sol.validate(read(sol.OUT))['paths']
    cases,changes,failures = [],[],[]
    for l in PLAN['labels']:
        c,u,v = compare(supply,source,l,ref)
        cases.append(c)
        changes.extend(u)
        failures.extend(v)
    files = {}
    if changes:
        files['regression.csv'] = changes
    if failures:
        files['failures.csv'] = failures
    return finish(out,validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases=cases)),files)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('supply','source','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.supply,a.source,a.out)
    if a.publish:
        write_json(OUT,v)
