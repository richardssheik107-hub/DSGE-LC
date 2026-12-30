"""Economic screen after the numerical audit, without selecting a continuation step."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_formula_pilot as p
from .record import ROOT, VERIFY, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_formula_gate_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*p.FILES,p.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_formula_gate.py']))
marks = p.screen.marks


def signature():
    reg = read(REG)
    require(reg['id']==939 and reg['tol']==p.TOL and reg['band']==.01 and
            reg['previous']==937,'Prior tests preserved')
    p.verify(read(p.PUBLIC))
    return marks.canonical(fingerprints(FILES))


def compare(x,y):
    require(x.shape==(8,len(p.f.OBS)) and np.isfinite(x).all() and y.shape==(6,) and np.isfinite(y).all(),
            'One immutable first address pair')
    z = x[:,[0,1,2,3,8,9]]
    values = p.f.screen.metrics(x,y)
    errors = np.abs(z-y)
    signs = np.sign(z)==np.sign(y)
    joint = signs[:,:4] & (errors[:,:4]<=.01)
    four = ((errors[:,[1,2,4,5]]<=.01).all(1) & signs[:,1:3].all(1))
    return p.plain(dict(energy=values[0],miss=values[1],spread=values[2],
                        absolute=values[7:11],common=values[-1],mean=z.mean(0),
                        joint=int(joint.all(1).sum()),signs=int(signs[:,:4].all(1).sum()),
                        joint_mark=int(four.sum()),
                        support=errors[:,[1,2,4,5]].max(1).min()-.01))


def technology(x):
    return p.plain(dict(gap=np.mean(np.abs(x[:,16]-p.screen.SHARE)),mean=x[:,16].mean(),
                        minimum=x[:,16].min(),maximum=x[:,16].max(),
                        intensity=np.ptp(x[:,17]),orders=x[:,7].mean(),sent=x[:,5].mean(),
                        delivery=x[:,22].mean(),calibration=p.screen.SHARE))


def admit(items):
    if any(not item['available'] for item in items.values()):
        return dict(expand=False,complete=False)
    channel = conservative = stress = True
    for day,detail in items.items():
        old,new = detail['old'],detail['new']
        channel &= new['tech']['gap']<old['tech']['gap']
        for mark in marks.MARKS:
            x,z = old[mark],new[mark]
            conservative &= z['energy']<=x['energy'] and z['absolute'][2]<=x['absolute'][2]
            if day==p.ref.NEW[0]:
                stress &= z['absolute'][1]<x['absolute'][1] or z['absolute'][2]<x['absolute'][2] or (
                    z['common']<x['common'])
    return dict(complete=True,channel=bool(channel),conservative=bool(conservative),
                stress=bool(stress),expand=bool(channel and conservative and stress))


def review(lab):
    source = signature()
    truth = [marks.archive(lab,k)[1] for k in 'AB']
    paths,items = [],{}
    for day in p.ref.NEW:
        path = p.folder(lab)/day/'pair0'/'verify.json'
        row = read(path)
        paths.append(digest(path))
        available = row['financial'] and row['numerical'] and row['achieved']==1.
        one = dict(available=available)
        if not available and row['achieved']==1.:
            one['reason'] = refusal(lab,day,row)
        for title,record in (('old',row['original']),('new',row)):
            if title=='new' and not available:
                continue
            x = np.array(record['values'])
            one[title] = dict(tech=technology(x))
            for mark in marks.MARKS:
                y = truth[0][day][mark][0]
                marks.same(y,truth[1][day][mark][0],'Identical real targets')
                one[title][mark] = compare(x,y)
        if available:
            slope = read(p.f.folder(lab)/f'{day}_0B.json')
            require(digest(p.f.folder(lab)/f'{day}_0B.json')==row['input']['slope'],'Prior local response')
            x0 = np.array(slope['base'])
            difference = np.array(row['values'])-x0
            errors = abs(difference-np.array(slope['shift']['full']))
            one['change'] = difference.mean(0).tolist()
            one['remainder'] = float(errors[:,[1,2,8,9]].max())
            require(one['new']['tech']['intensity']<=p.TOL,'Single physical recipe')
        items[day] = one
    require(marks.canonical(paths)==read(p.PUBLIC)['private'],'Both dates, no selection')
    return dict(id=939,source=source,dates=items,gate=admit(items))

def refusal(lab,day,row):
    root = p.folder(lab)/day/'pair0'
    raw,best = p.inspect(root,row['input'])
    X,V = p.solver.read_policy(*best)
    core,*_ = p.ref.case.load(lab,day,0,'B',p.ref.folder(lab),p.ref.signature())
    with p.ref.case.case.original.model.installed(core,'both'):
        t = p.f.m.Formula(core,1.,p.screen.SHARE)
        results = []
        for a,b in zip(X,V,strict=True):
            z = t.allocation(a,b)
            margins = p.audit.original.detail(core,a,z)['margins']
            other = min(float(v.min()) for k,v in margins.items()
                        if k not in ('debt_W','debt_D','inv','urgency'))
            w = margins['debt_W']
            require(other>0. and np.max(abs(w-z['next_bonds'][:,0]+t.m.p.debt_floors[0]))<1.e-12,
                    'Trace the strict margin and separate worker debt')
            results.append(dict(worker=float(w.min()),other=other,count=int((w<=0.).sum())))
        require(all(not r['failed'] and set(r['bad'])=={'strict'} and
                    abs(r['bad']['strict']-min(u['worker'] for u in results))<=1.e-10
                    for r in row['checks']),'Both signed audits and recovered strict margin')
        return results


def verify(z):
    require(z['id']==939 and z['source']==signature() and set(z['dates'])==set(p.ref.NEW)
            and z['gate']==admit(z['dates']),'Two original controls')
    for day,r in z['dates'].items():
        require(r['available']==read(p.PUBLIC)['status'][day]['financial'] and
                r['available']==('new' in r),'No omitted rejection')
        if not r['available']:
            require(len(r['reason'])==5 and all(a['count']==0 and a['worker']>0.
                    for a in r['reason'][:-1]) and r['reason'][-1]['worker']<0
                    and r['reason'][-1]['count']>0,'Worker violation isolated to leaf')
        for mark in marks.MARKS:
            require(r['old'][mark]['energy']>=0.,'Frozen reference')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda a:Path(a).resolve())
    parser.add_argument('--publish',action='store_true')
    a = parser.parse_args()
    z = review(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'First full signed release')
        p.seal(PUBLIC,z)
    require(z==read(PUBLIC),'Prior refusal preserved')
    print(z['gate'])


if __name__=='__main__':
    main()
