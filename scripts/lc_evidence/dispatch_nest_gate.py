"""Economic screen after the numerical audit, without selecting a continuation step."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_nest_pilot as p
from .record import ROOT, VERIFY, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_nest_gate_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*p.FILES,p.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_nest_gate.py']))
marks = p.screen.marks


def signature():
    reg = read(REG)
    require(reg['id']==952 and reg['tol']==p.TOL and reg['band']==.01 and
            reg['previous']==951 and reg['screen']==946,'Prior tests preserved')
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


def admit(items):
    if any(not item['available'] for item in items.values()):
        return dict(expand=False,complete=False)
    conservative = stress = True
    count = 0
    for day,detail in items.items():
        for mark in marks.MARKS:
            x,z = detail['old'][mark],detail['new'][mark]
            conservative &= z['energy']<=x['energy'] and z['absolute'][2]<=x['absolute'][2]
            if day==p.ref.NEW[0]:
                stress &= z['common']<x['common']
            count += z['joint_mark']
    return dict(complete=True,conservative=bool(conservative),stress=bool(stress),
                any_mark_hit=bool(count),expand=bool(conservative and stress and count))


def technology(x):
    return p.plain(dict(receipts=x[:,5].mean(),flex=x[:,6].mean(),orders=x[:,7].mean(),
                        logN=x[:,18].mean(),labor_sd=x[:,18].std(),spot_fraction=x[:,16].mean()))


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
        if not available:
            one['failed'] = [a['failed'] for a in row.get('checks',[])]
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
            errors = abs(difference-np.array(slope['shift']['joint']))
            one['change'] = difference.mean(0).tolist()
            one['remainder'] = float(errors[:,[1,2,8,9]].max())
            same = []
            for mark in marks.MARKS:
                y = truth[0][day][mark][0][[1,2,4,5]]
                v = np.array(row['values'])[:,[1,2,8,9]]
                same.append((abs(v-y)<=.01).all(1) & (np.sign(v[:,:2])==np.sign(y[:2])).all(1))
            one['matched_both'] = int(np.logical_and(*same).sum())
        items[day] = one
    require(marks.canonical(paths)==read(p.PUBLIC)['private'],'Both dates, no selection')
    return dict(id=952,source=source,dates=items,gate=admit(items))

def verify(z):
    require(z['id']==952 and z['source']==signature() and set(z['dates'])==set(p.ref.NEW)
            and z['gate']==admit(z['dates']),'Paired outcomes')
    for day,r in z['dates'].items():
        require(r['available']==read(p.PUBLIC)['status'][day]['financial'] and
                r['available']==('new' in r),'No omitted rejection')
        for k in ('old','new') if r['available'] else ('old',):
            for mark in marks.MARKS:
                a = r[k][mark]
                require(a['energy']>=0 and abs(a['energy']-a['miss']+a['spread'])<1.e-12
                        and 0<=a['joint']<=a['signs']<=8 and 0<=a['joint_mark']<=8
                        and a['common']>=0 and len(a['absolute'])==4 and min(a['absolute'])>=0
                        and len(a['mean'])==6,'Original loss and same-branch statistics')
                if k=='new':
                    require(0<=r['matched_both']<=a['joint_mark'] and r['remainder']>=0,
                            'Fixed branch for both marks')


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
