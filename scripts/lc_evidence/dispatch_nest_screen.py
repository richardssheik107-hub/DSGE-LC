"""#946. One intermediate processing margin with the original final buyer."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_nest_local as f, dispatch_formula_anchor as anchor
from .record import ROOT, VERIFY, read, digest, require, fingerprints

PUBLIC = VERIFY/f.REG.name
FILES = list(dict.fromkeys([*f.FILES,*anchor.FILES,anchor.PUBLIC,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_nest_screen.py']))
SHARE = read(f.REG)['material']
ref,marks = f.ref,f.u.marks


def signature():
    f.signature()
    f.conv.verify(read(f.conv.PUBLIC))
    a = read(anchor.PUBLIC)
    anchor.verify(a)
    require(SHARE==a['anchor']['share'] and 0<a['anchor']['share_lower']<SHARE<
            a['anchor']['share_upper']<1,'Engineering-supported share')
    return marks.canonical(fingerprints(FILES))


def split(x,b):
    require(x.shape==b.shape==(64,len(f.OBS)) and np.isfinite([x,b]).all()
            and np.min(x[:,16])>0.,'Paired readouts')
    return dict(average=b.mean(0).tolist(),peak=abs(b).max(0).tolist(),
                dispersion=[float(v) for v in b[:,[0,1,2,8,9]].std(0)])


def eligible(checks,dates):
    def moved(v):
        joint = v['joint']
        if min(joint[m]['untouched']-joint[m]['bounds']['stock_strip']['optimistic']
               for m in marks.MARKS)<.01:
            return False
        # Index 8:9 = absolute errors of output and stock means, 11 = common MSE.
        return any(all(np.max(np.array(joint[m]['slopes'])[:,k])<0. for m in marks.MARKS)
                   for k in (8,9,11))
    process = max(v['processing']['peak'][k] for v in dates.values() for k in (1,2,8,9))
    return bool(max(checks.values())<=f.TOL and process>=.01 and any(map(moved,dates.values())))


def review(lab):
    source = signature()
    data = [marks.archive(lab,e)[1] for e in 'AB']
    root = f.folder(lab)
    records,dates = [],{}
    code = f.signature()
    for day in ref.NEW:
        batch = []
        for k in range(8):
            name = f'{day}_{k}'
            a = read(root/(name+'A.json'))
            require(a==read(root/(name+'B.json')) and a['code']==code and
                    (a['day'],a['lane'])==(day,k) and digest(root/(name+'.npz'))==a['sha'],
                    'Signed original directions')
            batch.append(a)
        records.extend(batch)
        x = np.vstack([r['base'] for r in batch])
        dates[day] = {}
        for name in f.m.CHANNELS:
            b = np.vstack([r['shift'][name] for r in batch])
            row = split(x,b)
            for mark in marks.MARKS:
                y = data[0][day][mark][0]
                marks.same(y,data[1][day][mark][0],'Same price targets')
                row[mark] = f.screen.outcomes(x,b,y)
                row[mark]['untouched'] = float(np.min(np.max(
                    abs(x[:,[1,2,8,9]]-y[[1,2,4,5]]),axis=1))-.01)
            dates[day][name] = row
    checks = {k:max(float(np.max(r[k])) for r in records) for k in ('reversion','limit','static','finite','add')}
    checks.update({k:max(float(np.max(r['checks'][e][k])) for r in records for e in f.m.CHANNELS)
                   for k in ('linear','replay','readout')})
    return dict(id=946,source=source,private=marks.canonical(records),pairs=len(records),
                checks=checks,local=dates,only_first_pair=eligible(checks,dates))


def verify(z):
    require(z['id']==946 and z['source']==signature() and len(z['private'])==64 and z['pairs']==16
            and set(z['checks'])=={'reversion','limit','static','finite','add','linear','replay','readout'}
            and all(0<=a<=f.TOL for a in z['checks'].values()) and set(z['local'])==set(ref.NEW)
            and z['only_first_pair']==eligible(z['checks'],z['local']),'Full joint receipt')
    for day,row in z['local'].items():
        require(set(row)==set(f.m.CHANNELS),'Unchanged directions')
        a,b,c = [np.array(row[n]['average']) for n in f.m.CHANNELS]
        require(abs(a-b-c).max()<=f.TOL,'Same linearization point')
        for item in row.values():
            require(np.shape(item['average'])==np.shape(item['peak'])==(len(f.OBS),)
                    and np.isfinite([item['average'],item['peak']]).all()
                    and (abs(np.array(item['average']))<=np.array(item['peak'])+1.e-12).all()
                    and np.isfinite(item['dispersion']).all()
                    and len(item['dispersion'])==5,'All local statistics')
            for mark in marks.MARKS:
                p = item[mark]
                require(np.shape(p['slopes'])==(2,12) and np.isfinite(p['slopes']).all()
                        and p['untouched']>=p['bounds']['stock_strip']['optimistic']-1.e-12
                        and set(p['bounds'])==set(f.screen.SETS),'Both steps and three sets')
                for a in p['bounds'].values():
                    f.screen.validate(a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    z = review(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'New screening batch')
        ref.save(PUBLIC,z)
    require(z==read(PUBLIC),'Signed diagnostic')
    print(z['checks'],z['only_first_pair'])


if __name__=='__main__':
    main()
