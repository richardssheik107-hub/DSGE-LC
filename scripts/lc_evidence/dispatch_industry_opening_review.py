"""#875. Evaluate frozen market scenarios, never select an opening from its score."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from . import dispatch_industry_opening_clock as run, dispatch_industry_spot_leg as spot
from .record import ROOT, VERIFY, digest, read, require, fingerprints

PUBLIC = VERIFY/run.REG.name
FILES = list(dict.fromkeys([*run.FILES,*spot.FILES,spot.PUBLIC,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_opening_review.py']))
curve = run.curve


def signature():
    return curve.basis.canonical(fingerprints(FILES))


def metrics(rows,actual,support):
    require(rows.shape==(len(support),10) and len(rows) in (64,512) and actual.shape==(6,)
            and np.isfinite(rows).all() and np.isfinite(actual).all(),'Aligned outcomes')
    x,y = rows[:,:4],actual[:4]
    dev = x.mean(0)-y
    flags = spot.masks(actual,rows[:,[0,1,2,3,8,9]])
    q,qi,legs = (flags[k] for k in ('first4','qi_close','both'))
    err = rows[:,-2:]-actual[-2:]
    count = lambda u:int(np.count_nonzero(u))
    gap = np.linalg.norm(x-y,axis=1).mean()-.5*cdist(x,x).mean()
    return dict(rows=len(x),supported=count(support),energy=float(gap),
                direction=(spot.sign(x.mean(0))==spot.sign(y)).tolist(),
                mean_abs_error=np.abs(dev).tolist(),joint=count(q),physical=count(qi),
                build=count(x[:,2]>1.e-10),both=count(legs),valid_both=count(legs&support),
                joint_mark=count(legs&support&qi),all_six=count(legs&support&q),
                common_min=float(abs(err.mean(1)).min()),shape_mean=float(abs(err[:,1]-err[:,0]).mean()),
                best_two=float(abs(err).max(1).min()))


def assess(lab,ed):
    code = run.signature()
    receipt = read(curve.PUBLIC)
    curve.verify(receipt)
    src = lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
    require(digest(src)==read(spot.PUBLIC)['private'],'Original market targets')
    truth = read(src)
    rows,hashes = {},[]
    for d in run.NEW+run.OLD:
        sealed = [run.sealed(lab,d,k,code) for k in range(8)]
        hashes.extend(h for _,h in sealed)
        success = [r for r,_ in sealed if r['numerical']]
        item = dict(tried=len(sealed),accepted=len(success),funded=sum(r['check']['support'] for r in success))
        rows[d] = item
        if len(success)!=8:
            continue
        item['peak'] = max(z['limit'] for r in success for z in r['review']['checks'])
        x = np.concatenate([r['check']['values'] for r in success])
        support = np.concatenate([r['check']['books'][0]['supported'] for r in success])
        old = []
        for k in range(8):
            home = curve.folder(lab)/f'lane{k}'
            index = home/(ed+'.json')
            file = home/d/(ed+'.json')
            require(digest(index)==receipt['private'][k] and
                    read(index)['roster'][curve.s.DAYS.index(d)]==digest(file),'Base readings')
            old.append(read(file)['base'])
        y = np.concatenate(old)
        curve.near(y[:,[0,1,2,3,8,9]],truth[d]['model'],'D and two-leg model',1.e-10)
        item['shift'] = (x-y).mean(0).tolist()
        item['max_shift'] = abs(x-y).max(0).tolist()
        item['marks'] = {}
        for mark,price in truth[d]['actual'].items():
            a = np.array(price)
            item['marks'][mark] = dict(original=metrics(y,a,np.ones(len(y),bool)),
                                       revised=metrics(x,a,support))
    return rows,curve.basis.canonical(hashes)


def verdict(data):
    if not all(r['accepted']==8 and r['funded']==8 for r in data):
        return 'incomplete'
    stress,control = data
    if not all(r['revised']['joint_mark'] for r in stress['marks'].values()):
        return 'no_supported_joint_stress'
    if any(control['energy_worse'].values()) or any(control['shape_worse'].values()):
        return 'adverse_control'
    return 'review_required'


def comparison(rows,new):
    result = dict(pairs=sum(r['tried'] for r in rows),accepted=sum(r['accepted'] for r in rows),
                  funded=sum(r['funded'] for r in rows))
    if result['accepted']==result['pairs']:
        for label in ('original','revised'):
            result[label] = float(np.mean([r['marks']['close'][label]['energy'] for r in rows]))
        if new:
            result['max_shift'] = np.max([r['max_shift'] for r in rows],axis=0).tolist()
    return result


def compute(lab):
    code = signature()
    a,b = (assess(lab,ed) for ed in 'AB')
    require(a==b and code==signature(),'Two input editions and one registered treatment')
    rows,h = a
    path = run.folder(lab)/'comparison.json'
    run.save(path,rows)
    prior = comparison([rows[d] for d in run.OLD],False)
    new = [rows[d] for d in run.NEW]
    summary = []
    for r in new:
        z = {k:r[k] for k in ('accepted','funded')}
        if r['accepted']==8:
            z['peak'] = r['peak']
            z['marks'] = {m:{label:{k:v for k,v in q.items() if type(v) is int}
                             for label,q in arm.items()} for m,arm in r['marks'].items()}
            z['energy_worse'] = {m:y['revised']['energy']>y['original']['energy'] for m,y in r['marks'].items()}
            z['shape_worse'] = {m:y['revised']['shape_mean']>y['original']['shape_mean'] for m,y in r['marks'].items()}
        summary.append(z)
    return dict(id=875,source=code,run=run.signature(),details=digest(path),seals=h,prior=prior,
                cases=summary,paired=comparison(new,True),verdict=verdict(summary))


def verify(r):
    require(r['id']==875 and r['run']==run.signature() and r['source']==signature()
            and all(len(bytes.fromhex(r[n]))==32 for n in ('details','seals')) and
            r['prior']['pairs']==24 and len(r['cases'])==2 and r['verdict']==verdict(r['cases']),
            'New cases and archival evidence')
    for z in r['cases']:
        require(0<=z['funded']<=z['accepted']<=8,'Complete pairs')
        if z['accepted']==8:
            require(0<=z['peak']<=run.TOL,'Unrelaxed gate')
            for m in spot.MARKS:
                for q in z['marks'][m].values():
                    require(0<=q['all_six']<=q['joint_mark']<=q['valid_both']<=q['both']<=q['rows']==64
                            and q['joint_mark']<=q['physical'] and q['valid_both']<=q['supported'],
                            'Coherent address filters')
    return r['verdict'],r['prior'],r['paired']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Private audit first')
    result = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(result))
    if a.publish:
        run.save(PUBLIC,result)
