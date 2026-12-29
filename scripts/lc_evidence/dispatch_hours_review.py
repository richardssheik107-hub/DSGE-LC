"""#895. Read sealed #875 directional experiments, publish only aggregate bounds."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_hours_local as local, dispatch_hours_bound as flex,
               dispatch_hours_condition as precise, dispatch_hours_audit as audit,
               dispatch_industry_opening_review as old)
from .record import ROOT, VERIFY, digest, fingerprints, require, read

REG = ROOT/'references/lc_evidence_dispatch_hours_20261230.json'
PUBLIC = VERIFY/REG.name
MODULES = (local.h,local,flex,precise,audit)
FILES = list(dict.fromkeys([*old.FILES,old.PUBLIC,REG,
                            *(Path(m.__file__).resolve() for m in MODULES),
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_hours.py']))
ref = local.ref
canonical = ref.curve.basis.canonical


def summary(rows,target):
    report = {}
    for key,limit,shared in [('common',1.,True),('free',1.,False),('small',.05,False)]:
        r = flex.table(rows,target,limit,shared)
        report[key] = {k:dict(base=v['reference'],lo=v['lower'],hi=v['upper'],
                              gap=v['dual_error'],possible=v['not_excluded'])
                       for k,v in r.items() if k!='maxima'}
    # Report only model upper bounds; never the source observations or addresses.
    calc = precise.bound(rows,target)['summary']
    report['negative'] = float(calc['q_slope_max'])
    report['q_remaining'] = int(calc['q_possible'])
    for k in ('leg1','leg2','inventory'):
        r = calc[k]
        require(not calc['q_possible'] or r['tight'], 'Feasible witness for upper certificate')
        report[k] = r['upper']
    return report


def check_rows(lab,day,ed,stamp):
    paths = local.folder(lab)
    items,receipts = [],[]
    for k in range(8):
        part = f'{day}_{k}'
        path = paths/(part+ed+'.json')
        cache = paths/('pilot.npz' if (day,k)==ref.PILOT else part+'.npz')
        r = read(path)
        signed,source = ref.sealed(lab,day,k,stamp)
        require(r['signed']==stamp and r['directions']==digest(cache)
                and r['source']==canonical([digest(local.SOURCE),digest(local.h.SOURCE)])
                and signed['numerical'] and signed['check']['support'],'Signed directions and D')
        require(np.asarray(r['total']).shape==(24,8,13)
                and np.max(abs(np.asarray(r['base'])[:,:10]-signed['check']['values']))<1.e-10
                and np.max(abs(np.asarray(r['pinned'])[:,:,:10]))<1.e-10,'Unchanged controls')
        items.append(r)
        receipts.append([digest(path),source])
    return items,canonical(receipts)

def review(lab):
    stamp = ref.signature()
    source = fingerprints(FILES)
    by_day,hashes,grid = {},[],[]
    for ed in ('A','B'):
        truth = lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
        require(digest(truth)==read(old.spot.PUBLIC)['private'], 'Original market truth')
        for day in ref.NEW:
            raw,receipt = check_rows(lab,day,ed,stamp)
            marks = read(truth)[day]['actual']
            bound = {name:summary(raw,marks[name]) for name in ('close','settle')}
            t,x,v,_,_ = ref.case.load(lab,day,0,ed,ref.folder(lab),stamp)
            with ref.case.case.original.model.installed(t,'both'):
                detail = audit.audit(t,x,v)
            dr = np.asarray([r['total'] for r in raw]).reshape(8,3,8,8,13)
            effects = dr.sum(2).mean((0,2))
            g = dr[:,:,:,:,2].mean(3).transpose(0,2,1).reshape(-1,3)
            stock_upper = float(precise._peak(g).max())
            group = dict(bound=bound,effects=effects.tolist(),stock_slope_max=stock_upper,
                         checks=max(detail['checks'].values()),identity=detail['checks']['identity'],
                         binding=detail['binding_by_layer'],synthetic=detail['synthetic_toll'],
                         receipt=receipt)
            if ed=='A':
                by_day[day]=group
                hashes.append(receipt)
                grid.extend(raw)
            else:
                require(group==by_day[day],'Independent archives agree')
    require(fingerprints(FILES)==source, 'Unchanged sources')
    return dict(id=895,source=canonical(source),directions=canonical(hashes),
                counts=[len(grid),24*len(grid),len(grid)*8],
                maxima={k:max(row[k] for row in grid) for k in ('linear','error','steps')},
                cases=by_day,nonlinear_solves=0)

def verify(result):
    cfg = read(REG)
    require(cfg['id']==result['id']==895 and result['source']==canonical(fingerprints(FILES))
            and result['counts']==[16,384,128] and result['nonlinear_solves']==0,
            'H: derivatives around unchanged D, original dimensions')
    require(list(ref.NEW)==cfg['dates'] and list(local.STEPS)==cfg['steps']
            and cfg['gate']==.01 and cfg['equations']==1.e-8,'Fixed cases and step sizes')
    peak = result['maxima']
    require(0<=peak['error']<=1.e-10 and 0<=peak['steps']<1.e-6
            and 0<=peak['linear']<=local.TOL,'Local checks')
    for day in ref.NEW:
        row = result['cases'][day]
        require(np.asarray(row['effects']).shape==(3,13) and row['checks']<1.e-8
                and row['identity']<1.e-10 and row['synthetic']>0,'Original and independent controls')
        for mark in ('close','settle'):
            b = row['bound'][mark]
            require(b['negative'] < 0 and b['q_remaining']==(44 if day==ref.NEW[0] else 0),
                    'Sign and accepted production band')
            for name in flex.SETS:
                relaxed = b['free'][name]
                for typ in ('common','free','small'):
                    gap = b[typ][name]
                    require(-1.e-10<=gap['gap']<=1.e-7 and 0<=gap['possible']<=64
                            and 0<=relaxed['lo']<=gap['hi']+1.e-8
                            and gap['lo']<=gap['base']+1.e-8,'Original feasible zero loss')
            require(b['free']['pair_real']['possible']==0,'Local quantity and mark screen failed')
            if day==ref.NEW[0]:
                require(row['stock_slope_max']<0 and b['leg1']<.092 and b['leg2']<.089
                        and b['inventory']<.028,'Q-conditioned support check')
    return dict(id=895, counts=result['counts'], maxima=peak, decision='local_screen_failed')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda x:Path(x).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(not args.publish or args.lab is not None, 'Two private archives required')
    body = review(args.lab) if args.lab is not None else read(PUBLIC)
    print(verify(body))
    if args.publish:
        ref.save(PUBLIC,body)
