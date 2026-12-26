"""#515. Extend a fixed subset of the certified #489 roots by one month.

The paired root is validated independently, including both collateral signs.
There is no on-the-fly adjustment at any price, measurement or successor.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from . import (delivery_closure_verify as cv, delivery_signed_audit as audit,
               delivery_signed_contrast as contrast, delivery_leaf_check as speed)
from .record import (ROOT, check_hashes, digest, fingerprints, private_directory, read,
                     require, write_json)

reg = ROOT/'references/lc_evidence_delivery_horizon_signs_20261226.json'
a,b,r = cv.a,cv.b,cv.r
FILES = list(dict.fromkeys([*cv.FILES,*audit.FILES,*contrast.FILES,*speed.FILES,reg,Path(__file__).resolve()]))
D = 5


def ordered(info):
    ranks = read(reg)['ranks']
    require(ranks==[1,13,26] and len(info)==26 and
            sum(len(z['dates']) for z in info.values())==27 and
            all(0.<z['amount']<np.inf for z in info.values()),'All anchors and the shared balance')
    order = sorted(info,key=lambda k:(info[k]['amount'],k))
    return [(rank,order[rank-1]) for rank in ranks]


def seed(t,src,item,month,j,index):
    row = index['ledger'][month]
    require(row['dates']==item['dates'],'Identical real opening dates')
    step = row['attempt']
    if step is None:
        return None
    event, = [v for v in index['events'] if (v['month'],v['attempt'])==(month,step)]
    folder = a.group(src,t.ix,t.mode,j)/month/step
    require(event['stamp']==digest(folder/'audit.json'),'Verified root stamp')
    note,u = a.load(t,folder,item['amount'],2*j+1,1.,event['previous'])
    require(note['passed'] and row['artifact']==note['artifact']==event['artifact'],'Seed witness')
    return b.states(t,u),u,note['artifact']


def certificate(t,base):
    verdict = base/f'叶端加速对照{t.ix}{t.mode}'/'audit.json'
    q = read(verdict)
    check_hashes(q,speed.FILES)
    require(q['leaves']==32768 and q['identical'] is True and q['origin']==t.origin and
            q['ix']==t.ix and q['mode']==t.mode,'Independent all-leaf comparison')
    return digest(verdict)


def trial(t,dest,stamp,origin):
    private_directory(dest)
    result = dict(**stamp,passed=False,reason='missing_four')
    if origin is not None:
        result['reason'] = 'no_acceptance'
        t.trace = []
        try:
            t.s = a.root(t,stamp['amount'],stamp['branch'],1.)
            with np.errstate(all='raise',under='ignore'):
                guess = [z.copy() for z in origin[1]]
                if stamp.get('leaf_check'):
                    with speed.accelerated(t) as counters:
                        x,v = t.correct(D,guess)
                    result['speed'] = counters
                else:
                    x,v = t.correct(D,guess)
            result['artifact'] = a.s.deep.snapshot(dest/'solution.npz',x,v)
            result['checks'] = audit.test(t,x,v,stamp['amount'],stamp['branch'])
            if all(z['passed'] for z in result['checks']):
                result.update(passed=True,reason='accepted')
        except (ValueError,RuntimeWarning,ArithmeticError,np.linalg.LinAlgError,AssertionError) as ex:
            result.update(reason='error',failure=type(ex).__name__,detail=str(ex)[:200])
        result['trace'] = t.trace
    write_json(dest/'audit.json',result)
    return result


def replay(t,dest,stamp,origin,independent):
    note = read(dest/'audit.json')
    require({k:note[k] for k in stamp}==stamp and
            (note['reason']=='accepted')==note['passed'] and
            (note['reason']=='missing_four')==(origin is None),'Fixed attempt')
    archive = dest/'solution.npz'
    require(archive.is_file()==('artifact' in note),'No suppressed artifact')
    if not archive.exists():
        require(not note['passed'] and note['reason'] in ('missing_four','error'),'No missing tree')
        return note,None
    require(digest(archive)==note['artifact'],'Tree hash')
    t.s = a.root(t,stamp['amount'],stamp['branch'],1.)
    with np.load(archive,allow_pickle=False) as z:
        require(set(z.files)=={c+str(k) for c in 'xv' for k in range(D+1)},'No substituted layers')
        x,v = [[z[c+str(k)] for k in range(D+1)] for c in 'xv']
    for y,z in zip(b.states(t,v),x,strict=True):
        cv.rr.close(y,z,1.e-11)
    if note['reason']=='error':
        require('failure' in note and not note['passed'],'Errors remain failures')
        return note,None
    require(len(note['checks'])==2 and note['passed']==all(z['passed'] for z in note['checks']) and
            note['trace'][-1]['limit']==note['checks'][0]['limit'],'Both roots and final iterate')
    if independent:
        require(audit.test(t,x,v,stamp['amount'],stamp['branch'])==note['checks'],
                'Frozen tree must pass both original inspections')
    if not note['passed']:
        return note,None
    comparisons = {}
    for date in stamp['dates']:
        layer = int(date=='2026-03')
        comparisons[date] = contrast.compare(t,*origin[:2],x,v,layer)
    return note,comparisons


def run(study,base,dest,ix,mode,action):
    require(action in ('run','resume','read','verify') and not dest.resolve().is_relative_to(ROOT),
            'Private transfer only')
    v = 'B' if action=='verify' else 'A'
    t,info,src,indices,stamp = cv.sol.inputs(study,base,v,ix,mode)
    t.depth = D
    proof = certificate(t,base)
    folder = b.group(dest,ix,mode,D)
    require(not folder.resolve().is_relative_to(ROOT) and (action!='run' or not folder.exists()),
            'Fresh solve path')
    inputs = fingerprints(FILES)
    cases = []
    for rank,month in ordered(info):
        item = info[month]
        for j in range(8):
            branch = 2*j+1
            where = folder/('rank'+str(rank))/('pair'+str(j))
            require(not where.resolve().is_relative_to(ROOT),'Private solution')
            init = seed(t,src,item,month,j,indices[j])
            source = dict(rank=rank,month=month,dates=item['dates'],branch=branch,ix=ix,mode=mode,
                          parent=None if init is None else init[2],depth=D,amount=item['amount'],
                          sha256_lf=inputs,rule=stamp['actual_rule'],policy=t.artifact,leaf_check=proof)
            if action=='run' or (action=='resume' and not (where/'audit.json').exists()):
                note = trial(t,where,source,init)
                pairs = None
            else:
                note,pairs = replay(t,where,source,init,action=='verify')
            record = dict(rank=rank,pair=j,reason=note['reason'],receipt=digest(where/'audit.json'))
            if action in ('read','verify'):
                record['contrasts'] = pairs
            cases.append(record)
            print(action,ix,mode,rank,j,note['reason'],flush=True)
    expected = {folder/('rank'+str(c['rank']))/('pair'+str(c['pair']))/'audit.json' for c in cases}
    require(len(expected)==24 and set(folder.rglob('audit.json'))==expected and
            inputs==fingerprints(FILES),'All attempted roots')
    if action in ('read','verify'):
        index = read(folder/'index.json')
        check_hashes(index,FILES)
        require(index['cases']==[{k:v for k,v in c.items() if k!='contrasts'} for c in cases],
                'Same solve and readback')
        public = dict(sha256_lf=inputs,index=digest(folder/'index.json'),cases=cases)
        write_json(folder/('replay'+v+'.json'),public)
    else:
        index = dict(sha256_lf=inputs,cases=cases)
        if not (folder/'index.json').exists():
            write_json(folder/'index.json',index)
        require(index==read(folder/'index.json'),'No archive overwrite')


def reconcile(dest,ix,mode):
    folder = b.group(dest,ix,mode,D)
    left,right = [read(folder/('replay'+v+'.json')) for v in 'AB']
    check_hashes(left,FILES)
    require(left==right and left['index']==digest(folder/'index.json') and
            [(v['rank'],v['pair']) for v in left['cases']]==[(k,j) for k in (1,13,26) for j in range(8)],
            'All ranked trials in both signed replays')
    for obj in left['cases']:
        where = folder/('rank'+str(obj['rank']))/('pair'+str(obj['pair']))
        note = read(where/'audit.json')
        require(obj['receipt']==digest(where/'audit.json') and
                (obj['contrasts'] is not None)==note['passed'] and
                (note['ix'],note['mode'])==(ix,mode),'Frozen report')
        if 'artifact' in note:
            require(note['artifact']==digest(where/'solution.npz'),'Archive unchanged')
    print(ix,mode,dict(Counter(z['reason'] for z in left['cases'])))
    return left


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('study','base','dest'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--ix',choices=(1,3),type=int,required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--action',choices=('run','resume','read','verify','compare'),required=True)
    args = cli.parse_args()
    if args.action=='compare':
        reconcile(args.dest,args.ix,args.mode)
    else:
        run(**vars(args))
