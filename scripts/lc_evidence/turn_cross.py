"""Replay each of C's six failed switch visits at decimal precision under both rules."""
from pathlib import Path
import argparse
import numpy as np

from . import turn_replay as replay, turn_precision as prior
from .record import VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read, require, write_json

FILES = list(dict.fromkeys([*prior.FILES,*replay.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_turn_cross_20261220.json'
PLAN = replay.PLAN
DATES = {(964,5,66),(964,6,66),(965,6,68),(1013,5,68),(1013,6,67),(1013,6,68)}
RAW = PLAN['raw']


def trace(path,design,arm,event,signs,which,m):
    k = ('switch' if which=='C' else 'known')+f'{arm:02d}_0_{event:04d}'
    root = path/k
    a = read(root/'audit.json')
    require(a['spec']['weights']==design['weights'] and a['history']==digest(root/'history.npz') and
            a['bad']==digest(root/'failures.json'),'Frozen tape')
    if which=='C':
        require(read(path/'index.json')['parts'][k]==a,'Evidence')
    with np.load(root/'history.npz') as v:
        cols = list(v['fields'])
        matrix = v['data']
        require(np.array_equal(v['seq'],signs) and matrix.shape==(66,len(cols)) and
                all(np.isfinite(matrix[:,i]).all() for i,n in enumerate(cols) if n!='independent'),'History')
    xyz = matrix[:,[cols.index(f'state{j}') for j in range(m.ns)]]
    return xyz,matrix[:,cols.index('raw_max')],matrix[:,cols.index('accepted')],digest(root/'audit.json')


def check(models,engines,paths,key,details):
    event,arm,h = key
    result = dict(event=event,arm=arm,h=h)
    for rule,m in models.items():
        for route,(x,peaks,accepted,sha) in paths.items():
            stats,eq,_,_,tr,_ = prior.sm.scalar(m,m.unpack_state(x[h-3]))
            decimal,future = engines[rule].check(tr,60)
            eb = eq[prior.sm.I_EULER]
            e = float(decimal['e35'])
            require(len(future)==16 and len(eq)==431 and abs(eb-e)<2e-13
                    and max(decimal[k] for k in ('control_gap','state_gap','future_gap'))<2e-13,
                    'Independent price, consumption, transition and industrial Euler')
            peak = max(map(abs,eq.values()))
            if rule==route:
                require(abs(peak-peaks[h-3])<2e-13 and stats['passed']==bool(accepted[h-3]),
                        'Original trace')
                result[rule+'_archive'] = sha
                result[rule+'_peak'] = peak
                result[rule+'_passed'] = stats['passed']
            result[rule+route] = e
            result[rule+route+'_gap'] = abs(e-eb)
            details.append(dict(event=event,arm=arm,h=h,rule=rule,path=route,
                                state=x[h-3].tolist(),**decimal))
    a,b,c,d = (result[k] for k in ('CC','DC','CD','DD'))
    result['rule'],result['state'] = prior.split(a,b,c,d)
    return result


def validate(rec):
    check_hashes(rec,FILES)
    require(rec['C']==PLAN['C_policy'] and rec['D']!=rec['C'] and rec['digits']==60
            and len(rec['data'])==6 and {(x['event'],x['arm'],x['h']) for x in rec['data']}==DATES,
            'Six C rejections')
    for x in rec['data']:
        require(not x['C_passed'] and abs(x['CC'])>RAW and x['C_peak']>RAW and
                x['D_passed']==(x['D_peak']<=RAW) and abs(x['DD'])<=x['D_peak']+2e-13 and
                max(x[k+'_gap'] for k in ('CC','CD','DC','DD'))<2e-13,'Matched conditions')
        a,b = prior.split(*(x[k] for k in ('CC','DC','CD','DD')))
        require(abs(x['rule']-a)<1e-16 and abs(x['state']-b)<1e-16,'Two orderings')
    return rec


def run(base,lab,out):
    sig = fingerprints(FILES)
    c,v = replay.new.trainer.grid.trainer.load(base,lab)
    d,w = replay.new.trainer.load(base,lab)
    models = {'C':c,'D':d}
    engines = {k:prior.high.Reprice(m) for k,m in models.items()}
    target = lab/'转向重解/验证'
    design = read(target/'design.json')
    check_hashes(design,replay.FILES)
    require(design['weights']==w['weights'] and design['freeze']==digest(lab/'转向训练/freeze.json'),
            'D source')
    cases,details,seen = [],[],set()
    for _,k,_,_,tape in replay.historical():
        directory = lab/('切换末端' if k==1013 else '扩展重解/验证')
        require(digest(directory/'index.json')==PLAN['C_tail' if k==1013 else 'C_joint'],'C evidence')
        for i in range(7):
            paths = {'C':trace(directory,v,i,k,tape,'C',c),'D':trace(target,w,i,k,tape,'D',d)}
            for h in (np.flatnonzero(paths['C'][2]==0)+3).tolist():
                seen.add((k,i,h))
                cases.append(check(models,engines,paths,(k,i,h),details))
    require(seen==DATES and sig==fingerprints(FILES),'Archive coverage')
    rec = validate(dict(sha256_lf=sig,C=v['weights'],D=w['weights'],digits=60,data=cases))
    return finish(private_directory(out),rec,{'cross.csv':details})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base','lab','out'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--publish',action='store_true')
    args = vars(p.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Complete scope')
        res = run(**args)
        if publish:
            write_json(OUT,res)
    else:
        require(not publish,'Full run required')
        res = validate(read(OUT))
    print([(a['event'],a['arm'],a['h'],a['CC'],a['DD']) for a in res['data']])
