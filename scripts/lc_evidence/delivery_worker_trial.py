"""#598. Can a single correction rescue a rejected trial at its original step size?"""
import argparse
import json
from pathlib import Path
import numpy as np

from . import delivery_worker_direction as h, delivery_worker_corrector as fix
from .record import ROOT, read, require, fingerprints, check_hashes, private_directory, write_json

REG = ROOT/'references/lc_evidence_delivery_worker_trial_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_trial_20261226.json'
FILES = list(dict.fromkeys([*h.FILES,*fix.FILES,REG,Path(__file__).resolve()]))
p = read(REG)
d,w,gate = h.d,h.w,h.gate
MODES = ('twice','fixed')
KEYS = ('cases','arithmetic','predictor_pass','corrected_pass','numerical','decreased_peak',
        'halved_peak','lower_merit_than_predictor','rescue','lost','direction_ok')


def flags(initial,pred,final,alpha,first,second,ok):
    proposed = d.rule(initial,pred,first,alpha)
    corrected = d.rule(initial,final,second,alpha)
    return dict(cases=1,arithmetic=0,predictor_pass=int(proposed),corrected_pass=int(corrected),
                numerical=int(final['limit']<=w.RAW),decreased_peak=int(final['limit']<initial['limit']),
                halved_peak=int(final['limit']<=initial['limit']/2.),
                lower_merit_than_predictor=int(final['squares']<pred['squares']),
                rescue=int(corrected and not proposed),lost=int(proposed and not corrected),
                direction_ok=int(ok))


def trial(t,x,v,init,raw,delta,alpha):
    X,V = t.trial(x,v,delta,alpha)
    pred = d.measure(t,X,V)
    target = [(1.-alpha)*a for a in raw]
    update = fix.correction(t,X,V,target)
    step = h.p['derivative_step']
    probe = h.rows(t,*t.trial([a.astype(complex) for a in X],V,update,1j*step))
    require(all(np.isfinite(a).all() for a in probe),'All trial derivatives finite')
    peak = float(max(np.max(abs(a.imag/step+a.real-b)) for a,b in zip(probe,target,strict=True)))
    reference = max(max(pred['score']),max(init['score']))
    Z,U = t.trial(X,V,update,1.)
    detail = d.measure(t,Z,U)
    return flags(init,pred,detail,alpha,h.step_size(v,V),h.step_size(v,U),
                 peak<=h.p['direction_relative']*reference)


def inspect(t,seed,trace):
    x,v = t.init(4,[a.copy() for a in seed])
    init = d.measure(t,x,v)
    gate.same(init,{k:trace[0][k] for k in init})
    raw = h.rows(t,x,v)
    update = t.eliminate(x,v)
    scales = (2.*trace[1]['alpha'],p['fraction'])
    require(0.<scales[0]<scales[1]==1./128,'Two distinct larger trial sizes')
    result = {}
    for name,alpha in zip(MODES,scales,strict=True):
        try:
            z = trial(t,x,v,init,raw,update,alpha)
        except (ArithmeticError,RuntimeWarning,np.linalg.LinAlgError):
            z = dict(dict.fromkeys(KEYS,0),cases=1,arithmetic=1)
        validate(z,1)
        result[name] = z
    return result


def validate(z,n):
    require(set(z)==set(KEYS) and n==z['cases'] and all(type(q) is int and 0<=q<=n for q in z.values())
            and all(z[k]<=n-z['arithmetic'] for k in KEYS[2:]) and
            z['halved_peak']<=z['decreased_peak'] and z['lost']<=z['predictor_pass']
            and z['rescue']<=n-z['arithmetic']-z['predictor_pass'] and
            z['predictor_pass']+z['rescue']==z['corrected_pass']+z['lost'],
            'Keep all original trials and failures')


def study(base,i,m,edition):
    t,source,stamp,_,_ = w.src.prepare(base,i,m,edition)
    for lane in (0,1):
        old,prior,_ = d.extension.folders(base,i,m,lane)
        require(read(prior/'index.json')['history']==stamp,'Same #582 start')
        folder = d.folder(base,i,m,lane)
        for item in read(folder/'certified'/'index.json')['items']:
            day,k = item['day'],item['pair']
            rec,_ = gate.receipt(folder/day/f'pair{k}'/'audit.json',item['receipt'])
            key,_,v = source(day,k)
            path = old/day/f'pair{k}'
            a,_ = w.src.load(t,path,key,False)
            require(key['sign']==rec['sign'] and w.key_for(key,a,path)['seed']==rec['seed'],
                    'Unchanged rejected pair and direct seed')
            seed = w.arrays(path/'direct.npz',rec['seed'])[1] if rec['seed'] else v
            t.s = w.src.root(t,key,1.)
            with w.kkt.installed(t), np.errstate(all='raise',under='ignore'):
                yield inspect(t,seed,rec['trace'])


def segment(base,name,run):
    require(name in gate.RULES and base.is_dir() and not base.is_relative_to(ROOT),'Separate signed archive')
    i,m = gate.RULES[name]
    src = read(h.previous.PUBLIC)
    h.previous.portable(src)
    expected = src['groups'][name]
    gate.same(h.previous.summarize(base,i,m),expected)
    path = base/'修正试步598'/name
    require(path.resolve().is_relative_to(base),'No redirection')
    n = expected['cases']
    proof = fingerprints(FILES)
    if not n:
        return []
    if run:
        private_directory(path)
    out = []
    for edition in 'AB':
        receipt = path/(edition+'.json')
        if run:
            rows = []
            for row in study(base,i,m,edition):
                rows.append(row)
                print(name,edition,len(rows),flush=True)
            require(proof==fingerprints(FILES),'Frozen code')
            write_json(receipt,dict(edition=edition,rule=name,sha256_lf=proof,checks=rows))
        data = read(receipt)
        checks = data['checks']
        gate.same(data,dict(edition=edition,rule=name,sha256_lf=proof,checks=checks))
        require(len(checks)==n,'One predeclared comparison for each #582 failure')
        for row in checks:
            require(set(row)==set(MODES),'Both comparisons')
            for z in row.values():
                validate(z,1)
        out.append(checks)
    gate.same(*out)
    return out[0]


def portable(q):
    check_hashes(q,FILES)
    src = read(h.previous.PUBLIC)
    h.previous.portable(src)
    n = sum(g['cases'] for g in src['groups'].values())
    require(q['id']==p['id']==598 and set(q)=={'id','sha256_lf','counts'} and
            set(q['counts'])==set(MODES),'One trial and one correction per step size')
    for z in q['counts'].values():
        validate(z,n)
    require(q['counts']['twice']['predictor_pass']==0,'Previous rejected step')


def release(base):
    proof = fingerprints(FILES)
    rows = [r for k in gate.RULES for r in segment(Path(base).resolve(),k,False)]
    q = dict(id=598,sha256_lf=proof,counts={m:{k:sum(r[m][k] for r in rows) for k in KEYS} for m in MODES})
    portable(q)
    return q


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',type=Path)
    parser.add_argument('--rule',choices=list(gate.RULES))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if args.rule:
        require(args.base and not args.check,'Fresh private trial only')
        segment(args.base.resolve(),args.rule,True)
    else:
        require(args.base or args.check,'Authorized archive or portable check required')
        q = release(args.base) if args.base else read(PUBLIC)
        portable(q)
        if args.check:
            gate.same(q,read(PUBLIC))
            print('Verified #598','authorized' if args.base else 'portable')
        else:
            print(json.dumps(q,indent=2,allow_nan=False))
