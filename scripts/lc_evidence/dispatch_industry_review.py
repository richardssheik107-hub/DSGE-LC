"""#823–824 Dual historical prefixes. Run 55 before 69 and do not backfill missing scores."""
import argparse
from pathlib import Path

from . import (dispatch_industry_basis as basis,
               dispatch_industry_dynamics as dyn,
               dispatch_industry_placebo as timing)
from .record import ROOT, VERIFY, read, digest, require, fingerprints

FILES = list(dict.fromkeys([*basis.FILES,*basis.PUBLIC,*dyn.FILES,*timing.FILES,
                           Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_placebo.py',
                           ROOT/'tests/test_lc_dispatch_industry_review.py']))
PUBLIC = [VERIFY/k.name for k in (dyn.REG,timing.REG)]
PREFIX = ('55','69')


def signature():
    return basis.canonical(fingerprints(FILES))


def classify(a,b,term):
    i = dyn.TERMS.index(term)
    omit = dyn.TERMS[1-i]
    windows = (a,b)
    main = [s['lags']['1'] for s in windows]
    stable = (all(m['ok'] for m in main) and all(s['stability'][term]['stable'] for s in windows)
              and (main[0]['slope'][i]>0)==(main[1]['slope'][i]>0))
    flags = {k:all(s['window']['ok'] and s['window']['vs'][k]['improved'] for s in windows)
             for k in ('zero','base',omit)}
    return dict(stable=stable,better_than=flags,transfer=stable and all(flags.values()))


def compare_spans(spans):
    a,b = (spans[k] for k in PREFIX)
    expected = {k+'_'+d for k in dyn.Y for d in dyn.D}
    require(set(a)==set(b)==expected,'All registered route and price targets')
    shared = {label:{term:classify(a[label],b[label],term) for term in dyn.TERMS}
              for label in sorted(expected)}
    for end,train,held in ((55,33,19),(69,52,14)):
        for case in spans[str(end)].values():
            w = case['window']
            require(w['train']==train and w['n']==held and
                    all(l['n']==end-3 for l in case['lags'].values()),'No gap or overlap in scores')
            if w['ok']:
                for rule,z in w['vs'].items():
                    require(z['improved']==(min(z['mae_gain'],z['mse_gain'],
                                               *z['delete_mae'],*z['delete_mse'])>dyn.EPS)
                            and abs(z['mse_gain']-w['loss'][rule]['mse']+w['loss']['both']['mse'])<dyn.EPS,
                            'Both losses, including single deletion')
    return shared


def compare_dates(spans):
    cells = {}
    for route in ('relative','sc_salt'):
        for proxy in dyn.D:
            for basis_name in ('real','nominal'):
                pair = [spans[s]['cases'][route][proxy][basis_name] for s in PREFIX]
                for z in pair:
                    require(z['passed']==(z['original']['passed'] and not z['failed_deletions']),
                            'Full and all block removals')
                cells['_'.join((route,proxy,basis_name))] = dict(
                    original=all(x['original']['passed'] for x in pair), robust=all(x['passed'] for x in pair))
    return cells


def timing_extract(data):
    brief = {}
    for route,proxies in data['cases'].items():
        brief[route] = {}
        for proxy,prices in proxies.items():
            brief[route][proxy] = {}
            for field,case in prices.items():
                d = case['deletions']
                brief[route][proxy][field] = dict(
                    **{k:v for k,v in case.items() if k!='deletions'},
                    failed_deletions=[k for k,v in d.items() if not v['passed']],
                    blocks={k:[v['status'],v['passed'],v['magnitude_gaps']] for k,v in d.items()})
    return dict(data,cases=brief)


def compute(lab,end):
    require(end in (55,69),'Only registered dates')
    home = basis.folder(lab)
    pre = list(map(read,basis.PUBLIC))
    basis.verify(pre)
    code = signature()
    if end==69:
        x,y = (read(home/f'summary55{e}.json') for e in 'AB')
        require(x==y and x['code']==code and x['inputs']==pre[0]['inputs'] and
                x['private']==digest(home/'run55A.json')==digest(home/'run55B.json'),'Earlier span first')
    for edition in 'AB':
        a,c,proof = basis.levels(lab,edition)
        require(dict(**proof,code=basis.signature())==pre[0] and read(home/f'basis{edition}.json')==pre,
                'No data substitution')
        sub = {k:v[:end].copy() for k,v in a.items()}
        cal = {m:c[m] for m in sub['month']}
        tape,main = dyn.analyse(sub,cal,end)
        indices,placebo = timing.compare(sub,cal,end)
        f = home/f'run{end}{edition}.json'
        basis.seal(f,dict(dynamics=tape,timing=placebo,indices=indices))
        basis.seal(home/f'summary{end}{edition}.json',
                   dict(dynamics=main,timing=timing_extract(placebo),code=code,inputs=pre[0]['inputs'],
                        private=digest(f)))
    summaries = [read(home/f'summary{end}{e}.json') for e in 'AB']
    require(summaries[0]==summaries[1] and code==signature(),'Exact two-archive comparison')
    if end==55:
        return None
    spans = {'55':x,'69':summaries[0]}
    out = []
    for k,topic,criterion in [(823,'dynamics',compare_spans),(824,'timing',compare_dates)]:
        block = {s:v[topic] for s,v in spans.items()}
        out.append(dict(id=k,code=code,inputs=pre[0]['inputs'],spans=block,joint=criterion(block),
                        private={s:v['private'] for s,v in spans.items()}))
    return out


def verify(data):
    a,b = data
    require((a['id'],b['id'])==(823,824) and a['code']==b['code']==signature() and
            a['inputs']==b['inputs']==read(basis.PUBLIC[0])['inputs'] and a['private']==b['private']
            and all(len(bytes.fromhex(a['private'][s]))==32 for s in PREFIX)
            and a['joint']==compare_spans(a['spans']) and b['joint']==compare_dates(b['spans'])
            and all(b['spans'][s]['targets']==int(s)-4 for s in PREFIX),'Dual-span verification')
    flags = [v for z in a['joint'].values() for v in z.values()]
    return dict(stable=sum(x['stable'] for x in flags),transfer=sum(x['transfer'] for x in flags),
                tested=len(flags),timing=b['joint'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--levels',type=int,choices=(55,69))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.levels is None) and (not a.publish or a.levels==69),'Ordered dual input')
    body = compute(a.lab,a.levels) if a.lab else list(map(read,PUBLIC))
    if body is not None:
        print(verify(body))
        if a.publish:
            for file,packet in zip(PUBLIC,body,strict=True):
                basis.seal(file,packet)
    else:
        print('Original 55 levels sealed in A and B.')
