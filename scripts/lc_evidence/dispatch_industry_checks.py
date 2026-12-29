"""#826–827. Challenge the calendar spreads and the high-dimensional industrial baseline."""
import argparse
from pathlib import Path

from . import (dispatch_industry_basis as basis,dispatch_industry_review as review,
               dispatch_industry_match as matched,dispatch_industry_projection as proj)
from .record import ROOT,VERIFY,read,digest,fingerprints,require

FILES = list(dict.fromkeys([*matched.FILES,*proj.FILES,*review.FILES,*review.PUBLIC,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_checks.py']))
PUBLIC = [VERIFY/r.name for r in (matched.REG,proj.REG)]


def signature():
    return basis.canonical(fingerprints(FILES))


def check_panel(v):
    for k in matched.METRICS:
        diff = v['methods']['D'][k]-v['methods']['A'][k]
        require(abs(diff-v['difference'][k])<matched.EPS and
                (v['leave_one'][k]['range'][0]<=matched.EPS)==(v['leave_one'][k]['failures']>0),
                'Loss difference and stability')
    c = v['contrast']
    require(max(abs(z-v['difference']['mse']) for z in
                (c['r2']-c['twice_ru'],c['mean_bias']+c['centered'],c['extra_mse']))<matched.EPS,
            'Active versus same-code contribution')
    return all(v['difference'][k]>matched.EPS and v['leave_one'][k]['range'][0]>matched.EPS
               for k in matched.METRICS)


def score(a):
    flags = []
    require(a['coverage']==dict(targets=22,addresses=1856,bracket=12,same_codes=22,omitted=0),
            'All historical observations')
    for field in matched.MARKS:
        for name,n in matched.WINDOWS.items():
            v = a['panels'][field][name]
            require(v['n']==n and check_panel(v)==v['A_over_D'],'Paired judgements')
            if name in ('all_22','last_14'):
                flags.append(v['A_over_D'])
    require(all(flags)==a['A_over_D']==(a['verdict']=='A'),'Both original windows and both marks')
    return a['verdict']


def identify(s):
    f = review.compare_spans({k:v['reduced'] for k,v in s.items()})
    verdict = {}
    for name,parts in f.items():
        gains = []
        for k in review.PREFIX:
            v = s[k]['blocks'][name]
            require(set(v)=={'base','demand','ore','both'} and all(
                max(b['errors'].values())<=proj.TOL and
                abs(b['delta2']+b['cross']-b['mse_gap'])<=proj.TOL
                for b in v.values()),'Reconstructed seasonal block')
            gains.append(min(v['both']['mae_gap'],v['both']['mse_gap'])>matched.EPS)
        verdict[name] = dict(smaller_both=all(gains),terms=parts,
                             restored=[t for t,u in parts.items() if all(gains) and u['transfer']])
    return verdict


def compute(lab):
    code = signature()
    home = basis.folder(lab)
    packets = list(map(read,review.PUBLIC))
    review.verify(packets)
    spans,receipts = {},{}
    for end in review.PREFIX:
        batch = []
        for e in 'AB':
            v,c,w = basis.levels(lab,e)
            path = home/f'run{end}{e}.json'
            require(w['inputs']==packets[0]['inputs'] and digest(path)==packets[0]['private'][end],
                    'Prior signed scores')
            detail,public = proj.compute(v,c,int(end),read(path)['dynamics'],packets[0]['spans'][end])
            f = home/f'projection{end}{e}.json'
            basis.seal(f,detail)
            batch.append((public,digest(f)))
        require(batch[0]==batch[1],'Independent calendar projections')
        spans[end],receipts[end] = batch[0]
    b = dict(id=827,code=code,spans=spans,private=receipts,joint=identify(spans))
    batch = []
    for e in 'AB':
        detail,public = matched.compute(lab,e)
        f = home/f'matched{e}.json'
        basis.seal(f,detail)
        batch.append(dict(id=826,code=code,private=digest(f),**public))
    require(batch[0]==batch[1] and code==signature(),'Independent same-code histories')
    for name,packet in zip(('matched','projection'),[batch[0],b],strict=True):
        basis.seal(home/f'{name}_summary.json',packet)
    return batch[0],b


def verify(data):
    a,b = data
    require((a['id'],b['id'])==(826,827) and a['code']==b['code']==signature()
            and b['joint']==identify(b['spans'])
            and all(len(bytes.fromhex(v))==32 for v in [a['private'],*b['private'].values()]),'Full checks')
    flags = list(b['joint'].values())
    return dict(matched=score(a),improved=sum(v['smaller_both'] for v in flags),
                stable=sum(w['stable'] for v in flags for w in v['terms'].values()),
                transfer=sum(w['transfer'] for v in flags for w in v['terms'].values()),
                restored=sum(len(v['restored']) for v in flags))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Dual archives required')
    body = compute(a.lab) if a.lab else list(map(read,PUBLIC))
    print(verify(body))
    if a.publish:
        for path,info in zip(PUBLIC,body,strict=True):
            basis.seal(path,info)
