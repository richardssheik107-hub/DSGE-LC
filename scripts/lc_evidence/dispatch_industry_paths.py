"""#833–834. Positivity of common and independent construction histories.

Every path is conditional on a particular reading of a reported denominator.
A feasible path is not an equilibrium, a plant history, or a recovered lag.
"""
import argparse
from pathlib import Path

import numpy as np
from . import (dispatch_industry_scale as scale,dispatch_industry_cohorts as cohorts,
               dispatch_industry_direct as direct)
from .record import ROOT,VERIFY,read,require,digest,fingerprints

basis = scale.basis
FILES = list(dict.fromkeys([*scale.FILES,scale.PUBLIC,*cohorts.FILES,*direct.FILES,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_paths.py',
                            ROOT/'tests/test_lc_dispatch_industry_direct.py']))
PUBLIC = [VERIFY/r.name for r in (cohorts.REG,direct.REG)]
LABELS = ('common',*scale.NAMES)
WIDE = ('printed','wide')


def signature():
    require(tuple(read(k)['id'] for k in (cohorts.REG,direct.REG))==(833,834),'Proxy and direct tests')
    return basis.canonical(fingerprints(FILES))


def valid(v):
    if not v['ok']:
        return False
    require(0<=v['lower']<=v['upper'] and 0<=v['gap']<=cohorts.WIDTH
            and abs(v['upper']-v['lower']-v['gap'])<=1.e-12
            and v['upper']+cohorts.TOL>=v['floor']
            and 0<=min(v['primal'],v['dual'],v['recursion'])
            and max(v['primal'],v['dual'],v['recursion'])<=cohorts.TOL,
            'Signed lower certificate, upper witness, and physical survival floor')
    require((v['zero_feasible'] is True and v['upper']==0. and v['separation'] is None)
            or (v['zero_feasible'] is False and v['separation']>0.),
            'Zero support requires direct test')
    return True


def solve_set(lo,hi,params,prior):
    private,public = {},{}
    for i,name in enumerate(LABELS[:lo.shape[1]+1]):
        sl = slice(None) if not i else slice(i-1,i)
        prior_name = name if i else 'surviving'
        detail,brief = cohorts.solve(lo[:,sl],hi[:,sl],params)
        brief['floor'] = prior[prior_name]['e']
        brief['uncertified_attempts'] = len(detail['unresolved'])
        if valid(brief) and i and public['common']['ok']:
            require(brief['lower']<=public['common']['upper']+cohorts.TOL,'Independent stock relaxes common')
        private[name],public[name] = detail,brief
    return private,public


def reported(lab,params):
    old = read(scale.PUBLIC)
    scale.verify(old)
    tables,proof = scale.tables.load(lab)
    require(proof==old['source'],'Same three-route vintages')
    raw,brief = {},{}
    for key,values in tables.items():
        raw[key],brief[key] = {},{}
        for mode in scale.MODES:
            raw[key][mode],brief[key][mode] = {},{}
            for width in WIDE:
                lo,hi = scale.tables.limits(values,mode,scale.WIDTHS[width])
                prev = old['spans'][key][mode][width]
                result,summary = solve_set(lo,hi,params,prev)
                raw[key][mode][width],brief[key][mode][width] = result,summary
            for name in LABELS:
                x,y = [brief[key][mode][w][name] for w in WIDE]
                require(not (x['ok'] and y['ok']) or y['lower']<=x['upper']+cohorts.TOL,
                        'Wider observation boxes do not tighten a bound')
    return raw,brief


def direct_panel(lab,edition,params):
    tables,proof = direct.load(lab.parent.parent,edition)
    require(set(tables)=={'full25','main21'},'Direct capacity layers')
    raw,brief = {},{}
    for key,v in tables.items():
        raw[key],brief[key] = {},{}
        for mode in scale.MODES:
            den = np.asarray(v['days'])[:,None] if mode=='day' else 1.
            lo,hi = np.asarray(v['lo'])/den,np.asarray(v['hi'])/den
            r,g = scale.challenge(lo,hi,v['month'],params[0])
            details,status = solve_set(lo,hi,params,g)
            raw[key][mode] = dict(cycle=r,cohorts=details)
            brief[key][mode] = dict(cycle=g,cohorts=status)
    return raw,dict(source=proof,spans=brief)


def compute(lab):
    code = signature()
    params = cohorts.parameters()
    home = basis.folder(lab)
    raw,brief = reported(lab,params)
    file = home/'construction.json'
    basis.seal(file,raw)
    report = dict(id=833,code=code,private=digest(file),spans=brief)
    basis.seal(home/'construction_public.json',report)
    batch = []
    for edition in 'AB':
        detail,summary = direct_panel(lab,edition,params)
        f = home/f'statistical{edition}.json'
        basis.seal(f,detail)
        batch.append(dict(id=834,code=code,private=digest(f),**summary))
    require(batch[0]==batch[1] and signature()==code,'Direct-gauge editions and inputs')
    basis.seal(home/'statistical_public.json',batch[0])
    return report,batch[0]


def verify(data):
    a,b = data
    require((a['id'],b['id'])==(833,834) and a['code']==b['code']==signature()
            and all(len(bytes.fromhex(r['private']))==32 for r in data),'Paired scope')
    old = read(scale.PUBLIC)
    all_cells = []
    def check(table,n,r,prior):
        require(set(table)==set(LABELS[:r+1]),'All routes')
        for key,v in table.items():
            require((v['months'],v['routes'])==(n,r if key=='common' else 1)
                    and v['floor']==prior['surviving' if key=='common' else key]['e'],'Prior floor')
            all_cells.append((v,valid(v)))
    for key,n in scale.WINDOWS.items():
        for mode in scale.MODES:
            for w in WIDE:
                check(a['spans'][key][mode][w],n,3,old['spans'][key][mode][w])
    for key,n in [('full25',25),('main21',21)]:
        for mode in scale.MODES:
            s = b['spans'][key][mode]
            check(s['cohorts'],n,2,s['cycle'])
    require(len(all_cells)==108,'Every outcome preserved')
    return dict(complete=sum(ok for v,ok in all_cells),total=len(all_cells),
                supported=sum(ok and v['zero_feasible'] for v,ok in all_cells),
                calls=sum(v['lp_calls'] for v,ok in all_cells),
                unresolved_attempts=sum(v['uncertified_attempts'] for v,ok in all_cells))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Private signed inputs required')
    packets = compute(a.lab) if a.lab else list(map(read,PUBLIC))
    print(verify(packets))
    if a.publish:
        for path,info in zip(PUBLIC,packets,strict=True):
            basis.seal(path,info)
