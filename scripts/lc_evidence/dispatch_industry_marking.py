"""#829. One realized price change per date, condition on existing D and the same expiries."""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_industry_issue as issue,dispatch_industry_match as matched,
               dispatch_industry_checks as previous,dispatch_industry_reprice as loss)
from .record import ROOT,VERIFY,digest,fingerprints,read,require

basis = issue.basis
FILES = list(dict.fromkeys([*issue.FILES,issue.PUBLIC,*matched.FILES,previous.PUBLIC[0],
                            *loss.FILES,ROOT/'tests/test_lc_dispatch_industry_reprice.py',
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_marking.py']))
PUBLIC = VERIFY/loss.REG.name


def signature():
    require(read(loss.REG)['id']==829 and read(issue.PUBLIC)['passed'] and
            loss.EPS==matched.EPS==issue.third.EPS,'Original trading calendar and numerical checks')
    return basis.canonical(fingerprints(FILES))


def parents(lab,edition):
    src = basis.folder(lab)/f'third{edition}.npz'
    q = read(issue.PUBLIC)
    require(issue.verify(q)[0] and read(src.with_suffix('.json'))==q and digest(src)==q['private'],
            'Use only supported three-leg ledger')
    with np.load(src,allow_pickle=False) as data:
        z = {k:data[k] for k in data.files}
    require(all(q[k]==v for k,v in issue.certify(z).items()),'All parent supports')
    return issue.groups(z)


def components(groups,days):
    mean = lambda k:np.array([groups[d][k].mean() for d in days],float)
    a,y,r,j = [mean(k) for k in ('a','u','risk','jensen')]
    require(np.max(abs(y-r-j))<loss.EPS,'Physical weights and decomposition')
    return dict(mean_opening=float(a.mean()),mean_revaluation=float(y.mean()),
                mean_discount=float(r.mean()),mean_jensen=float(j.mean()),
                rms_revaluation=float(np.sqrt(np.mean(y**2))),rms_discount=float(np.sqrt(np.mean(r**2))),
                rms_jensen=float(np.sqrt(np.mean(j**2))),cross=float(2*np.mean(r*j)),
                largest_revaluation=float(abs(y).max()))


def compute(lab,edition):
    code = signature()
    home = basis.folder(lab)
    g = parents(lab,edition)
    model,_,curves,_,_ = matched._archives(lab,edition)
    detail,out = loss.evaluate(matched.DATES,g,curves['records']['10'],model)
    pieces = {label:components(g,days) for label,days in loss.WINDOWS.items()}
    f = home/f'repricing{edition}.json'
    basis.seal(f,detail)
    q = dict(id=829,private=digest(f),code=code,components=pieces,**out)
    basis.seal(home/f'marking{edition}.json',q)
    require(signature()==code,'Repricing inputs unchanged')
    if edition=='B':
        require(read(home/'markingA.json')==q,'Independent A and B valuation rows')
    return q


def check(z,n):
    require(z['expected']==n and z['n']+z['coverage']['omitted']==n,'Missing events still counted')
    status = {}
    for k,v in z['gates'].items():
        passed = (z['n']==n and z['differences'].get(k,np.inf)<-loss.EPS and
                  v['deletion_failures']==0 and v['deletion_range'][1]<-loss.EPS)
        require(passed==v['passed'],'Omit both incident pairs')
        status[k] = passed
    return all(v for k,v in status.items() if k.startswith('point_')),all(
        v for k,v in status.items() if k.startswith('crps_'))


def verify(q):
    require(q['id']==829 and signature()==q['code'] and len(bytes.fromhex(q['private']))==32 and
            q['model_mean_identity_max']<=loss.EPS and not q['sign_duplicates_scored'] and q['retrospective']
            and [sum(a[k] for a in q['parent_layers'].values())
                 for k in ('months','parents','physical_addresses')]==[22,232,1856],'One conditional law per month')
    prior = read(previous.PUBLIC[0])
    point,dist = [],[]
    for label,span in loss.WINDOWS.items():
        c = q['components'][label]
        require(abs(c['mean_discount']+c['mean_jensen']-c['mean_revaluation'])<=loss.EPS and
                abs(c['rms_discount']**2+c['rms_jensen']**2+c['cross']-c['rms_revaluation']**2)<=loss.EPS,
                'Average and second moment, sorted by parent first')
        for mark in loss.MARKS:
            z = q['marks'][mark][label]
            a,b = check(z,len(span))
            original = prior['panels'][mark][label.replace('2025_09','821')]['methods']
            if z['n']==len(span):
                s = z['decomposition']
                require(sum(z['support']['counts'].values())==len(span)
                        and abs(s['opening_squared']+s['revaluation_squared']+s['twice_cross']
                                -original['D']['mse'])<=loss.EPS
                        and all(abs(z['point']['no_change'][k]-original['A'][k])<=loss.EPS for k in matched.METRICS)
                        and abs(z['crps']['point_mean']['mean']-z['point']['model_change']['mae'])<=loss.EPS,
                        'Recover #826 same-code and original conditional levels')
            if label in ('all_22','last_14'):
                require(z['deletion_count']==(24 if label=='all_22' else 15),'Natural calendar endpoints')
                point.append(a)
                dist.append(b)
    require(q['point_passed']==all(point) and q['distribution_passed']==all(dist)
            and q['passed']==(all(point) and all(dist)),'Two marks and two primary windows')
    return q['point_passed'],q['distribution_passed'],q['components']['all_22']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'Dual inputs')
    packet = compute(a.lab,a.edition) if a.lab else read(PUBLIC)
    print(verify(packet))
    if a.publish:
        basis.seal(PUBLIC,packet)
