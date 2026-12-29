"""#788. Price the observed near-contract basis at the original D successor prices."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_kernel_inputs as data, dispatch_kernel_tilt as tilt,
               dispatch_gap_components as comp, dispatch_gap_review as prior)
from .record import ROOT, digest, read, require, write_json, fingerprints


support = comp.support
DAYS = support.DAYS
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_kernel_bound_20261229.json'
FILES = list(dict.fromkeys([*data.FILES,*tilt.FILES,*prior.FILES,prior.PUBLIC,Path(__file__).resolve()]))
MODES = ('quoted','cone','cv','hedge','both')
SCREENS = ('any','spot','physical')
BANDS = {'exact':0.,'width':tilt.BAND}


def signature():
    tilt.check()
    require(read(tilt.REG)['id']==788 and len(DAYS)==22,'Fixed pricing question')
    return support.canonical(fingerprints(FILES))


def point(s,quoted,industrial,weights,observed,width):
    """All inputs are divided by the common current spot within the address."""
    require(s.shape==weights.shape==(8,) and weights.min()>0. and
            abs(weights.sum()-1.)<=tilt.EPS and abs(s@weights-quoted)<=1.e-8
            and s.min()-tilt.EPS<=industrial[0]<quoted<industrial[1]<=s.max()+tilt.EPS
            and width in BANDS.values(),'Conditional valuations and fixed hedge signs')
    base = float(np.linalg.norm(8.*weights-1.)/np.sqrt(8.))
    lo,hi = np.exp(observed-width),np.exp(observed+width)
    outer = tilt.nearest(s,lo,hi)
    industrial_only = tilt.nearest(s,max(lo,industrial[0]),min(hi,industrial[1]))
    def within(projection):
        return bool(projection is not None and projection['cv']<=base+tilt.CAP)
    flags = dict(quoted=bool(lo-tilt.EPS<=quoted<=hi+tilt.EPS),cone=outer is not None,
                 cv=within(outer),hedge=industrial_only is not None,both=within(industrial_only))
    require(not flags['quoted'] or flags['both'],'Original weights remain feasible')
    require(not flags['both'] or flags['hedge'] and flags['cv'],'Nested pricing screens')
    gap = float(max(0.,observed-np.log(s.max()),np.log(s.min())-observed)-width)
    return dict(flags=flags,actual_cv=base,outer=outer,within_hedge=industrial_only,
                shortfall_bp=1.e4*max(0.,gap))


def samples(x):
    if not len(x):
        return dict(n=0)
    require(np.isfinite(x).all(),'Finite conditional projection diagnostics')
    return dict(n=len(x),minimum=float(np.min(x)),median=float(np.median(x)),maximum=float(np.max(x)))


def pooled(records,missing):
    ends = [support.month(d) for d in DAYS]
    report = {}
    for key in BANDS:
        item = {}
        panels = [records[d][key] for d in DAYS]
        obs = [v for rows in panels for v in rows]
        fits = [r for r in obs if r['outer'] is not None]
        item['isolation'] = dict(conditional_cv=samples([r['actual_cv'] for r in obs]),
            required_cv=samples([r['outer']['cv'] for r in fits]),
            zero_state=sum(r['outer']['zeros']>0 for r in fits),
            overshoot=samples([r['outer']['cv']/r['actual_cv'] for r in fits if r['actual_cv']>0.]),
            best_gap_bp=samples([min(v['shortfall_bp'] for v in rows) for rows in panels]),
            worst_gap_bp=samples([max(v['shortfall_bp'] for v in rows) for rows in panels]))
        for screen in SCREENS:
            table = {}
            for flag in MODES:
                events = [np.asarray(records[d]['screen'][screen]) &
                          np.array([r['flags'][flag] for r in records[d][key]],dtype=bool)
                          for d in DAYS]
                measure = comp.tally(events,ends)
                measure['weight'] = float(np.mean([a.mean() for a in events]))
                measure['old_positive'] = sum(bool(e.any()) for d,e in zip(DAYS,events) if d in missing)
                measure['all_addresses'] = sum(bool(e.all()) for e in events)
                table[flag] = measure
            item[screen] = table
        report[key] = item
    return report


def measure(y,old,z,values,weights):
    r = z['P2']/z['P'][:,None]
    n = len(r)
    comp.close(np.log(z['P']/z['P0']),old[:,0])
    comp.close(np.log(z['F']/z['P']),old[:,3])
    comp.close(np.log(z['Q']/z['Q0']),old[:,1])
    comp.close(np.log(z['S']/z['S0']),old[:,2])
    require(values.shape==(n,3) and weights.shape==(n,8,3)
            and n in (64,512) and np.isfinite(values).all() and np.isfinite(weights).all(),
            'No skipped hedgers or addresses')
    close = np.abs(old-y)<=tilt.BAND
    out = dict(screen=dict(any=[True]*n,spot=(close[:,0]&(np.sign(y[0])==np.sign(old[:,0]))).tolist(),
                           physical=close[:,:3].all(1).tolist()))
    for mode,w in BANDS.items():
        out[mode] = [point(r[i],z['F'][i]/z['P'][i],values[i,[0,1]]/z['P'][i],
                           weights[i,:,2],y[3],w) for i in range(n)]
    return out

def verify(report):
    require(report['id']==788 and report['source']==signature()
            and len(bytes.fromhex(report['archive']))==32,'Verified source and private record')
    q = report['summary']
    for mode in BANDS:
        dist = q[mode]['isolation']
        require(dist['conditional_cv']['n']==1856 and
                dist['required_cv']['n']==q[mode]['any']['cone']['addresses'] and
                0<=dist['zero_state']<=dist['required_cv']['n'] and
                dist['best_gap_bp']['n']==dist['worst_gap_bp']['n']==22,'All bound diagnostics')
        for screen in SCREENS:
            s = q[mode][screen]
            for key in MODES:
                d = s[key]
                require(0<=d['shared']<=d['months']<=min(22,d['addresses']) and
                        0<=d['all_addresses']<=d['months'] and
                        0<=d['old_positive']<=min(d['months'],6) and 0.<=d['weight']<=1.,
                        'Conditional and calendar counts')
                for k,v in d.items():
                    require(v<=q['width'][screen][key][k] and v<=q[mode]['any'][key][k],
                            'Band and physical subsets')
            for k in s['cone']:
                for arm in ('cv','hedge'):
                    require(s['quoted'][k]<=s['both'][k]<=s[arm][k]<=s['cone'][k],
                            'Nested discount bounds')
    return {m:[q[m]['any'][k]['months'] for k in MODES] for m in BANDS}


def save(file,a):
    if not file.exists():
        write_json(file,a)
    require(read(file)==a,'Retain identical audit')


def run(lab,edition,publish):
    folder = lab/'kernel788'
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT)
            and edition in ('A','B') and (not publish or edition=='B'),'Private matched editions')
    source = signature()
    control = read(prior.PUBLIC)
    prior.verify(control)
    path = lab/'review783'/f'details{edition}.json'
    require(digest(path)==control['details'],'Signed timing and risk decomposition')
    missing = read(path)['prices']['strict_dates']
    market = comp.forecast.load(lab.parent.parent,edition)
    require(market['dates']==DAYS and len(set(missing))==6,'Original months and controls')
    rows = {}
    for i,(d,z,values,w) in enumerate(data.load(lab.parent.parent,lab,edition)):
        require(d==DAYS[i] and d not in rows,'Original month order')
        rows[d] = measure(market['actual'][i],market['branches'][i],z,values,w)
    require(list(rows)==list(DAYS) and signature()==source,'No missing checks or signature change')
    details = folder/f'details{edition}.json'
    save(details,rows)
    result = dict(id=788,source=source,archive=digest(details),summary=pooled(rows,missing))
    print(verify(result))
    save(folder/f'summary{edition}.json',result)
    if edition=='B':
        require(digest(folder/'detailsA.json')==result['archive']
                and read(folder/'summaryA.json')==result,'Independent sources agree')
    if publish:
        save(PUBLIC,result)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    if args.lab is None:
        require(not args.edition and not args.publish,'Portable bound')
        print(verify(read(PUBLIC)))
    else:
        run(**vars(args))
