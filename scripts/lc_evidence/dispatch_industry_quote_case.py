"""One prior-quote D opening. Only run() may start a correction, never on a #780 archive.

The caller binds its own registration, code, and FILES in stamp. A run stores the
unchanged #780 direct attempt. A separate B verification seals the verdict.
load() reads a sealed pair and never writes. The warm start is the historical D
solution, so this conditional comparison does not certify real-time availability.
"""
from math import log
from pathlib import Path
import re

import numpy as np

from . import (dispatch_quote_report as report, dispatch_v2_reference as ref,
               delivery_memory_inputs as signals, delivery_memory_local as local)
from .record import ROOT, digest, fingerprints, read, require, write_json

case = report.case
rows = case.effect.source
dated = case.direct.pilot.inputs
ARCHIVED = ('2024-10','2025-05','2026-03')
CANDIDATES = ('2025-10','2025-12','2026-01','2026-02','2026-04','2026-05','2026-06')
FILES = list(dict.fromkeys([*report.FILES,report.PUBLIC,*ref.FILES,ref.PUBLIC,*signals.FILES,
                            *local.FILES,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_quote_case.py']))


def signature():
    require(ARCHIVED==case.DAYS and not set(ARCHIVED)&set(CANDIDATES)
            and set(ARCHIVED+CANDIDATES)<=set(rows.DAYS) and signals.RANK==10,
            'Fixed prior-quote cases')
    return case.canonical(fingerprints(FILES))


def _path(lab,day,k,edition,folder,stamp,action):
    require(type(k) is int and k in range(8) and edition in ('A','B')
            and day in ARCHIVED+CANDIDATES and action in ('load','run','verify'),
            'Only the listed signed openings and complete pairs')
    lab = Path(lab).resolve()
    require(not lab.is_relative_to(ROOT),'Private archive required')
    legacy = lab/'quote780'
    if day in ARCHIVED:
        require(action=='load' and folder is stamp is None,'The three #780 cases are read-only')
        home = legacy
    else:
        require(folder is not None and type(stamp) is str and re.fullmatch('[0-9a-f]{64}',stamp),
                'New registered batch and caller signature required')
        home = Path(folder).resolve()
        require(home!=lab and home.is_relative_to(lab) and not home.is_relative_to(legacy.resolve()),
                'Separate private batch under lab')
    path = home/day/f'pair{k}'
    require(path.resolve()==path and path.is_relative_to(lab),'Unaliased pair directory')
    return path


def quote_delta(slope,gap,radii):
    """One scalar target, two normalized coordinates. No other target or tie-break input."""
    a,b = np.asarray(slope,float),np.asarray(radii,float)
    require(a.shape==b.shape==(2,) and np.isfinite([a,b]).all() and (b>0).all()
            and np.ndim(gap)==0 and np.isfinite(gap),'Finite two-coordinate quotation problem')
    radius = rows.box.vector(b)
    line = tuple(r*v for r,v in zip(radius,rows.box.vector(a),strict=True))
    low,high,_ = rows.segment(line,gap)
    nearest = rows.nearest(low,high,rows.ZERO)
    chosen = rows.prior.box.choose(np.asarray(line,float),float(gap))
    rows.prior.same(chosen,rows.box.floats(nearest))
    return rows.physical(chosen,radius)


def _premium(study,day,edition):
    prior = signals.curve.src.shift(day,-1)
    strip = signals.signed(study,edition,signals.curve_receipt,'曲线','strip.csv')
    selected = [q for q in strip if q['month']==prior and int(q['rank'])==signals.RANK]
    require(len(selected)==1 and selected[0]['day'][:7]==prior
            and selected[0]['code1']==signals.curve.name(day,0),'Original tenth-session LC delivery')
    z = selected[0]
    signals.positive(z['vol1'])
    signals.positive(z['interest1'])
    return log(signals.positive(z['close1'])/signals.positive(z['spot']))


def _proposal(base,day,edition):
    # #544 reads the older issuance for physical opening quantities. The
    # historical target bulletin date affects the calendar, not this scalar fit.
    t,news,_,stamp = local.setup(base,1,'near',edition)
    mean,J = local.collect(base/'开盘切线557',stamp,news)[day]
    m = t.m
    rho,cost = m.p.shock_persistence[:2]
    a,b = m.primitive[:2]
    radius = [(rho*m.now+m.later)*a,cost*b]
    delta = quote_delta(J[1],_premium(base.parent,day,edition)-mean[1],radius)
    return t,news,delta


def _confirm(lab,edition,day,key,delta):
    # Read only the old and single-row projections, after forming the new
    # control from #557 and the signed curve. No tangent outcomes or scores.
    body = read(case.effect.PUBLIC)
    case.effect.verify(body)
    p = lab/'effect779'/f'panel{edition}.npz'
    require(digest(p)==body['private'],'Unchanged archived input transforms')
    i = rows.DAYS.index(day)
    with np.load(p,allow_pickle=False) as a:
        require(a['input_quote'][i].tolist()==delta and a['input_joint'][i].tolist()==key['delta'],
                'Independent quote calculation and original D displacement')


def _reference(lab,day,k,edition):
    base,root = (lab.parent.parent/n for n in ('交付与存量_20261226','交付与货权_20261227'))
    t,news,delta = _proposal(base,day,edition)
    dated.source.clock._support(t)
    home = root/'runs607/both/i1_near'/f'lane{k%4}'
    path = home/day/f'pair{k}'
    record = read(path/'audit.json')
    last = record['steps'][-1]
    month,horizon = dated.source.market.market.opening(day)
    j = horizon-1
    seal = dict(id=607,arm='both',rule='i1_near',day=day,pair=k,sign=2*k+1,month=month,
                layer=j,source=record['source'],audit=digest(path/'audit.json'),tree=last['sha'],
                step=last['label'],index=digest(home/'index.json'),review=digest(home/'review.json'))
    # Authenticate the selected tree via the complete #816 receipt catalogue.
    # Other model arrays, #780 trials and solver traces are not loaded.
    released = read(ref.PUBLIC)
    ref.verify(released)
    directory = ref.private(lab)/edition
    receipts = [read(ref.path(directory,d,u)/'audit.json') for d,u in ref.PAIRS]
    require(ref.canonical(receipts)==released['reference'] and
            receipts[ref.PAIRS.index((day,k))]['inputs']['seal']==ref.canonical(seal),
            'Same #816 signed controls and #571 source')
    key = dated._key(base,day,k,j,seal)
    item = news[month]
    require((key['ratio'],key['cover'],j)==(item['ratio'],item['cover'],item['layers'][day]+1),
            'Actual earlier plan, stock and target clock')
    _confirm(lab,edition,day,key,delta)
    audit,tree = case.original.replay(t,path,'both',key,seal['source'],False)
    dated.source.clock._accepted(audit,key,seal['source'])
    require(audit==record and tree is not None,'Original D seed')
    dated._check(t,*tree,key)
    return t,tree,key,delta,seal


def _review(t,solution,key,trial,header,sha):
    checks = []
    if solution is not None:
        try:
            checks = case.original.screen.verify(t,*solution,key)
        except case.direct.ERRORS as error:
            return dict(input=header,trial=sha,checks=[],passed=False,error=type(error).__name__)
    signs = [key['sign'],key['sign']-1]
    ok = bool(trial['numerical'] is True and [r['sign'] for r in checks]==signs and
              all(r['passed'] is True and r['fraction']==1. and r['branches']==9360 and
                  0<=r['limit']<=1.e-8 and not r['failed'] and not r['bad'] for r in checks))
    return dict(input=header,trial=sha,checks=checks,passed=ok)


def _process(lab,day,k,edition,folder,stamp,action):
    lab = Path(lab).resolve()
    path = _path(lab,day,k,edition,folder,stamp,action)
    code = signature()
    legacy = day in ARCHIVED
    if legacy:
        public = read(report.PUBLIC)
        report.verify(public)
        detail = path.parents[1]/f'details{edition}.json'
        require(digest(detail)==public['archive'] and
                read(detail)[f'{day}.{k}']==digest(path/'verify.json'),'Signed #780 individual receipt')
    t,(x,v),key,delta,seal = _reference(lab,day,k,edition)
    j = key['layer']
    with case.original.model.installed(t,'both'),case.direct.pilot.tangent.parallel._single_thread(),\
            np.errstate(all='raise',under='ignore'):
        t.s = x[0][0].copy()
        require(t.measure(x,v)['limit']<=1.e-8,'Original D residual')
        faces = case.direct.pilot.obs.faces(t,x,v)
        t.s,updated = case.revised(t,x,key,(key['delta'],delta))
        opening = t.s.copy()
        header = dict(id=780 if legacy else 'industry_quote_case',source=case.signature() if legacy else stamp,
                      origin=seal,delta=delta,layer=j)
        if not legacy:
            header['adapter'] = code
        init,trialfile,reviewfile = (path/name for name in ('registration.json','trial.json','verify.json'))
        if action=='run' and not init.exists():
            require(not path.exists() or not any(path.iterdir()),'Unused pair directory')
            write_json(init,header)
        require(read(init)==header,'Same source, batch and inherited intervention')
        if action=='run' and not trialfile.exists():
            require(not reviewfile.exists() and not (path/'tree.npz').exists(),
                    'Incomplete saved attempt cannot be overwritten')
            trial = case.direct.attempt(t,path,v,j,opening,faces)
            require(signature()==code,'Stable direct correction')
            write_json(trialfile,trial)
        trial = read(trialfile)
        solution = case.direct.replay(t,path,trial,v,j,opening,faces)
        if action=='run':
            return trial
        review = _review(t,solution,updated,trial,header,digest(trialfile))
        require(signature()==code and read(init)==header,'Stable replay')
        if action=='verify':
            case.direct.retained(reviewfile,review)
            return review
        require(read(reviewfile)==review,'Exact B-verdict readback')
    t.s = opening
    X,V = solution if review['passed'] else (None,None)
    return t,X,V,updated,review


def run(lab,day,k,folder,stamp):
    """Explicit A-only attempt for one new opening. Never rerun a retained trial."""
    return _process(lab,day,k,'A',folder,stamp,'run')


def verify(lab,day,k,folder,stamp):
    """Independently replay B, including both collateral signs. Never correct a tree."""
    return _process(lab,day,k,'B',folder,stamp,'verify')


def load(lab,day,k,edition,folder=None,stamp=None):
    """Read only, returning uninstalled t with t.s set, X,V or None,None, updated key and B review."""
    return _process(lab,day,k,edition,folder,stamp,'load')
