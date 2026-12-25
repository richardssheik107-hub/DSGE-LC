"""#466. Check direct paired losses at fixed reporting conventions, without refitting."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import live_custody_range as cr
from .record import (ROOT, VERIFY, read, rows, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_custody_checks_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*cr.FILES,cr.OUT,DOC,Path(__file__).resolve()]
m = cr.channels.sb.m
FLAGS = m.STATES
RATIOS = [0.,.25,.5,.75,1.]
TARGETS = {'pair':[1,6],'all':list(range(7))}
MARGIN = m.CFG['witness']


def inputs(study,version):
    ref = cr.validate(read(cr.OUT))
    names,r,pred,moves,_ = cr.mb.data(study,version)
    ledger = rows(study/'实据校核_20261225'/('客户调查'+version)/'curves.csv',
                  ref['local_sha256']['curves.csv'])
    source = m.s.load(study,version)
    months = np.array([m.s.LEVELS.index(t) for t in m.s.T[:12]])
    end = source[4][2]
    p = r.copy()
    adjusted = end[months]-end[months-1]-r[1]
    p[[1,3]] += adjusted
    lookup = {(row['name'],int(row['step'])):[float(row['m'+str(i)]) for i in range(12)]
              for row in ledger}
    require(len(lookup)==len(ledger)==len(names)*(2*cr.N+1),'Every grid observation')
    curves = np.array([[lookup[name,int(2*cr.N*x)] for name in names] for x in RATIOS])
    cr.equal(curves[-1],pred[:,:,1])
    return names,r,p,pred,moves,curves


def worst(base,d,move,w,a,ix,changes):
    """Maximize paired loss differences, including the common production benchmark."""
    value = m.direct(base,d,move,w,a)
    slopes = -2.*a*((w@d)@changes)
    slopes[[i for i,k in enumerate(ix) if k not in (1,3)]] = 0.
    den = np.square(base).sum(1)
    return value+np.maximum(slopes,0.).sum(1)/den


def verify_dates(base,d,h,w,a,targets,changes,maximum):
    # All moving scores have the same inventory revision. Check the worst shared
    # physical month ends directly, without varying a month twice.
    row = targets.index(1)
    choose = (w@d[row]@changes<0.).astype(float)
    actual = base.copy()
    for i,target in enumerate(targets):
        if target in (1,3):
            actual[i] += changes@choose
    residual = actual-a*(w@h)
    diff = ((residual-a*(w@d))**2-residual**2).sum(1)/np.square(base).sum(1)
    cr.equal(maximum,diff)


def check(pair,inputs,dates,scale):
    last,prorated,d,h,changes = inputs
    keys = TARGETS[pair]
    r,p,d,h = [a[keys] for a in [last,prorated,d,h]]
    proof = []
    for clock,target in [('last',r),('proportional',p)]:
        data = (target,d,h)
        item = dict(scale=scale,clock=clock,**m.classify(data,scale=='flexible'))
        m.verify(item,data)
        both = robust = False
        if item['status']=='feasible':
            w = np.array(json.loads(item['weights']))
            a = item['alpha']
            both = all(np.max(m.direct(v,d,h,w,a))< -MARGIN for v in (r,p))
            maximum = worst(r,d,h,w,a,keys,changes)
            verify_dates(r,d,h,w,a,keys,changes,maximum)
            robust = max(maximum)< -MARGIN
            # A different positive normalization may alter a strict numerical margin.
            if robust:
                require(all(m.direct(v,d,h,w,a).max()<0. for v in [r,p]),'Same directions')
        proof.append(dict(**dates,targets=pair,**item,both=bool(both),all_dates=bool(robust)))
    require(not (any(v['status']=='excluded' for v in proof) and
                 any(v['both'] or v['all_dates'] for v in proof)),'No contradictory proof')
    return proof


def run(study,version):
    names,r,p,pred,moves,curves = inputs(study,version)
    records = []
    for scope,scale,mapping in product(cr.mb.SETS,cr.mb.SCALES,['smm','both']):
        mask = np.asarray([scope=='all' or k.endswith('_6_3') for k in names])
        for ratio,stock in zip(RATIOS,curves,strict=True):
            # At full customer inclusion both measurement maps coincide.
            if mapping=='both' and ratio==1.:
                continue
            d,h = cr.mb.arrays(names,pred,scope)
            rows_ = [1,3] if mapping=='smm' else [0,1,2,3]
            d[rows_] = stock[mask]
            for target in TARGETS:
                records.extend(check(target,(r,p,d,h,moves),dict(scope=scope,mapping=mapping,
                                      ratio=ratio),scale))
    groups = {}
    for scope,scale,target in product(cr.mb.SETS,cr.mb.SCALES,TARGETS):
        observed = [z for z in records if (z['scope'],z['scale'],z['targets'])==(scope,scale,target)]
        key = '_'.join((scope,scale,target))
        panels = {}
        for mapping in ['smm','both']:
            items = [v for v in observed if v['mapping']==mapping]
            labels = {}
            for a,b in zip(items[::2],items[1::2],strict=True):
                require(a['ratio']==b['ratio'] and (a['clock'],b['clock'])==('last','proportional'),
                        'Same grid and calendar order')
                labels[str(a['ratio'])] = [a['status'],b['status'],a['both'] or b['both'],
                                            a['all_dates'] or b['all_dates']]
            panels[mapping] = labels
        groups[key] = panels
    return dict(sha256_lf=fingerprints(FILES),categories=groups,totals=m.counts(records)),{
                    'checks.csv':records}


def validate(report):
    check_hashes(report,FILES)
    cr.validate(read(cr.OUT))
    require(list(report['categories'])==['_'.join(x) for x in product(
            cr.mb.SETS,cr.mb.SCALES,TARGETS)],'All groups')
    outcomes = []
    for name,group in report['categories'].items():
        require(list(group)==['smm','both'],'Measurement mapping')
        for mapping,grid in group.items():
            require(list(grid)==[str(x) for x in (RATIOS if mapping=='smm' else RATIOS[:-1])],
                    'Fixed conventions')
            for ratio,(a,b,both,robust) in grid.items():
                require(a in FLAGS and b in FLAGS and isinstance(both,bool) and isinstance(robust,bool),
                        'Fixed clocks and separate robustness')
                if both or robust:
                    require('excluded' not in (a,b) and 'feasible' in (a,b),'Direct witness')
                if ratio=='1.0':
                    require(a==b=='excluded','Preserve original conclusion')
                if name.endswith('_all'):
                    first = report['categories'][name[:-3]+'pair'][mapping][ratio]
                    require(not any(x=='excluded' and y=='feasible' for x,y in zip(first[:2],[a,b])),
                            'Nested targets')
                outcomes.extend([a,b])
    require([outcomes.count(k) for k in FLAGS]==report['totals'] and len(outcomes)==144,'Total checks')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Protected output')
    result,tables = run(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
