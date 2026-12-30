"""Portable, aggregate-only report. The price panel is loaded after numerical qualification."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import (dispatch_dual_verify as replay, dispatch_dual_linear as linear,
               dispatch_forecast_score as score, dispatch_hours_marks as quotes,
               dispatch_support_repricing as opening)
from .record import ROOT, VERIFY, read, fingerprints, digest, require, write_json

run = replay.run
REG = run.model.REG
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*replay.FILES,*linear.ref.FILES,Path(linear.__file__),*quotes.FILES,
                            *score.FILES,*opening.FILES,Path(__file__).resolve()]))
BAND = .01
EPS = 1.e-10
LABELS = ('price','quantity','plant','basis','near','far')


def score_one(x,y):
    x,y = np.asarray(x,float),np.asarray(y,float)
    require(x.shape in ((8,6),(64,6)) and y.shape==(6,) and np.isfinite(x).all() and
            np.isfinite(y).all(), 'One mark, all branches, same parent history')
    result = score.metrics(x[:,:4],y[:4],np.zeros(4))
    error = x-y
    ok = abs(error)<=BAND
    same = np.sign(x[:,:4])==np.sign(y[:4])
    four = (same&ok[:,:4]).all(1)
    physical = (same[:,1:3]&ok[:,1:3]).all(1)
    strip = ok[:,4:].all(1)
    energy = np.linalg.norm(error[:,:4],axis=1).mean()
    energy -= np.linalg.norm(x[:,None,:4]-x[None,:,:4],axis=2).mean()/2
    require(abs(result['energy']-energy)<=EPS and abs(result['probability']-four.mean())<=EPS,
            'Independent vector distance and paired directions')
    return dict(n=len(x),energy=float(energy),mae_center=abs(error.mean(0)[:4]).tolist(),
                common=float(np.mean(error[:,4:].mean(1)**2)),four=int(four.sum()),
                directions=int(same.all(1).sum()),physical=int(physical.sum()),legs=int(strip.sum()),
                quantity_plant_legs=int((physical&strip).sum()),six=int((four&strip).sum()),
                relaxed=float(abs(error[:,[1,2,4,5]]).max(1).min()-BAND))


def gate(primary):
    require(set(primary)==set(run.PRIMARY),'No omitted control or pressure month')
    if any(item is None for item in primary.values()):
        return dict(available=False,expand=False)
    keep = improve = True
    hits = {m:0 for m in quotes.MARKS}
    for day,item in primary.items():
        for m in hits:
            a,b = item['original'][m],item['dual'][m]
            require(a['n']==b['n']==8, 'First pair only')
            keep &= b['energy']<=a['energy'] and b['mae_center'][2]<=a['mae_center'][2]
            if day=='2026-01':
                improve &= b['common']<a['common']
            hits[m] += b['quantity_plant_legs']
    return dict(available=True,preserved=keep,pressure=improve,hits=hits,
                expand=bool(keep and improve and min(hits.values())>0))


def entry(pair,f,m):
    """Exact sup-norm displacement bound for two entering log quotes. Identity only."""
    lo,hi = opening.price_ranges(f,m,np.asarray(pair),False)
    p = f[0]
    return float(max(0.,lo-p-BAND,p-BAND-hi,(lo-hi)/2.))


def case(day,doc,j,truth):
    if not doc['numerical'] or not all(doc[a][str(j)]['financial'] for a in ('dual','original')):
        return None
    month = run.DIAGNOSTIC[j-1] if day in run.DIAGNOSTIC else day
    body = {}
    for arm in ('original','dual'):
        row = doc[arm][str(j)]
        out = {m:score_one(row['rows'],truth[month][m][0]) for m in quotes.MARKS}
        if day in run.DIAGNOSTIC and j==1:
            z = row['books'][0]['opening']
            pair = np.log([z['H'][0]/z['P'][0],z['J'][0]/z['P'][0]])
            out['entry'] = {m:entry(pair,*(truth[d][m][0] for d in run.DIAGNOSTIC)) for m in quotes.MARKS}
        body[arm] = out
    mat = np.asarray(doc['dual'][str(j)]['material'])
    prior = np.asarray(doc['dual'][str(j)]['prior'])
    net = mat[:,10]/prior
    group = net>run.T
    ratio = mat[group,11]
    body['buyer'] = dict(positive=int(group.sum()),peak=float(net.max()),
                        positive_ratio=[float(ratio.min()),float(ratio.max())] if len(ratio) else None,
                        flex_held=int((mat[:,7]>run.T).sum()),contract_held=int((mat[:,8]>run.T).sum()))
    return body


def prechecks(lab):
    home = lab/'下游双库存_20261230'
    prof = read(home/'marginal'/'checkA.json')
    require(prof==read(home/'marginal'/'checkB.json') and
            prof['source']==run.canonical(fingerprints(run.margin.FILES)) and
            all(prof['panel']==digest(home/'marginal'/f'detail{e}.npy') for e in 'AB'),
            'Joint marginal tables agree')
    a = read(home/'linear'/'linear997A.json')
    require(a==read(home/'linear'/'linear997B.json') and
            a['model']==digest(Path(run.model.__file__),True),'Signed dual derivatives')
    return prof,a


def check_signs(doc,day):
    require([q['sign'] for q in doc['checks']]==[1,0] and
            all(q['fraction']==1. and q['passed'] and not q['failed'] and not q['bad']
                and q['branches']==9360 and q['limit']<=run.T for q in doc['checks']),
            'Two different original signs and no omitted numerical failure')
    for arm in ('original','dual'):
        for j in replay.layers(day):
            row = doc[arm][str(j)]
            books = row['books']
            require([b['collateral_sign'] for b in books]==[1,-1] and
                    all(b['j']==j and len(b['supported'])==8**j and
                        b['passed']==all(b['supported']) for b in books) and
                    row['financial']==all(b['passed'] for b in books),
                    'Two signed pricing books on the same history')
    require(doc['financial']==all(doc[k][str(doc['input']['layer'])]['financial']
                                  for k in ('original','dual')), 'Frozen financial qualification')


def summary(lab):
    prof,test = prechecks(lab)
    code = run.canonical(fingerprints(FILES))
    docs, paths, rows, history = {}, [], [], []
    for d in run.DAYS:
        loc = run.folder(lab,d)
        doc = read(loc/'verify.json')
        info = doc['input']
        require(info['source']==run.signature() and info['day']==d and info['lane']==0 and
                doc['source']==run.canonical(fingerprints(replay.FILES)) and
                tuple(doc['labels'])==LABELS and tuple(doc['material'])==replay.MATERIAL and
                doc['solve']==digest(loc/'solve.json'),'Sealed audit and original branch')
        report,selected = run.step.load(loc,info)
        require(report['initial']==digest(loc/'initial.json') and
                report['achieved']==doc['achieved'], 'Signed diagnostic and all attempts')
        history.extend(read(loc/f'level{i:02d}.json') for i in range(len(report['levels'])))
        if doc['numerical']:
            require(report['achieved']==1 and selected[1]==doc['policy'] and len(doc['checks'])==2 and
                    all(a['branches']==9360 and a['passed'] and a['limit']<=run.T
                        for a in doc['checks']), 'All native signs and frozen policy')
            check_signs(doc,d)
            rows.extend(doc['checks'])
        docs[d] = doc
        paths.append(digest(loc/'verify.json'))
    _,truth,seals = quotes.archive(lab,'A')
    _,truth2,seals2 = quotes.archive(lab,'B')
    for d in run.DAYS:
        for m in quotes.MARKS:
            quotes.same(truth[d][m][0],truth2[d][m][0],'Same six real targets in both archives')
    primary = {d:case(d,docs[d],1,truth) for d in run.PRIMARY}
    extra = {d:{month:case(d,docs[d],j,truth) for j,month in enumerate(run.DIAGNOSTIC,1)}
             for d in run.DIAGNOSTIC}
    status = {d:dict(numerical=q['numerical'],financial=q['financial'],achieved=q['achieved'],
                     policy=q.get('policy'),initial=q['input']['control']) for d,q in docs.items()}
    clocks = {k:sum(s['timers'][k] for s in history) for k in ('direction','residual','trial')}
    return dict(id=997,source=code,private=run.canonical(paths),observations=run.canonical([seals,seals2]),
                diagnostics=extra,primary=primary,decision=gate(primary),status=status,
                original=prof,derivatives=test,edges=sum(q['branches'] for q in rows),
                peak=max((q['limit'] for q in rows),default=None),
                attempts=len(history),failed=sum(not q['passing'] for q in history),
                accepted_steps=sum(max(0,len(q.get('trace',[]))-1) for q in history),
                seconds=sum(q['seconds'] for q in history),timers=clocks)


def verify(body):
    require(body['id']==997 and body['source']==run.canonical(fingerprints(FILES))
            and body['decision']==gate(body['primary']) and set(body['status'])==set(run.DAYS)
            and set(body['diagnostics'])==set(run.DIAGNOSTIC)
            and body['attempts']>=4 and body['failed']>=0 and body['seconds']>0.,
            'Four registered pilots, firm decision and source signature')
    verify_rows = sum(v['numerical'] for v in body['status'].values())
    require(body['edges']==18720*verify_rows and (not verify_rows or body['peak']<=run.T),
            'Full condition audit')
    for d,v in body['status'].items():
        require(v['financial']<=v['numerical']<=(v['achieved']==1.) and
                (not v['numerical'] or len(bytes.fromhex(v['policy']))==32), 'No partial pass')
        if d in run.PRIMARY:
            require(v['financial']==(body['primary'][d] is not None),'No post-selection')
    for k,n in (('all',102960),('target',1856),('parent',232)):
        r = body['original']['groups'][k]
        require(r['n']==n and r['either']==r['flex']+r['contract']-r['both']
                and 0<=r['both']<=min(r['contract'],r['flex'])<=r['either']<=n
                and 0<=r['expensive_carry']<=r['expensive']<=r['contract'],
                'Complete original marginal audit')
    probes = body['derivatives']['tests']
    require(max(body['original']['errors'])<=EPS and
            all(max(v['half'],v['stencil'])<=run.T and max(v['analytic'],v['original'])<=EPS
                for v in probes.values()) and
            {tuple(probes[k]['value_face']) for k in ('zero','both','flex','contract')}==
            {(False,False),(False,True),(True,False),(True,True)}, 'All derivative faces')
    return True


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--publish',action='store_true')
    p.add_argument('--fresh',action='store_true',help='Report a new independent run with its own timings')
    a = p.parse_args()
    b = summary(a.lab) if a.lab else read(PUBLIC)
    verify(b)
    if a.fresh:
        require(a.lab and not a.publish, 'Never replace a prior report with fresh timings')
    if a.publish:
        require(a.lab and not PUBLIC.exists(), 'First approved summary only')
        write_json(PUBLIC,b)
    if PUBLIC.exists() and not a.fresh:
        require(read(PUBLIC)==b,'Unchanged aggregate report')
    print(b['decision'],b['peak'],b['edges'])
