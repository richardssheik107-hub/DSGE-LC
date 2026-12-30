"""Independent B replay. No outcome data are used by the solve or this replay."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_dual_audit as audit, dispatch_dual_book as book, dispatch_dual_solve as run
from .record import read, require, fingerprints, digest

FILES = list(dict.fromkeys([*run.FILES,*audit.FILES,*book.FILES,Path(__file__).resolve()]))
T = run.T
EPS = 1.e-10
LABELS = ('price','quantity','plant','basis','near','far')
MATERIAL = ('q','plant_stock','gate_out','picked','ds','used_f','used_c','held_f','held_c',
            'net_f','net_c','value_ratio','new_orders','free','reserved','paid')


def layers(day):
    return (1,2) if day in run.DIAGNOSTIC else (1,)


def values(t,X,V,j,r):
    """Physical addresses from the same parent, gross F1/P and two rolling same-code moves."""
    a,b = (t.allocation(X[i],V[i]) for i in (j-1,j))
    old = lambda k: np.repeat(a[k],8)
    obs = [np.log(b[k]/old(k)) for k in ('spot','q','plant_stock')]
    six = np.column_stack((*obs,np.log(b['forward']/b['spot']),r['repricing']))
    require(six.shape==(8**j,6) and np.isfinite(six).all(), 'Preserve ordered economic branches')
    price = np.log(np.array(r['opening']['P'])/r['opening']['H'])
    require(audit.peak(six[:,4]-six[:,0]-six[:,3]-price.repeat(8))<=EPS,'Same-code identity')
    j1 = b['buyer_stock']
    delta = j1-t.delta*b['buyer_open']
    material = np.column_stack((b['q'],b['plant_stock'],b['gate_out'],b['picked'],b['ds'],
                                b['buyer_use'],j1,delta,b['buyer_value'][:,1]/b['buyer_value'][:,0],
                                b['c'],b['inv'],b['physical']-b['inv'],b['held']))
    err = audit.peak(b['q']+t.delta*old('plant_stock')-b['gate_out']-b['plant_stock'],
                     j1-delta-t.delta*a['buyer_stock'].repeat(8,axis=0),
                     b['gate_out']-b['buyer_use'].sum(1)-delta.sum(1))
    require(material.shape==(8**j,len(MATERIAL)) and np.isfinite(material).all() and err<=EPS,
            'Separate material uses, coverage and factory balances')
    return dict(rows=six,material=material,prior=old('q'),identity=err)


def books(t,V,key,day,original):
    frames = {}
    saved = t.s
    try:
        for sign in (key['sign'],key['sign']-1):
            t.s = audit._opening(t,key,sign)
            X = t.state(V)
            for j in layers(day):
                if original:
                    book.zero_reversion(t,X,V,j)
                row = book.audit(t,X,V,j)
                z = values(t,X,V,j,row)
                if str(j) not in frames:
                    frames[str(j)] = dict(**z,books=[row],financial=bool(row['passed']))
                else:
                    ref = frames[str(j)]
                    require(audit.peak(*(z[k]-ref[k] for k in ('rows','material','prior')))<=EPS
                            and row['supported']==ref['books'][0]['supported'],'No favorable sign choice')
                    ref['books'].append(row)
                    ref['financial'] &= bool(row['passed'])
    finally:
        t.s = saved
    return frames


def check(lab,day):
    t,x,v,key,info = run.inputs(lab,day,'B')
    out = run.folder(lab,day)
    code = run.canonical(fingerprints(FILES))
    report, selected = run.step.load(out,info)
    require(report['initial']==digest(out/'initial.json'), 'Preserve initial receipt')
    body = dict(input=info,source=code,solve=digest(out/'solve.json'),achieved=report['achieved'],
                numerical=False,financial=False,labels=LABELS,material=MATERIAL)
    with run.margin.pre.legacy.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        require(read(out/'initial.json')==dict(input=info,embedding=run.embed(t,x,v)),
                'Independent B recovery of D and marginal incentives')
        d = run.model.Dual(t)
        body.update(original=books(d,run.model.extend(v),key,day,True))
        if report['achieved']==1.:
            X,V = run.step.read_policy(*selected)
            rows = audit.verify(d,X,V,key)
            ok = (len(rows)==2 and all(q['passed'] and q['limit']<=T and
                   q['branches']==9360 for q in rows))
            body.update(policy=selected[1],checks=rows,numerical=ok)
            if ok:
                body.update(dual=books(d,V,key,day,False))
                body['financial'] = all(body[k][str(key['layer'])]['financial'] for k in ('original','dual'))
    doc = run.plain(body)
    require(code==run.canonical(fingerprints(FILES)), 'Frozen verification code')
    file = out/'verify.json'
    if not file.exists():
        run.ref.save(file,doc)
    require(read(file)==doc, 'B replay unchanged')
    print(day,doc['numerical'],doc['financial'],[(r['limit'],r['failed'],r['bad'])
          for r in doc.get('checks',[])],flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--day',choices=run.DAYS,required=True)
    check(**vars(p.parse_args()))
