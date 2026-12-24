"""Paired changes to inherited free goods on every current sign of the frozen branch grid."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import plan_branch_read as br
from .record import (ROOT,digest,check_hashes,fingerprints,private_directory,read,require,write_json)

pb = br.pb
DOC = ROOT/'references/lc_evidence_inherited_inventory_20261225.json'
FILES = [*br.FILES,br.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
ARMS = list(product(PLAN['sizes'],PLAN['funded'],PLAN['signs']))
FIELDS = 'spot forward q inv physical c planned expectation premium basis ds delivered'.split()
TOL = PLAN['tolerance']


def move(x,q,p,h,funded,sign):
    a = x.copy()
    amount = sign*h*q
    a[...,18] += amount
    cash = amount*p*funded
    a[...,12] -= cash
    a[...,13] += cash
    require(a[...,18].min()>0.,'Initial free goods')
    return a


def evaluate(m,f,x):
    rows,names = [],None
    for a in x:
        u,_,audit = pb.ja.evaluate(m,f,a)
        if names is None:
            names = list(audit[0]['raw'])
        require(all(list(z['raw'])==names for z in audit),'All equations')
        raw = np.array([list(z['raw'].values()) for z in audit])
        entry = {k:u[k] for k in ['spot','forward','q','inv','physical','c','planned','ds','delivered']}
        entry.update({k:np.array([r[k] for r in audit])
                      for k in ['expected_miss','forecast','premium','peak','floor','settlement']})
        entry.update(raw=raw,expectation=entry['planned']+entry['expected_miss'],
                     basis=entry['forward']-entry['spot'])
        rows.append(entry)
    return names,{k:np.stack([u[k] for u in rows]) for k in rows[0]}


def flags(z):
    return (z['peak']>TOL['residual'])|(z['settlement']>TOL['cash'])|(z['floor']<=0.)


def run(base,old,root,source,out,s,label):
    v = br.validate(read(br.OUT))
    ref = v['groups'][br.CASES.index((s,label))]['audit']
    m,f,info = pb.rp.load(base,old,root,s,label)
    q,p = float(m.c0.q),float(m.c0.spot)
    require(q>0 and p>0 and info['correction']==ref['history']['correction'] and
            info['ratio']==ref['history']['ratio'] and np.array_equal(m.eps,ref['order'])
            and np.array_equal(m.prob,np.full(16,1/16)),'Archived policy and kernel')
    folder = pb.folder(out,s,label)
    private_directory(folder)
    log = dict(plan=PLAN,s=s,label=label,q=q,p=p,fields=FIELDS,arms=[list(a) for a in ARMS],
               sha256_lf=fingerprints(FILES),dates={})
    for t in pb.dates():
        src = pb.folder(source,s,label)/f't{t}.npz'
        require(digest(src)==ref['dates'][str(t)]['file'],'Source histories')
        with np.load(src,allow_pickle=False) as a:
            x = a['state']
            np.testing.assert_allclose(m.successors(a['parent'],f(a['parent'])),x,atol=1.e-13,rtol=0.)
            columns = a['columns']
        blocks = []
        for arm in ARMS:
            y = move(x,q,p,*arm)
            names,z = evaluate(m,f,y)
            require(list(columns)==names,'Original raw equation set')
            np.testing.assert_array_equal(abs(z['raw']).max(-1),z['peak'])
            np.testing.assert_allclose(z['forecast']-z['forward'],z['premium'],rtol=0.,atol=1.e-12)
            np.testing.assert_allclose(z['q']+.99*y[...,18]+.25*y[...,19],
                                       z['ds']+y[...,19]+z['physical'],rtol=0.,atol=1.e-11)
            blocks.append(dict(state=y,**z))
        data = {k:np.stack([u[k] for u in blocks]) for k in blocks[0]}
        require(all(np.isfinite(a).all() for a in data.values()),'Finite')
        path = folder/f't{t}.npz'
        with path.open('xb') as o:
            np.savez_compressed(o,columns=columns,**data)
        bad = int(flags(data).sum())
        log['dates'][str(t)] = dict(file=digest(path),bad=bad,peak=float(data['peak'].max()),
                                    cash=float(data['settlement'].max()),floor=float(data['floor'].min()))
        print(s,label,t,bad,log['dates'][str(t)]['peak'],flush=True)
    write_json(folder/'audit.json',log)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ['base','old','root','source','out']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--s',type=int,required=True)
    parser.add_argument('--label',required=True)
    a = parser.parse_args()
    run(a.base,a.old,a.root,a.source,a.out,a.s,a.label)
