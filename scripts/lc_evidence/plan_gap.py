"""Account for the wedge between the plan and expected output under extra opening goods."""
import argparse
from pathlib import Path

import numpy as np

from . import inventory_reset as ir
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

DOC = ROOT/'references/lc_evidence_plan_gap_20261225.json'
OUT = VERIFY/'lc_evidence_plan_gap_20261225.json'
PLAN = read(DOC)
FILES = [*ir.FILES,ir.OUT,DOC,Path(__file__).resolve()]
COLS = ['planned','expected','stock_step','interaction','discount','residual',
        'basis','anticipated_price_change','premium','spot','forward','next_spot']
EPS = PLAN['eps']


def terms(T,L):
    # Last dimension is the equiprobable next sign. Do not apply discount weights twice.
    w = T['w']
    require(w.min()>0. and w.shape[-1]==16,'Positive weights')
    means = T['q_next'].mean(-1)
    di = T['inv_next']-T['inv'][...,None]
    combined = T['q_next']-T['planned'][...,None]+L*di
    risk = ((w/w.sum(-1,keepdims=True)-1./16)*combined).sum(-1)
    raw = -(w*combined).sum(-1)
    gap = raw/w.sum(-1)
    stock = di.mean(-1)
    np.testing.assert_allclose(T['planned'],means+L*stock+risk+gap,rtol=0.,atol=1.e-13)
    future = T['spot_next'].mean(-1)
    return np.stack([T['planned'],means,stock,L*stock,risk,gap,T['forward']-T['spot'],
                     future-T['spot'],future-T['forward'],T['spot'],T['forward'],future],-1),raw


def summary(D):
    require(D.shape==(32,10,len(COLS)) and np.isfinite(D).all(),'All dates')
    p,q,move,inv,w,r,b,g,h = np.moveaxis(D,-1,0)[:9]
    np.testing.assert_allclose(p,q+inv+w+r,rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(b,g-h,rtol=0.,atol=1.e-10)
    return dict(avg=D.mean((0,1)).tolist(),low=D.min((0,1)).tolist(),high=D.max((0,1)).tolist(),
                positive=(D>EPS).sum((0,1)).tolist(),negative=(D< -EPS).sum((0,1)).tolist(),
                opposite=int(((p*q<0)&(abs(p)>EPS)&(abs(q)>EPS)).sum()),
                stable_sign=int(((np.sign(p)==np.sign(q+inv))&(abs(q+inv)>EPS)).sum()))


def one(base,old,root,folder,out,c,archive):
    origin = c['audit']
    s,l = origin['s'],origin['label']
    source = ir.pb.folder(folder,s,l)/'responses.npz'
    require(digest(source)==origin['data'],'Input levels')
    m,f,info = ir.pb.rp.load(base,old,root,s,l)
    require(info['ratio']==archive['ratio'] and info['correction']==archive['correction'] and
            np.array_equal(m.prob,np.full(16,1./16)),'Frozen kernel')
    L = archive['link']/archive['k']
    require(abs(L-getattr(m,'link',0.)/m.k)<1.e-13,'Marginal cost coefficient')
    with np.load(source,allow_pickle=False) as prev:
        x = prev['state'][2:].reshape(-1,16,27)
        labels = list(prev['columns'])
        foc = prev['raw'][2:,...,labels.index('plan_foc')]
        compare = {k:prev[k][2:] for k in ['planned','q','inv','spot','forward','expectation',
                                            'premium','basis','peak','floor','settlement']}
    records = []
    for i,a in enumerate(x):
        z = f(a)
        y = m.successors(a,z)
        u = f(y.reshape(-1,27))
        audit = list(ir.pb.ja.check(m,a,z,y,u))
        w = m.p.beta/16.*(u['consumption'][:,1].reshape(16,16)/
                          z['consumption'][:,1,None])**(-m.p.gamma[1])
        row = {k:z[k] for k in ['planned','q','inv','spot','forward']}
        row.update({k+'_next':u[k].reshape(16,16) for k in ['q','inv','spot']})
        row.update({k:np.array([r[k] for r in audit]) for k in ['peak','settlement','floor']})
        row.update(w=w)
        records.append(row)
    T = {k:np.stack([a[k] for a in records]).reshape(2,32,10,*records[0][k].shape[1:])
         for k in records[0]}
    Y,raw = terms(T,L)
    np.testing.assert_allclose(raw,foc,atol=1.e-13,rtol=0.)
    errors = {}
    for k,v in compare.items():
        y = T[k] if k in T else Y[...,COLS.index('expected' if k=='expectation' else k)]
        np.testing.assert_allclose(y,v,atol=2.e-12,rtol=0.)
        errors[k] = float(abs(y-v).max())
    bad = ir.ii.flags(T)
    np.testing.assert_array_equal(bad,ir.ii.flags(compare))
    step = 2.*ir.PLAN['small']*origin['q']
    D = (Y[1]-Y[0])/step
    dest = out/f's{s}_{l}.npz'
    with dest.open('xb') as a:
        np.savez_compressed(a,state=x.reshape(2,32,10,27),**T,raw=raw,terms=Y,slopes=D)
    return dict(s=s,label=l,coefficient=L,file=digest(dest),failed=int(bad.sum()),gap=errors,
                peak=float(T['peak'].max()),plan_peak=float(abs(raw).max()),slopes=summary(D))


def validate(v):
    check_hashes(v,FILES)
    reference = ir.validate(read(ir.OUT))
    panel = ir.rj.validate(read(ir.rj.OUT))['cases'][6:]
    require(v['columns']==COLS and v['plan']==PLAN and len(v['cases'])==6,'Design')
    for a,c,k in zip(v['cases'],reference['cases'],panel,strict=True):
        require((a['s'],a['label'])==(k['s'],k['label']) and a['coefficient']==k['link']/k['k']
                and a['failed']==sum(c['failed'][2:]) and max(a['gap'].values())<=2.e-12,
                'Same arms')
        r = a['slopes']
        p,q,x,y,u,e,b,g,h = r['avg'][:9]
        require(abs(p-q-y-u-e)<1.e-10 and abs(b-g+h)<1.e-10 and
                abs(y-a['coefficient']*x)<1.e-10,'Average identities')
        for name in ['planned','expectation','basis','spot','forward','premium']:
            j = ir.FIELDS.index(name)
            i = COLS.index('expected' if name=='expectation' else name)
            require(abs(c['summary']['mean'][j]-r['avg'][i])<1.e-9,'Derivative replay')
    return v


def run(base,old,root,folder,out):
    private_directory(out)
    ref = ir.validate(read(ir.OUT))
    panel = ir.rj.validate(read(ir.rj.OUT))
    cases = []
    for c,r in zip(ref['cases'],panel['cases'][6:],strict=True):
        a = one(base,old,root,folder,out,c,r)
        cases.append(a)
        print(a['s'],a['label'],a['failed'],a['slopes']['avg'][:6],flush=True)
    v = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,columns=COLS,cases=cases))
    return finish(out,v,{})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('base','old','root','folder','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    a = parser.parse_args()
    v = run(a.base,a.old,a.root,a.folder,a.out)
    if a.publish:
        write_json(OUT,v)
