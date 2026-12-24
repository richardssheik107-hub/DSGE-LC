"""Enumerate all current and next signs at preselected schedule dates on R6 histories."""
import argparse
from pathlib import Path

import numpy as np

from . import joint_comparison as jc
from .record import digest,fingerprints,private_directory,require,write_json

rp,ja = jc.ratio.rp,jc.paths.audit
FILES = [*jc.FILES,Path(__file__).resolve()]
SHOCKS = ['z_omega','z_m','z_pj','z_kappa']
NAMES = ['spot','forward','inv','physical','planned','q','c','j','earmarked','client','delivered']
AUX = ['expected_miss','expected_stock','discount_term','premium','forecast','floor','settlement','peak']
PLAN = dict(starts=[20,36,60,76,92],offsets=[1,10],n=16,design='first',groups=[4,1],
            labels=['separate','plus','minus'],shocks=SHOCKS,levels=NAMES,statistics=AUX,
            states='First and last months setting output plans for ten target production months. '
                   'Keep all original histories. Replace current shocks using the preceding transition. '
                   'Evaluate all 16 next decisions at each of the 16 current signs.',
            limits=[1.e-8,1.e-12])


def dates():
    return [a+b for a in PLAN['starts'] for b in PLAN['offsets']]


def folder(out,s,label):
    return out/f's{s}_{label}'


def evaluate_group(base,old,root,out,s,label):
    dest = folder(out,s,label)
    private_directory(dest)
    r,z,_ = jc.unpack(root,s,label,'first','ratio')
    jc.provenance(base,old,root,r)
    m,f,meta = rp.load(base,old,root,s,label)
    require(meta['ratio']==r['ratio'] and meta['correction']==r['correction'] and
            list(m.p.shock_names)==SHOCKS and np.array_equal(m.prob,np.ones(16)/16),'Policy and kernel')
    require(len(np.unique(m.eps,axis=0))==16 and (abs(m.eps)==1.).all(),'Joint signs')
    record = dict(sha256_lf=fingerprints(FILES),plan=PLAN,history=r,shock_scales=list(m.p.shock_scales),
                  persistence=list(m.p.shock_persistence),order=m.eps.tolist(),dates={})
    for t in dates():
        x = z['state'][:,t-1]
        prev = f(x)
        y = m.successors(x,prev)
        ix = z['sign'][:,t]
        np.testing.assert_allclose(y[np.arange(16),ix],z['state'][:,t],atol=1.e-13,rtol=0.)
        # The demand primitive arrives in three installments. Its last two pieces are known.
        mean = x[:,:4]*m.p.shock_persistence
        draw = 4.*(x[:,0]-x[:,23])
        mean[:,0] += .5*draw+x[:,24]
        np.testing.assert_allclose(y[:,:,:4],mean[:,None,:]+m.eps[None]*m.p.shock_scales,
                                   rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(y[:,0,23],mean[:,0],rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(y[:,0,24],.25*draw,rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(y[:,:,4:],np.repeat(y[:,:1,4:],16,axis=1),atol=1.e-13,rtol=0.)
        rows = []
        for i in range(16):
            # Evaluate the full equilibrium block. All signs at a parent enter with equal weight.
            u,_,audit = ja.evaluate(m,f,y[i])
            names = list(audit[0]['raw'])
            require(all(list(a['raw'])==names for a in audit),'Same equations')
            raw = np.array([list(a['raw'].values()) for a in audit])
            entry = {k:u[k] for k in NAMES}
            entry.update({k:np.array([a[k] for a in audit]) for k in AUX})
            entry.update(raw=raw)
            rows.append(entry)
        arrays = {k:np.stack([e[k] for e in rows]) for k in rows[0]}
        for k in NAMES+AUX:
            np.testing.assert_allclose(arrays[k][np.arange(16),ix],z[k][:,t],atol=2.e-12,rtol=0.)
        require(all(np.isfinite(v).all() for v in arrays.values()),'Finite')
        np.testing.assert_array_equal(abs(arrays['raw']).max(2),arrays['peak'])
        fail = ((arrays['peak']>1.e-8)|(arrays['floor']<=0.)|(arrays['settlement']>1.e-12))
        path = dest/f't{t}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream,parent=x,state=y,realized=ix,columns=names,**arrays)
        record['dates'][str(t)] = dict(file=digest(path),bad=int(fail.sum()),peak=float(arrays['peak'].max()),
                                      floor=float(arrays['floor'].min()),cash=float(arrays['settlement'].max()))
        print(s,label,t,int(fail.sum()),float(arrays['peak'].max()),flush=True)
    write_json(dest/'audit.json',record)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','old','root','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--s',type=int,choices=PLAN['groups'],required=True)
    p.add_argument('--label',choices=PLAN['labels'],required=True)
    a = p.parse_args()
    evaluate_group(a.base,a.old,a.root,a.out,a.s,a.label)
