"""Matched-state attribution for signed E35.I errors of the original one-date approximation."""
import argparse
import math
from pathlib import Path
import time

import numpy as np

from . import depth_solve as d
from .record import (digest,fingerprints,private_directory,read,require,write_json)

COORD=d.PLAN['coordinates']
SOURCES=[*d.FILES,Path(__file__).resolve()]


def shapley(values):
    """Return shifts and the factorial-weighted mean first differences for each coordinate block."""
    n=len(COORD)
    require(values.shape[-1]==2**n,'Subset coverage')
    totals=[]
    for i in range(n):
        inc=1<<i
        terms=[]
        for subset in range(2**n):
            if subset&inc:
                continue
            weight=1/(n*math.comb(n-1,subset.bit_count()))
            terms.append((values[...,subset+inc]-values[...,subset])*weight)
        totals.append(sum(terms))
    z=np.stack(totals,axis=-1)
    require(d.peak(z.sum(axis=-1)-(values[...,-1]-values[...,0]))<1e-14,'Attribution mismatch')
    return z


def state_ranges(root):
    folder=root/d.s.rp.HB
    index=read(folder/'index.json')
    extrema=[]
    for k,v in index['parts'].items():
        p=folder/k/'history.npz'
        require(v['history']==digest(p),'Stored support')
        with np.load(p,allow_pickle=False) as f:
            require(tuple(f['fields'])==d.s.rp.FIELDS,'State order')
            states=f['data'][:,-17:]
        extrema.append([states.min(axis=0),states.max(axis=0)])
    return np.min(extrema,axis=0)[0],np.max(extrema,axis=0)[1]


def old_first_states(m,folder,index,ratio):
    key=f'case_None_{d.s.DESIGN["center_ratios"].index(ratio):02d}.json'
    require(digest(folder/key)==index['files'][key],'One-date state')
    prior=read(folder/key)
    x,_=d.s.initial(m,None)
    a=d.s.physical(m,x,prior['opening'],np.asarray(prior['attempts'][prior['best']]['vector']))
    expected=[row['peak'] for row in prior['successors']]
    return m.successors(x,a)[0],np.array(expected)


def cross(m,reference,target,lower,upper):
    x,pr=reference
    y,pt=target
    require(np.array_equal(x[:,:4],y[:,:4]) and
            sorted(j for coords in COORD.values() for j in coords)==list(range(4,17)),'State coordinates')
    records=[]
    all_values=[]
    for i in range(d.N):
        rows=[]
        for mask in range(2**len(COORD)):
            z=x[i].copy()
            for j,coords in enumerate(COORD.values()):
                if mask & (1<<j):
                    z[coords]=y[i,coords]
            st=m.unpack_state(z)
            c,r,err=d.s.frozen.at_point(m,st)
            status=d.s.assess(st,c,r,m.p,err)
            if mask in (0,31):
                require(abs(status['peak']-(pr if mask==0 else pt)[i])<d.PLAN['comparison'],'Endpoint replay')
            euler=r['residuals'][d.s.rp.E35[1]]
            rows.append(euler)
            beyond=np.flatnonzero((z<lower-1e-12)|(z>upper+1e-12))
            record=dict(branch=i,mask=mask,euler=euler,outside=beyond.tolist(),**status)
            if not status['passed']:
                record.update(state=st.as_dict(),choice=c.as_dict(),residuals=r['residuals'])
            records.append(record)
        all_values.append(rows)
    vals=np.asarray(all_values)
    contrasts=shapley(vals)
    return dict(nodes=records,shapley=contrasts.tolist(),delta=(y-x).tolist())


def run(base,root,source,out):
    m,index=d.header(base,root,source)
    dest=private_directory(out)
    sig=fingerprints(SOURCES)
    lo,hi=state_ranges(root)
    ref=old_first_states(m,source,index,0)
    files={}
    t=time.monotonic()
    for r in d.PLAN['primary'][1:]:
        target=old_first_states(m,source,index,r)
        v=cross(m,ref,target,lo,hi)
        name=d.name(None,r)
        d.dump(dest/name,v)
        files[name]=digest(dest/name)
        print(r,round(time.monotonic()-t,2),np.max(abs(np.array(v['shapley'])),axis=0),flush=True)
    require(fingerprints(SOURCES)==sig,'Source drift')
    write_json(dest/'index.json',dict(sha256_lf=sig,files=files,policy=index['policy'],
            lower=lo.tolist(),upper=hi.tolist(),coordinates=COORD))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','source','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    a=cli.parse_args()
    run(a.base,a.root,a.source,a.out)
