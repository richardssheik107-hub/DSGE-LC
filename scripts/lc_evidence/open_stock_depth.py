"""Diagnostic depth extension for five pre-selected centered liquidation candidates."""
import argparse
from pathlib import Path
import time

import numpy as np

from . import open_stock_solver as s
from .record import (HERE,check_hashes,digest,fingerprints,private_directory,read,require,write_json)

SCOPE=HERE/'open_stock_depth_scope.json'
PLAN=read(SCOPE)
FILES=[*s.FILES,SCOPE,Path(__file__).resolve()]


def collect(m,folder,index,ratio):
    k=s.DESIGN['center_ratios'].index(ratio)
    name=f'case_None_{k:02d}.json'
    require(digest(folder/name)==index['files'][name],'Input hash')
    r=read(folder/name)
    x,_=s.initial(m,None)
    initial=s.replace(m.unpack_state(x[0]),inventory_prev=r['opening'])
    controls=s.physical(m,x,r['opening'],np.asarray(r['attempts'][r['best']]['vector']))
    choice=s.frozen.unpack(m,controls,0)
    require(choice.as_dict()==r['choice'] and initial.as_dict()==r['state'] and r['ratio']==ratio,'Origin')
    states={}
    details={}
    for j,e in enumerate(m.eps):
        st=s.next_state(initial,choice,e,m.p)
        states[str(j)]=st
        current,raw,err=s.frozen.at_point(m,st)
        check=s.assess(st,current,raw,m.p,err)
        require(all(r['successors'][j][key]==val for key,val in check.items()),'Replay')
        for i,innovation in enumerate(m.eps):
            tag=f'{j}_{i}'
            following=s.next_state(st,current,innovation,m.p)
            c,v,settlement=s.frozen.at_point(m,following)
            b=s.assess(following,c,v,m.p,settlement)
            states[tag]=following
            if not b['passed']:
                b.update(state=following.as_dict(),choice=c.as_dict(),residuals=v['residuals'])
            details[tag]=b
    probes=[]
    for table in [{str(k):v for k,v in enumerate(r['successors'])},details]:
        key=max(table,key=lambda t:table[t]['peak'])
        a,_=s.au.wealth_cross.scalar(m,states[key])
        require(a['passed']==table[key]['passed'] and
                abs(a['max_raw']-table[key]['peak'])<s.DESIGN['agreement'],'Worst scalar')
        probes.append(dict(node=key,**a))
    return dict(name=name,ratio=ratio,parent=r['passed'],nodes=details,probes=probes)


def run(base,root,folder,out):
    m,meta=s.rp.policy.load(base,root)
    folder=folder.resolve()
    index=read(folder/'index.json')
    check_hashes(index,s.FILES)
    require(index['policy']==meta['weights'],'Frozen B')
    sig=fingerprints(FILES)
    dest=private_directory(out)
    files={}
    t=time.monotonic()
    for j,ratio in enumerate(PLAN['center_opening_ratios']):
        v=collect(m,folder,index,ratio)
        name=f'depth_{j}.json'
        clean=s.json.loads(s.json.dumps(v,allow_nan=False,default=lambda a:a.item()))
        write_json(dest/name,clean)
        files[name]=digest(dest/name)
        print(ratio,round(time.monotonic()-t,2),sum(not z['passed'] for z in v['nodes'].values()),
              max(z['peak'] for z in v['nodes'].values()),flush=True)
    require(sig==fingerprints(FILES),'Code drift')
    write_json(dest/'index.json',dict(sha256_lf=sig,files=files,source=digest(folder/'index.json')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','source','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    run(args.base,args.root,args.source,args.out)
