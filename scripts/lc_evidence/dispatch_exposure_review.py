"""#714 B entry on an existing, sealed A lane. Never create a fresh solve directory."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_exposure_solve as solve
from .record import require, fingerprints, digest, read, write_json, ROOT

FILES=[*solve.FILES,Path(__file__).resolve()]


def verify(base,root,lane):
    place=root/'runs714'/f'lane{lane}'
    require(type(lane) is int and lane in range(8) and not root.resolve().is_relative_to(ROOT) and
            place.resolve()==root.resolve()/'runs714'/f'lane{lane}' and (place/'index.json').is_file(),
            'Validation requires an existing complete A lane')
    original=dict(id=714,lane=lane,records=[digest(place/d/'trial.json') for d in solve.DAYS],edition='A')
    require(read(place/'index.json')==original,'Unmodified A lane before replay')
    stamp=fingerprints(solve.FILES)
    code=fingerprints(FILES)
    items=[]
    for d,k,j,t,(x,v),seal,r,key in solve.inputs.stream(base,root,'B',lane,8):
        require(k==lane and d==solve.DAYS[len(items)] and (place/d).resolve()==place.resolve()/d,
                'Every original signed opening')
        with solve.model.installed(t,'both'),solve.rule.installed(t) as limits,np.errstate(all='raise',under='ignore'):
            row=solve.process(place/d,solve.head(stamp,seal,limits),t,x,v,key,True)
        items.append(digest(place/d/'review.json'))
        print('B',lane,len(items),row['passed'],flush=True)
    require(len(items)==22 and code==fingerprints(FILES),'Stable review code')
    data=dict(id=714,lane=lane,records=items,edition='B',source=code)
    out=place/'review.json'
    if not out.exists():
        write_json(out,data)
    require(read(out)==data,'Complete and unchanged B lane')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    verify(**vars(p.parse_args()))
