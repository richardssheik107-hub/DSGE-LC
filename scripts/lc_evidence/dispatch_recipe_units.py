"""Check signed #927 intervals again under a single price unit, never observe inventory."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_recipe_numeraire as j, dispatch_recipe_identity as identity
from .record import read, require


def limits(panel):
    require(panel and all(len(a)>0 for a in panel),'At least one witness per window')
    lower = max(np.min(a[:,0]) for a in panel)
    upper = min(np.max(a[:,1]) for a in panel)
    require(upper>0 and lower<np.inf,'Positive scale in closure')
    return float(lower/upper)


def image(z,conversion):
    ok = j.positive(z)
    x = z[ok]
    result = np.full(x.shape,np.inf)
    np.divide(x,1.-x,out=result,where=x<1.)
    return result*conversion[ok,None]


def report(lab,ed):
    r = read(j.PUBLIC)
    j.verify(r)
    root = lab/'结构续验_20261230'/'独立需求'/'量尺分离'
    data = read(root/(ed+'.json'))
    require(j.marks.canonical(data)==r['private'],'Full paired sections')
    panel = identity.load(lab,ed)
    soft = {k:[] for k in j.TYPES}
    absolute = {k:[] for k in j.TYPES}
    for i,(day,v) in enumerate(data.items()):
        require(day==panel['month'][i,0],'Same pairs as independent #926')
        if not panel['strict'][i].all():
            continue
        lo,hi = panel['offset'][i:i+2]
        first = panel['x'][lo:hi,0,2]
        scale = first/panel['real_spot'][i,0]
        require(scale.min()>0,'Positive pricing scales')
        for k in j.TYPES:
            z = np.array(v[k]['vary'])
            soft[k].append(image(z,np.ones_like(first)))
            absolute[k].append(image(z,scale))
    output = {}
    for k in j.TYPES:
        for label,group in zip(('relative','absolute'),(soft[k],absolute[k]),strict=True):
            require(len(group)==10,'Every strict adjacent window')
            output[k+'_'+label] = dict(full=limits(group),late=limits(group[1:]),
                exclude_one=min(limits(group[:i]+group[i+1:]) for i in range(len(group))))
    return output


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve(),required=True)
    a = p.parse_args()
    x,y = (report(a.lab,e) for e in 'AB')
    require(x==y,'Same common conversions')
    print(x)
