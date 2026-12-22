"""Full within-month revelation on the slack branch, contrasted with predetermined schedules."""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import queued_policy as qp, queued_audit as qa, revision_identity as ri
from .record import digest,require

FILES = list(dict.fromkeys([*qa.FILES,*ri.FILES,ri.OUT,Path(__file__).resolve()]))
CASES = {f'{name}_{time}_{policy}_{norm}':dict(name=name,arrival=time,norm=norm,inventory=1,
                revision=policy,known=qp.mn.POLICIES[policy],ratio=1.)
         for time in qp.TIMES for name in qp.NAMES
         for policy,norm in [('all','energy'),('all','sum'),('locked','energy')]}
PLAN = dict(qa.PLAN,designs=CASES)


def isolated():
    spec = importlib.util.spec_from_file_location(__package__+'._revision_instance',qp.__file__)
    u = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u)
    u.CASES,u.FILES = CASES,FILES
    underlying = u.Queued

    class Revision(underlying):
        def __init__(self,case):
            super().__init__(case)
            if case['norm']=='energy':
                scale = np.linalg.norm([self.now,self.later])
                self.now /= scale
                self.later /= scale
                self.p = u.replace(self.p,shock_scales=(self.now*self.primitive[0],*self.primitive[1:]))
            self.info = case['revision']
            self.k_contract = self.k
            if self.info=='all':
                self.k *= .5

    u.Queued = Revision
    return u


def checks(m,x,z):
    q,s = z['q'],x[:,17]
    if m.info=='all':
        revised = (q+s)/2
        cost = .5*m.k_contract*((q-revised)**2+(revised-s)**2)
        interim = m.k_contract*((revised-s)-(q-revised))
    else:
        revised = s
        cost = .5*m.k_contract*(q-s)**2
        interim = 0.*s
    err = np.maximum.reduce([abs(cost-.5*m.k*(q-s)**2),abs(interim),
                             abs(m.k_contract*(q-revised)-m.k*(q-s))])
    return revised,err


def audit(parent,m,x,policy,today=None):
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    y = m.successors(x,z).reshape(-1,m.ns)
    f = policy(y)
    rev,now = checks(m,x,z)
    revised,err = checks(m,y,f)
    def cached(a):
        require(np.array_equal(a,y),'Wrong future inputs')
        return f
    n = len(m.eps)
    w = m.p.beta*m.prob*(z['consumption'][:,1,None]/f['consumption'][:,1].reshape(-1,n))**m.p.gamma[1]
    target = np.sum(w*(z['planned'][:,None]-revised.reshape(-1,n)),axis=1)
    for i,row in enumerate(qa.audit(parent,m,x,cached,z)):
        sl = slice(i*n,(i+1)*n)
        r = dict(row['raw'],revision=float(now[i]),revision_next=float(err[sl].max()),
                 schedule=float(target[i]))
        key = max(r,key=lambda k:abs(r[k]))
        low = min(row['floor'],float(rev[i]),float(min(revised[sl])))
        yield dict(row,raw=r,binding=key,peak=abs(r[key]),floor=low)


def driver():
    mod = qa.ma.driver()
    mod.FILES,mod.PLAN,mod.rd = FILES,PLAN,SimpleNamespace(CASES=CASES)
    make = mod.au.replay
    def replay():
        r = make()
        parent = r.au
        r.au = SimpleNamespace(audit=lambda *args:audit(parent,*args),two_step=parent.two_step)
        return r
    def frozen(name,root,unused):
        eng = isolated().engine(name)
        path = root/name/'order6.npz'
        m = eng.load(path)
        require(len(m.real)==6,'Degree')
        mod.oi = SimpleNamespace(op=SimpleNamespace(au=SimpleNamespace(
            rat=SimpleNamespace(Frozen=qp.frozen_class(eng)))))
        return m,path,digest(path)
    mod.au.replay,mod.frozen = replay,frozen
    return mod


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--key',choices=CASES,required=True)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    if args.out:
        driver().replay(args.key,args.root,None,args.out)
    else:
        isolated().engine(args.key).solve(args.root/args.key,6,args.resume)
