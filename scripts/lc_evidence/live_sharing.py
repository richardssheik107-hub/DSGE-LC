"""Re-solve the terminal consumption sharing rule at the same inherited states."""
import argparse
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_roll_report as audit
from .record import ROOT,VERIFY,digest,require,read,write_json,private_directory,check_hashes,fingerprints,finish

DOC = ROOT/'references/lc_evidence_live_sharing_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
r = audit.run
FILES = [*audit.FILES,DOC,Path(__file__).resolve()]


def gap(t,v,chosen):
    z = t.allocation(t.s[None],v[0])
    x = t.move(t.s[None],z)[0]
    controls = np.stack(chosen)
    old,b = r.check.parent(t,t.s[None],z,x,v[1],False)
    require(all(w<=r.check.threshold(k) for k,w in old.items()) and min(b.values())>0.,
            'Original Euler and constraints')
    err,b = r.check.parent(t,t.s[None],z,x,controls,False)
    new = t.allocation(x,controls)
    prior = t.allocation(x,v[1])
    rev = [float(abs(new[k]/prior[k]-1.).max()) for k in ['spot','q','physical','forward']]
    def rows(f):
        return t.equations(t.s[None],z,f,False)[0]
    e,h = rows(new),rows(prior)
    physical = t.m.successors(t.s[None],z)[0]
    full = t.allocation(physical,np.repeat(controls,2,axis=0))
    pricing = t.m.p.beta*(z['consumption']/full['consumption'])**np.asarray(t.m.p.gamma)
    np.testing.assert_allclose(e[6:10],z['bond_price'][0]-pricing.mean(0),rtol=0.,atol=1.e-11)
    require(max(abs(h))<=r.op.T['raw'] and abs(max(abs(e))-err['raw'])<=1.e-10,'Individual equations')
    failed = [k for k,w in err.items() if not w<=r.check.threshold(k)]
    return dict(raw=err['raw'],scaled=err['scaled'],original=old['raw'],bonds=e[6:10].tolist(),
                stock=float(e[19]),futures=e[10:13].tolist(),revision=rev,largest=int(abs(e).argmax()),
                failed=failed,consistent=not failed and min(b.values())>0.)


def solve(t,seeds,home,month,label,book,produce):
    for name,v in seeds:
        where = home/f'k{month:02}'/label/name
        record = dict(sha256_lf=t.sources,depth=3,mode=t.mode,month=month,label=label,
                      seed=name,origin=t.origin,policy=t.artifact)
        if produce and not (where/'audit.json').exists():
            rec,u = r.attempt(t,3,v,where,record)
        else:
            rec = read(where/'audit.json')
            require({k:rec[k] for k in record}==record,'Scheduled trial')
            u = r.consume(t,where,rec)
        book.append(dict(audit=digest(where/'audit.json'),**{k:rec[k] for k in
                 ('accepted','artifact','check','limit','error','seed') if k in rec}))
        if u is not None:
            return u
    return None


def compare(t,anchor,u,v,base,archive,month,parent,chain,home,book,produce):
    # The worker and shared anchors start with identical state liabilities.
    origin = t.s.copy()
    u.s = origin.copy()
    options = [('worker',v),('steady',anchor)] if month else [('steady',anchor)]
    joint = solve(u,options,home,month,'parent',book,produce)
    worker,shared = [],[]
    if joint is not None:
        next_x = u.move(u.s[None],u.allocation(u.s[None],joint[0]))[0]
        response = (audit.price(u,joint)[:4]/audit.price(t,v)[:4]-1.).tolist()
    for j in range(8):
        t.s = origin.copy()
        b,_ = r.step(t,v,base,j,archive,P['case'],chain+str(j),parent,False)
        require(b is not None,'Complete archived reference')
        worker.append(b[0][0])
        if joint is not None:
            u.s = next_x[j].copy()
            trial = solve(u,[('subtree',r.child(joint,j)),('steady',anchor)],
                          home,month,str(j),book,produce)
            if trial is not None:
                shared.append(trial[0][0])
    t.s = origin
    u.s = origin.copy()
    return dict(month=month,parent=joint is not None,children=len(shared),worker=gap(t,v,worker),
                difference=response if joint is not None else None,
                shared=gap(u,joint,shared) if len(shared)==8 else None)


def run(study,version,home,produce):
    t,base,draws,_ = r.prepare(study,P['case'],version)
    old = study/'实据校核_20261225'/'逐月延续A'/'c1'
    u,anchor = r.op.build(study,version,'near','shared',3)
    u.state = MethodType(r.state,u)
    t.sources = fingerprints(r.FILES)
    u.sources = fingerprints(FILES)
    require(t.mode==u.mode=='near' and t.artifact==u.artifact and t.volume==u.volume and
            np.array_equal(t.center,u.center) and P['dates']==r.P['checkpoints'],'One terminal choice')
    data,book,chain,v,key = [],[],'',base,t.origin
    for k,j in enumerate(draws['modal'][0]):
        if k in P['dates']:
            s = compare(t,anchor,u,v,base,old,k,key,chain,home,book,produce)
            print(k,s['children'],s['worker']['raw'],(s['shared'] or {}).get('raw'),flush=True)
            data.append(s)
        if k==P['dates'][-1]:
            break
        chain += str(j)
        v,record = r.step(t,v,base,j,old,P['case'],chain,key,False)
        require(v is not None,'Scheduled inherited state')
        key = record[-1]['artifact']
    return validate(dict(sha256_lf=fingerprints(FILES),base=t.origin,alternative=u.origin,
                         rows=data,archive=audit.summary(book)))


def validate(obj):
    check_hashes(obj,FILES)
    rows = obj['rows']
    require([a['month'] for a in rows]==P['dates'],'All scheduled parents')
    require(sum(int(a['parent'])+a['children'] for a in rows)==obj['archive']['solved'],'Matched witnesses')
    for s in rows:
        require((s['shared'] is not None)==(s['children']==8) and
                (s['difference'] is not None)==s['parent'] and
                (s['parent'] or not s['children']),'No incomplete evaluation')
        for item in [s['worker'],s['shared']]:
            if item is None:
                continue
            require(item['original']<=r.op.T['raw'] and len(item['bonds'])==4 and
                    max(abs(x) for x in item['bonds'])<=item['raw']+1.e-11 and
                    (not item['consistent'] or max(item['raw'],item['scaled'])<=r.op.T['raw']),
                    'Conditional equilibrium and receipts')
    return obj


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--study',type=Path,required=True)
    a.add_argument('--archive',type=Path,required=True)
    a.add_argument('--dest',type=Path,required=True)
    a.add_argument('--version',choices=['A','B'],required=True)
    a.add_argument('--solve',action='store_true')
    a.add_argument('--public',action='store_true')
    x = a.parse_args()
    require(not x.archive.resolve().is_relative_to(ROOT),'Local tree storage')
    private_directory(x.dest)
    result = run(x.study,x.version,x.archive,x.solve)
    write_json(x.dest/'audit.json',result)
    if x.public:
        write_json(OUT,result)
