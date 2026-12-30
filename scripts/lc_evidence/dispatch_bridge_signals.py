"""#960. Exact conditional contrasts at a fixed information arrival."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_bridge_paths as b
from .record import ROOT, VERIFY, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_bridge_signals_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*b.FILES,b.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_bridge_signals.py']))
NAMES = ('p','q','s','B','r1','r2','both','expect','wedge','flex','order','gate')
FACTORS = ('demand','material','investment')
seal = b.s.two.ref.canonical


def signature():
    spec = read(REG)
    require(spec['id']==960 and spec['sample']==dict(D=22,quote=5,carry=19) and
            tuple(spec['fields'])==NAMES and tuple(spec['signs'])==FACTORS,'Fixed test')
    return seal(fingerprints(FILES))


def basis():
    z = np.array(b.s.two.flows.contingent.SIGNS[1::2,:3])
    d,c,i = z.T
    V = np.column_stack((np.ones(8),z,d*c,d*i,c*i,d*c*i))
    b.EQ(V.T@V,np.eye(8)*8.)
    return V


def unpack(row):
    x = row.reshape(-1,8,len(b.s.FIELDS))
    state = x[:,:,19:21]
    change = state-state.mean(axis=1,keepdims=True)
    b.EQ(np.sign(change),np.tile(basis()[:,1:3],(len(x),1,1)))
    b.EQ(change,change[:,-1:,:]*basis()[None,:,1:3])
    joint = x[:,:,4:6].mean(2)
    news = x[:,:,25:27].mean(2)
    wedge = x[:,:,27:29].mean(2)
    b.EQ(joint,news+wedge)
    return np.concatenate([x[:,:,:6], np.stack([joint,news,wedge],axis=-1),x[:,:,[8,9,7]]],axis=2)


def transform(y):
    require(y.ndim==3 and y.shape[1]==8 and np.isfinite(y).all(),'Complete children')
    v = basis()
    a = np.einsum('si,psk->pik',v,y)/8.
    b.EQ(v@a,y)
    e = y-y.mean(1,keepdims=True)
    c = a[:,1:,:]
    b.EQ(c.swapaxes(1,2)@c,e.swapaxes(1,2)@e/8.)
    # Compare all three main effects with paired sign flips, independent of the dot product.
    for i,j in enumerate((4,2,1)):
        e1 = np.arange(8)[(np.arange(8)&j)>0]
        b.EQ(c[:,i,:],(y[:,e1]-y[:,e1-j]).mean(1)/2.)
    return c


def table(rows):
    blocks = [transform(y) for y in rows]
    require(blocks and all(len(a)>0 and a.shape[2]==len(NAMES) for a in blocks),'Dimensions')
    # Normalize each month by its own number of parents, then average months.
    grams = np.mean([np.einsum('pij,pik->ijk',a,a)/len(a) for a in blocks],axis=0)
    total = grams.sum(0)
    b.EQ(total[6],total[7]+total[8])
    b.EQ(total[4]+total[5],2*total[6])
    out = {}
    for key,M in zip((*FACTORS,'interactions','all'),[*grams[:3],grams[3:].sum(0),total],strict=True):
        power = np.diag(M)
        record = dict(rms=np.sqrt(power).tolist(),shares=np.divide(power,np.diag(total),
                      out=np.zeros_like(power),where=np.diag(total)>0).tolist(),
                      pq=float(M[0,1]),ps=float(M[0,2]),news_wedge=float(M[7,8]))
        if key in FACTORS:
            j = FACTORS.index(key)
            mean = np.mean([a[:,j,:].mean(0) for a in blocks],axis=0)
            record['contrast'] = mean.tolist()
            record['positive'] = np.mean([(a[:,j,:]>0).mean(0) for a in blocks],axis=0).tolist()
            b.EQ(mean[6],mean[7]+mean[8])
            b.EQ(mean[4]+mean[5],2*mean[6])
        out[key] = record
    return dict(months=len(rows),parents=sum(len(a) for a in blocks),effects=out)


def run(lab,ed):
    d,a = b.s.load(lab,ed,'D')
    q,h = b.s.load(lab,ed,'quote')
    frozen = read(b.PUBLIC)
    require(frozen['panels']==a and frozen['quote']==h,'Sealed panel sources')
    src = dict(D=[d['first'+m] for m in b.s.DAYS],
               carry=[d['second'+m] for m in b.first if m!=b.depth],
               quote=[q['first'+m] for m in b.s.ALT])
    return {name:table([unpack(row) for row in rows]) for name,rows in src.items()}


def build(lab):
    a,h = (run(lab,k) for k in 'AB')
    require(a==h,'Exact A and B')
    body = dict(id=960,source=signature(),results=a)
    return dict(body,sha=seal(body))


def verify(r):
    require(r['id']==960 and r['source']==signature() and
            r['sha']==seal({k:v for k,v in r.items() if k!='sha'}),'Input and output seal')
    for tag,m in read(REG)['sample'].items():
        t = r['results'][tag]
        require(t['months']==m and t['parents']>=8*m,'Months and parents')
        v = t['effects']
        b.EQ(np.sum([s['shares'] for k,s in v.items() if k!='all'],axis=0),np.ones(len(NAMES)))
        for s in v.values():
            rms = np.asarray(s['rms'])
            require(rms.shape==(len(NAMES),) and np.isfinite(rms).all(),'Finite contrasts')
            b.EQ(rms[6]**2,rms[7]**2+rms[8]**2+2*s['news_wedge'])
        for k in FACTORS:
            require(np.all(abs(np.array(v[k]['contrast']))<=np.array(v[k]['rms'])+1.e-12),
                    'Mean contrast bounded by RMS')
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Private replay required')
    out = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(out))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,out)
    if args.lab:
        require(out==read(PUBLIC),'Same public result')
