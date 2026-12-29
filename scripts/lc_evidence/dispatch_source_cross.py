"""#754. Attribute failed necessary conditions to survey inputs on fixed paths."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning

from . import dispatch_buyer_carry as c, dispatch_transfer_evidence as b
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_source_cross_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*c.FILES,c.PUBLIC,*b.FILES,b.PUBLIC,REG,Path(__file__).resolve()]))
CELLS=('SS','ST','TS','TT')
MODES=('center','rounded')
STARTS=tuple(d for d in c.DAYS if '2024-10'<=d<='2026-03' and d!='2025-03')
BREAKS=('2024-10','2024-11','2025-01','2025-02')
MISSING=('2024-08','2024-09','2026-04','2026-05')


def signature():
    spec=read(REG)
    require(tuple(spec['cells'])==CELLS and spec['id']==754 and
            c.rights.A==.99 and c.rights.B==.01 and c.EPS==1.e-9,
            'Source order and original bounds')
    return c.buyer.canonical(fingerprints(FILES))


def crossed(steel,table):
    """Choose all three levels and widths at once, then normalize once."""
    mix={}
    for cell in CELLS:
        q,r=[steel if s=='S' else table for s in cell]
        raw=[]
        for first,second in zip(q,r,strict=True):
            raw.append(np.r_[first[:4],second[4:]])
        mix[cell]=c.ref.bounds.box(*raw)
    return mix


def status(x,box,signs):
    """Exact joint measurement box in the original variables and units of #753."""
    mid,lo,hi=box
    def code(value):
        return 0 if value is None else (2 if value<=c.EPS else 1)
    pairs=[]
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for mat in c.coefficients(x,signs):
            p=c.fit(mat,mid,mid)
            r=0. if p==0. else c.fit(mat,lo,hi)
            require(p is None or (r is not None and r<=p+c.EPS),'Center inside rounding box')
            pairs.append([code(p),code(r)])
    codes=np.asarray(pairs,dtype=np.int64).T
    require(np.all(codes[0]<=codes[1]),'Nested classifications')
    return codes


def envelope(X,box,signs):
    """In (x,y) = changes of buyer stocks. Centers exact, outer RHS bound otherwise."""
    a=c.rights.A
    p,t,u,v,w,z=np.eye(6)[:,None,:]
    G=lambda j:p*(X['picked'][:,j:j+1]+X['flex'][:,j:j+1])
    R=lambda j:p*(X['physical'][:,j:j+1]-X['free'][:,j:j+1])
    S0=p*X['prev_physical'][:,:1]
    S1=a*S0+t-G(0)
    S2=a*S1+w-G(1)
    h1,h2=S1-S0-(v-u),S2-S1-(z-v)
    F,W=p*X['flex'][:,:1],p*X['flex'][:,1:]
    forces=[(0,0,t-p*X['batch'][:,:1]),(0,0,w-p*X['batch'][:,1:]),(-1,0,F),(0,-1,W),
            (1,0,S1-R(0)),(a,1,S2-R(1)),(1,0,.01*t+h1),(-1,0,.01*t-h1),
            (a-1,1,.01*w+h2),(1-a,-1,.01*w-h2),
            (-signs[0],0,p*0),(0,-signs[1],p*0),(-signs[2],-signs[2],p*0)]
    mat=np.array([(i,j) for i,j,bound in forces])
    m=np.stack([np.broadcast_to(bound,S0.shape) for i,j,bound in forces],axis=1)
    mid,lo,hi=box
    bound=np.where(m>=0,m*hi,m*lo).sum(axis=-1)
    values=[]
    for rhs in (m@mid,bound):
        sel=np.zeros(len(X['q']),bool)
        for i,j in combinations(range(len(mat)),2):
            r=mat[[i,j]]
            if abs(np.linalg.det(r))<1.e-12:
                continue
            pt=rhs[:,[i,j]]@np.linalg.inv(r.T)
            sel |= np.max(pt@mat.T-rhs,axis=1)<=c.EPS
        values.append(sel)
    return np.array(values)


def independent(x,box,signs,codes):
    # The two maxima for the middle stock need not be simultaneously attainable.
    outer=envelope(x,box,signs).astype(int)+envelope(x,box,(0,0,0)).astype(int)
    require(np.array_equal(outer[0],codes[0]) and (outer[1]>=codes[1]).all(),
            'Pointwise center equality and marginal outer inclusion only')
    return outer[1]


def counts(values):
    return np.bincount(values,minlength=3).tolist()


def patterns(arr):
    require(arr.shape==(4,arr.shape[-1]) and (arr>=0).all() and (arr<=2).all(),'Four sources')
    return dict(sorted(Counter(''.join(str(x) for x in row) for row in arr.T).items()))


def tabulate(hist):
    require(len(hist)>0 and all(len(k)==4 and set(k)<=set('012') and type(v) is int and v>0
                                for k,v in hist.items()),'Valid overlap codes')
    cells=np.array([[int(x) for x in k] for k in hist]).T
    freq=np.array(list(hist.values()))
    return {CELLS[i]+'_'+CELLS[j]:np.bincount(3*cells[i]+cells[j],weights=freq,
             minlength=9).astype(int).reshape(3,3).tolist() for i,j in combinations(range(4),2)}


def summarize(records):
    out={}
    for mode in MODES:
        hist=Counter()
        for row in records.values():
            hist.update(row[mode])
        windows={}
        for d,r in records.items():
            windows[d]={cell:[sum(v for k,v in r[mode].items() if k[i]==str(j)) for j in range(3)]
                        for i,cell in enumerate(CELLS)}
        totals={}
        for cell in CELLS:
            w=np.array([part[cell] for part in windows.values()])
            totals[cell]=dict(count=w.sum(0).tolist(),weight=(w/w.sum(1)[:,None]).mean(0).tolist(),
                              windows=int((w[:,2]>0).sum()),seller_windows=int((w[:,0]<w.sum(1)).sum()))
        out[mode]=dict(totals=totals,paired=tabulate(hist),overlap=dict(hist))
    return out


def verify(body):
    require(set(body)=={'id','source','missing','breaks','rows','results','private_sha','appendix'}
            and body['id']==754 and body['source']==signature() and
            tuple(body['missing'])==MISSING and tuple(body['breaks'])==BREAKS and
            len(body['private_sha'])==64 and set(body['private_sha'])<=set('0123456789abcdef'),
            'Reproduction inputs')
    rows=body['rows']
    require(len(rows)==16 and tuple(sorted(rows))==STARTS,'Locked intersection')
    extra=body['appendix']
    require(tuple(sorted(extra))==MISSING[:2],'No pooling with earlier issue')
    for d,r in (rows|extra).items():
        require(set(r)=={'center','rounded','outer','protected'},'Non-disclosive windows')
        n=4096 if d=='2026-03' else 512
        for mode in MODES:
            tabulate(r[mode])
            require(sum(r[mode].values())==n,'All economic histories')
        require(set(r['protected'])==set(r['outer'])==set(CELLS),'Outer coverage')
        for j,cell in enumerate(CELLS):
            last=[0,0]
            for mode in (*MODES,'outer'):
                z=r['outer'][cell] if mode=='outer' else [
                    sum(v for k,v in r[mode].items() if k[j]==str(q)) for q in range(3)]
                require(len(z)==3 and all(type(x) is int and x>=0 for x in z) and sum(z)==n
                        and z[2]>=last[1] and n-z[0]>=last[0],'Monotone feasibility')
                last=[n-z[0],z[2]]
                if mode=='rounded':
                    v=r['protected'][cell]
                    require(len(v)==4 and all(type(t) is int and t>=0 for t in v) and
                            sum(v)==n and sum(v[1:])<=z[0],'Protection is seller-side only')
    require(body['results']==summarize(dict(sorted(rows.items()))),'Same-path transitions')
    return c.buyer.canonical(body)


def protected(x,box):
    """Separate upper bounds on stock minus protected goods. Index = 1*first+2*second."""
    _,lo,hi=box
    ceiling=x['prev_physical'][:,:1]-x['physical']+x['free']
    upper=np.maximum(ceiling*lo[0],ceiling*hi[0])
    upper+=hi[[3,5]]-lo[2]+.01*np.cumsum(hi[[1,4]])
    return (upper < -c.EPS).astype(int)@np.array([1,2])


def supplement(study):
    from pypdf import PdfReader
    item=c.buyer.registration()['reports'][0]
    pdf=study/'Agent/公开数据补采_20261227/09_balance/20250426.pdf'
    require(b.digest(pdf)==item['sha256'],'Supplement issue')
    with pdf.open('rb') as handle:
        page=PdfReader(handle).pages[item['page']-1].extract_text()
    stocks=c.buyer.cathode(page,item)
    out={d:{'C':v} for d,v in stocks.items()}
    for k in ('Q','R'):
        label=b.FLOW['Q'] if k=='Q' else b.STOCK['R']
        tail=item['forecasts' if k=='Q' else 'extra_stock']
        series=b.prior.table_row(page,label,len(stocks)+tail)
        for day,v in zip(out,series[:len(stocks)],strict=True):
            require(v>0 and int(v)==v,'Positive historical column')
            out[day][k]=v
    return out


def extract(study,lab,edition):
    c.verify(read(c.PUBLIC))
    b.verify(read(b.PUBLIC))
    baseline=read(lab/f'buyer753/details{edition}.json')
    require(c.buyer.canonical(baseline)==read(c.PUBLIC)['private_sha'],'Exact prior receipt')
    rows=baseline['physical']
    spec=read(b.REG)
    tables=b.records(study,spec)
    early=supplement(study)
    folder=lab/'absorption726'
    c.ref.verify(read(folder/'summary.json'))
    panel=list(c.ref.src.load(folder))
    evidence,public={},{}
    for i in c.ref.src.linked.seq.pairs():
        day,lev,arms=panel[i]
        prior=rows[day]
        if day in MISSING[2:]:
            require(prior is None,'No cathode observation')
            continue
        if day in MISSING[:2]:
            stamp,t='2025-04-26',early
            j=list(t).index(day)
            keys=list(t)[j-1:j+2]
        else:
            keys=b.triple(day)
            stamp,t=max(((item['cover'],table) for item,table in zip(spec['reports'],tables,strict=True)
                         if all(k in table for k in keys)),key=lambda pair:pair[0])
        cols=[t[k] for k in keys]
        require(list(keys)[1:]==[day,panel[i+1][0]],'Same natural dates')
        signs=[b.definite(cols[l]['C']-cols[k]['C'],1.) for k,l in ((0,1),(1,2),(0,2))]
        require(stamp==prior['version'] and signs==prior['signs'],'Same downstream sign tests')
        x=c.ref.prepare(arms['D'],arms['D']['prev_q'][:,:1])
        c.rights.accounts(x)
        def obs(j):
            m,n=cols[j:j+2]
            return np.array([m['Q'],.5,n['Q'],.5,m['R'],.5,n['R'],.5])
        boxes=crossed((lev,panel[i+1][1]),(obs(0),obs(1)))
        codes,outer,protect={},{},{}
        for cell,box in boxes.items():
            z=status(x,box,signs)
            outer[cell]=counts(independent(x,box,signs,z))
            fail=protected(x,box)
            require((z[1,fail!=0]==0).all(),'Uncovered specified goods')
            protect[cell]=np.bincount(fail,minlength=4).tolist()
            if cell=='SS':
                for j,k in enumerate(MODES):
                    require(len(z[j])==prior['paths'] and prior[k]['seller']==int((z[j]>0).sum()) and
                            prior[k]['joint']==int((z[j]==2).sum()),'Reproduce steel paths')
            codes[cell]=z
        evidence[day]=dict(version=stamp,signs=signs,boxes={s:np.array(z).tolist() for s,z in boxes.items()},
                           codes={s:z.tolist() for s,z in codes.items()})
        pats={mode:patterns(np.array([codes[cell][j] for cell in CELLS])) for j,mode in enumerate(MODES)}
        public[day]=dict(**pats,outer=outer,protected=protect)
        print('Checked',day,len(z[0]),flush=True)
    require(set(public)==set(STARTS)|set(MISSING[:2]),'Full archive')
    return evidence,public


def run(study,lab,edition,publish):
    code=signature()
    folder=lab/'cross754'
    require(folder.resolve()==lab.resolve()/'cross754' and not folder.resolve().is_relative_to(ROOT),
            'Private receipt only')
    folder.mkdir(exist_ok=True)
    payload,public=extract(study,lab,edition)
    rows={d:public[d] for d in STARTS}
    extra={d:public[d] for d in MISSING[:2]}
    body=dict(id=754,source=code,rows=rows,appendix=extra,breaks=list(BREAKS),missing=list(MISSING),
              results=summarize(rows),private_sha=c.buyer.canonical(payload))
    seal=verify(body)
    for name,item in [('details',payload),('summary',body)]:
        file=folder/f'{name}{edition}.json'
        if not file.exists():
            write_json(file,item)
        require(read(file)==item,'Stable private receipt')
        if edition=='B':
            require(read(folder/f'{name}A.json')==item,'Independent process comparison')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Public reproduction')
    print(seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(len({bool(a.study),bool(a.lab),bool(a.edition)})==1 and
            (not a.publish or a.edition=='B'),'Private audit or aggregate check')
    if a.lab:
        run(**vars(a))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
