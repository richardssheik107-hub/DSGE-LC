"""#956. Two consecutive addresses in each original D tree, no new optimization."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from . import (dispatch_hours_common as two, dispatch_hours_reset as old,
               dispatch_industry_opening_clock as quote, dispatch_industry_roll_news as prior)
from .record import ROOT, VERIFY, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_bridge_paths_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*two.FILES,*old.FILES,*quote.FILES,*prior.FILES,two.PUBLIC,old.PUBLIC,
                            prior.PUBLIC,REG,Path(__file__).resolve()]))
DAYS = old.dated.DAYS
START = tuple(DAYS[i] for i in old.dependence.seq.pairs())
ALT = tuple(sorted((*quote.NEW,*quote.OLD)))
EQ = two.match
TOL = 1.e-8
BAND = .01
MARKS = two.spot.MARKS
FIELDS = ('spot','output','stock','basis','near','far','plan','gate','flex','order',
          'q','s','q0','s0','pick','free','prevfree','toll','own_sc',
          'z','cost','w','pb','price','previous','forecast1','forecast2','pricing1','pricing2')


def folder(lab):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private ledgers only')
    return lab/'结构续验_20261230'/'延续辨别'/'原树核验'


def signature():
    s = read(REG)
    require(s['id']==956 and s['dates']['pairs']==len(START)==20 and len(DAYS)==22 and
            len(ALT)==5 and s['bounds']==dict(residual=TOL,align=1.e-10,band=BAND)
            and tuple(two.ref.DAYS)==tuple(DAYS) and all(old.month(m,1) in DAYS for m in START),
            'Same contract, dates, opening and bounds')
    return two.ref.canonical(fingerprints(FILES))


def measures(t,x,v,j):
    # #819 verifies layer-2 H. Its exit is layer-3 F, with spot at the leaf.
    # There is no layer-2 J or layer-3 H in the frozen four-step policies.
    raw = two.flows.extract(t,x,v,j)
    panels = []
    previous = None
    for k in (j,j+1):
        parent,z = (t.allocation(x[i],v[i]) for i in (k-1,k))
        if k<=2:
            rec = two.ledger.audit(t,x,v,k)
            require(rec['passed'] and all(rec['supported']),'Held portfolio supports the paired quotes')
            curves = np.array(rec['repricing'])
            claims = two.marks.decompose(v,k)
            EQ(curves,claims['mark'])
            forecast = claims['log_mean']
            if previous is not None:
                for field in ('P','F','H'):
                    EQ(previous['exit'][field],rec['opening'][field])
            previous = rec
        else:
            require(k==3 and previous is not None,'Exit with one surviving contract')
            H = np.asarray(previous['exit']['H']).ravel().repeat(8)
            L = np.log(z['forward']/H)
            curves = np.column_stack((L,np.full(len(L),np.nan)))
            pm = np.exp(v[4][:,4]).reshape(-1,8)
            prior_mean = pm.reshape(-1,64).mean(1).repeat(8)
            forecast = np.column_stack((np.log(pm.mean(1)/prior_mean),curves[:,1]))
            EQ(np.log((pm*np.exp(-2*v[4][:,10]).reshape(-1,8)).sum(1)/
                      np.exp(-2*v[4][:,10]).reshape(-1,8).sum(1)),v[3][:,5],TOL)
        def r(key):
            return raw[key][::8 if k==j else 1,k-j]
        a = np.column_stack([*[r(u) for u in two.flows.MARKET],curves,
              *[np.log(r(u)/r('prev_q')) for u in ('plan','gate','flex','orders')],
              *[r(u) for u in ('q','physical','prev_q','prev_physical','picked','free',
                               'prev_free','toll','own_sc')],
              x[k][:,0],x[k][:,1],z['w'],z['pb'],z['spot'],parent['spot'].repeat(8),
              forecast,curves-forecast])
        check(a,k)
        panels.append(a)
    EQ(panels[0][:,10:12].repeat(8,axis=0),panels[1][:,12:14])
    EQ(panels[0][:,23].repeat(8),panels[1][:,24])
    return panels


def check(a,k):
    require(k in (1,2,3) and a.shape==(8**k,len(FIELDS)),'Complete rows')
    missing = [5,26,28] if k==3 else []
    mask = np.zeros_like(a,dtype=bool)
    mask[:,missing] = True
    require(np.array_equal(np.isnan(a),mask) and not np.isinf(a).any(),'No fabricated contract')
    EQ(np.log(a[:,10:12]/a[:,12:14]),a[:,1:3])
    EQ(np.log(a[:,23]/a[:,24]),a[:,0])
    EQ(a[:,10]+.99*a[:,13]-a[:,11],a[:,12]*np.exp(a[:,7]))
    EQ(a[:,14]+a[:,12]*np.exp(a[:,8]),a[:,12]*np.exp(a[:,7]))
    q = 1 if k==3 else 2
    EQ(a[:,4:4+q],a[:,25:25+q]+a[:,27:27+q])
    EQ(np.exp(a[:,25:25+q]).reshape(-1,8,q).mean(1),np.ones((len(a)//8,q)))


def twin(t,x,v,j,key,full):
    saved = t.s
    try:
        t.s = x[0][0].copy()
        with two.ref.control.model.installed(t,'both'):
            a,b = measures(t,x,v,j)
            if full:
                t.s = two.ref.original.freeze(t,x[0],key)['starts'][1].copy()
                xx = two.ref.control.arrival.b.states(t,v)
                u,w = measures(t,xx,v,j)
                for l,r in ((a,u),(b,w)):
                    require(np.array_equal(np.isnan(l),np.isnan(r)),'Twin maturities')
                    EQ(l[np.isfinite(l)],r[np.isfinite(r)])
            return a,b
    finally:
        t.s = saved


def new_case(lab,d,k,ed,code):
    extra = () if d in quote.OLD else (quote.folder(lab),code)
    t,x,v,key,r = quote.case.load(lab,d,k,ed,*extra)
    rec,h = quote.sealed(lab,d,k,code)
    require(rec['numerical'] and rec['check']['support'] and r['passed'],'Original #875 acceptance')
    a,b = twin(t,x,v,key['layer'],key,True)
    EQ(a[:,:6],np.array(rec['check']['values'])[:,[0,1,2,3,8,9]])
    return (a,b),h


def gather(lab,ed,mode):
    source = signature()
    require(ed in ('A','B') and mode in ('D','quote'),'Fixed groups')
    home = folder(lab)
    home.mkdir(parents=True,exist_ok=True)
    archive = home/f'{mode}{ed}.npz'
    require(not archive.exists() and not archive.with_suffix('.json').exists(),'Keep original files')
    out = {}
    seals = []
    months = DAYS if mode=='D' else ALT
    def add(d,k,a,b,stamp):
        require((d,k)==(months[len(seals)//8],len(seals)%8),'Original order')
        for label,x in [('first',a),('second',b)]:
            out.setdefault(label+d,[]).append(x)
        seals.append(stamp)
        if k==7:
            print(ed,mode,d,len(seals),flush=True)
    if mode=='D':
        study = lab.parent.parent
        base,root = study/'交付与存量_20261226',study/'交付与货权_20261227'
        signed = two.ref.book(lab,ed)
        require(two.ref.canonical([signed[u] for u in two.ref.PAIRS])==read(two.ref.PUBLIC)['reference'],
                'Original #816 receipt')
        for d,k,j,t,(X,V),seal,_,key in old.dated.stream(base,root,ed,0,1):
            stamp = two.ref.canonical(seal)
            require(signed[d,k]['inputs']['seal']==stamp,'Same accepted opening')
            # Expand the other collateral sign again in B. A uses the retained sign.
            a,b = twin(t,X,V,j,key,ed=='B')
            add(d,k,a,b,stamp)
    else:
        code = quote.signature()
        for d in months:
            for k in range(8):
                (a,b),stamp = new_case(lab,d,k,ed,code)
                add(d,k,a,b,stamp)
    require(len(seals)==len(months)*8 and source==signature(),'Complete unchanged read')
    with archive.open('xb') as f:
        np.savez(f,**{k:np.vstack(v) for k,v in out.items()})
    row = dict(source=source,inputs=two.ref.canonical(seals),sha=digest(archive),pairs=len(seals))
    quote.save(archive.with_suffix('.json'),row)
    return row


def load(lab,ed,mode):
    f = folder(lab)/f'{mode}{ed}.npz'
    rec = read(f.with_suffix('.json'))
    require(rec['source']==signature() and rec['sha']==digest(f),'Sealed continuation panels')
    with np.load(f,allow_pickle=False) as data:
        return {k:data[k] for k in data.files},rec


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda v:Path(v).resolve(),required=True)
    cli.add_argument('--edition',choices='AB',required=True)
    cli.add_argument('--mode',choices=('D','quote'),required=True)
    args = cli.parse_args()
    print(gather(args.lab,args.edition,args.mode))
