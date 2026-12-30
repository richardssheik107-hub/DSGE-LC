"""#988. Conditional stock coverage in the buyer ledger, January to April 2026."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_support_usage as use
from .record import ROOT, VERIFY, require, read, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_coverage_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*use.FILES,use.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_coverage.py']))
EPS,E,SEAL,prev = use.EPS,use.E,use.SEAL,use.prev
RATES = {'original':.99,'lossless':1.}


def signature():
    r = read(REG)
    require(r['id']==988 and r['population']==prev.ELIGIBLE and
            r['rates']==list(RATES.values()) and r['threshold']==EPS and r['identity']==E,
            'Fixed stock coverage test')
    use.verify(read(use.PUBLIC))
    return SEAL(fingerprints(FILES))


def denominator(lab):
    book = use.feb.book.a
    rows = [book.prev.printed.levels(lab.parent.parent,ed,book.DAYS) for ed in ('A','B')]
    require(rows[0]==rows[1], 'Both releases verified in both archives')
    q0 = rows[0][use.DATES[0]][2:4]
    require(q0==rows[0][use.DATES[1]][:2] and q0[0]>q0[1]>0.,'Same physical initial output')
    return q0


def screen(H,g,a):
    """The February gap g must be covered by earlier stock or an independent net flow."""
    high,low = H[0,1],H[1,0]
    cap = a*high-low
    require(g>0. and high>low>0. and cap>0.,'Draw and observed direction')
    extra = max(0.,g-cap)
    loss = 1.-(g+low)/high
    decline = extra/low
    require(decline<=1.+EPS and abs((cap+extra)-max(g,cap))<E,
            'Bound with zero external supply and revised share')
    return dict(minimum=float(g/cap),extra=float(extra),share=float(decline),
                survival=float(1.-loss),covered=bool(extra<=EPS))


def marginal(H,gaps,a):
    # Common fraction over four stock levels. Start at the January upper endpoint.
    # Each prefix gives an interval for the allowable fraction on the same path.
    lo,hi = 0.,1.
    for j in range(1,4):
        acc = 0.
        for i in reversed(range(j)):
            acc += a**(j-1-i)*gaps[i]
            width = a**(j-i)*H[i,1]-H[j,0]
            if width>0.:
                lo = max(lo,acc/width)
            elif width<0.:
                hi = min(hi,acc/width)
            elif acc>EPS:
                return False
            if lo>hi+EPS:
                return False
    return True


def program(v,bands,H,a,need,saved):
    # theta is in printed January units, and J is in model January production units.
    # An equivalent unit fraction makes the upper bound exactly one.
    mat,b,cap = prev.full(v,bands)
    mat = np.pad(mat,((0,0),(0,5)))
    F,k = prev.volume_terms(v)
    U = np.pad(F[5:11:2],((0,0),(0,5)))
    I = np.eye(35)
    split,stocks = I[30],I[31:]
    M = np.vstack([mat,split,stocks-H[:,1,None]*split,H[:,0,None]*split-stocks,
                   stocks[1:]-a*stocks[:-1]-U])
    rhs = np.r_[b,1.,np.zeros(8),k[5:11:2]-need]
    cap = float(max(cap,1.+H.max()))
    c = np.zeros(35)
    proof = prev.prove(M,rhs,cap,c) if saved is None else np.asarray(saved['proof'])
    if proof[0]==-1:
        _,_,error = prev.validate(proof,M,rhs,cap,c,v,bands)
        return False,error,proof.tolist()
    z = proof[1:36]
    _,_,err = prev.signed(M,rhs,c,cap,z,proof[37:])
    f = (F@z[:30]+k)[5:11:2]
    alpha,j = z[30],z[31:]
    err = max(err,prev.lp.physical(v,bands,'open',z[:30]),float(np.max(abs(z[9:15]))))
    require(proof[0]==1. and proof[36]==0. and err<=EPS and -EPS<=alpha<=1.+EPS and
            (j>=alpha*H[:,0]-EPS).all() and (j<=alpha*H[:,1]+EPS).all() and
            (f+a*j[:-1]-j[1:]>=need-EPS).all(), 'Same dated production, dispatch and stocks')
    return True,float(err),proof.tolist()


def rows(v,bands,record,H,a,k,budget,prior):
    gaps = np.asarray(record[budget]['draw'])
    out = screen(H,gaps[0],a)
    out.update(marginal=False,shared=False,error=0.,proof=None)
    if out['covered'] and marginal(H,gaps,a):
        out['marginal'] = True
        need = np.asarray(record['inputs'][use.BUDGET.index(budget)])
        yes,error,cert = program(v,bands,H,a,need,prior)
        out.update(shared=yes,error=error,proof=cert)
    if a==use.A and out['shared']:
        require(record[budget][k][2]['joint'],'Capped subset')
    return out


def summarize(details):
    return {key:min(r[key] for r in details) for key in ('minimum','extra','share','survival')} | dict(
        feb=sum(r['covered'] for r in details),marginal=sum(r['marginal'] for r in details),
        joint=sum(r['shared'] for r in details),error=max(r['error'] for r in details))


def compute(lab,publish):
    code = signature()
    root = prev.home(lab).parent
    prior = read(root/'usage987.json')
    require(SEAL(prior)==read(use.PUBLIC)['private'], 'All prior addresses')
    stocks = use.sources(lab)
    require({k:v.tolist() for k,v in stocks.items()}==prior['levels'],'Same editions')
    q,h = denominator(lab)
    data,ids = prev.proof_inputs(lab)
    path = root/'coverage988.json'
    saved = read(path) if path.exists() else None
    require(saved is not None or publish,'Retained LPs required')
    observations = {k:use.bounds(stocks[s],width)*stocks[s][0]/(q-h)
                    for k,(s,width) in use.MAPS.items()}
    result = {}
    private = dict(initial=[q,h])
    for tree,kind in prev.GROUPS:
        name = tree+'_'+kind
        require(ids[name].tolist()==[r['index'] for r in prior[name]], 'Complete precision sample')
        result[name],private[name] = {},{}
        for budget in use.BUDGET:
            table = {}
            for case,a in RATES.items():
                table[case] = {}
                for k,H in observations.items():
                    key = budget+'_'+case+'_'+k
                    cached = saved[name][key] if saved is not None else [None]*len(prior[name])
                    items = [rows(data[tree][r['index']],data[kind],r,H,a,k,budget,old)
                             for r,old in zip(prior[name],cached,strict=True)]
                    private[name][key] = items
                    table[case][k] = summarize(items)
            result[name][budget] = table
    if saved is None:
        write_json(path,private)
    require(private==read(path) and signature()==code,'Exact coverage receipt')
    out = dict(id=988,code=code,private=SEAL(private),results=result)
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==988 and r['code']==signature() and len(r['private'])==64 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],'Stock coverage')
    for (tree,kind),n in zip(prev.GROUPS,prev.ELIGIBLE,strict=True):
        cases = r['results'][tree+'_'+kind]
        for b in use.BUDGET:
            rows = cases[b]
            for mode in RATES:
                for k in use.MAPS:
                    y = rows[mode][k]
                    require(n>=y['feb']>=y['marginal']>=y['joint']>=0 and
                            y['error']<=EPS and 0.<=y['share']<=1.+EPS and
                            min(y['minimum'],y['survival'])>0. and y['extra']>=0., 'Bounds')
                    for j in ('feb','marginal','joint'):
                        require(rows['original'][k][j]<=rows['lossless'][k][j] and
                                cases['gross'][mode][k][j]>=cases['material'][mode][k][j] and
                                rows[mode][k][j]>=rows[mode][k[0]][j], 'Nested controls')
    return [z['material']['original']['Dwide']['joint'] for z in r['results'].values()]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Full private evidence')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Original checks')
