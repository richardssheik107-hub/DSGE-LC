"""#846. Replace production once. Test the remaining usage against bounded trade."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_industry_retention as audit,dispatch_trade_bridge as trade,
               dispatch_industry_split as split)
from .record import ROOT,VERIFY,digest,read,require,fingerprints,rows

REG = ROOT/'references/lc_evidence_dispatch_industry_external_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*audit.FILES,audit.PUBLIC,*trade.FILES,*split.FILES,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_external.py']))
basis,gate = audit.basis,audit.gate
EVENTS = gate.source.EVENTS
LINE = ('primary','all')
VERSIONS = ('report','main','check')
CASES = ('closed','net','gross','leak')
WEIGHTS = ('anchor','free')
TOL = 1.e-8


def signature():
    require(read(REG)['id']==846,'Original order and qualified alternative boundaries')
    return basis.canonical(fingerprints(FILES))


def sources(lab,stocks):
    study = lab.parent.parent
    h = lab/'跨界物量审查'/'产量'
    manifest = read(REG)['source_files']
    file = h/'签收.json'
    require(digest(file)==manifest[file.name],'Single issue evidence')
    meta = read(file)
    data = rows(h/'通惠单表.csv',manifest['通惠单表.csv'])
    for k in ('anchor','grades'):
        path = (study/meta[k]['pdf_path']).resolve()
        require(path.is_relative_to(study) and digest(path)==meta[k]['pdf_sha256'],'Original print')
    versions = trade._load(study/'Agent'/'公开数据补采_20261227')
    t = split.scale.tables.load(lab)[0]['single29']
    expected = list(stocks)
    order = [expected[expected.index(d)-1:expected.index(d)+3] for d in EVENTS]
    require([p['month'] for p in data]==order[0]+order[1]==meta['months'],'Two origins and six flows')
    result,conflicts = {},[]
    for i,row in enumerate(data):
        d = row['month']
        def value(k):
            return int(row[k+'_t'])
        require((row['role']=='initial')==(i%4==0),'Prior monthly scale')
        three = [value(k) for k in ('spodumene','mica','salt_lake')]
        require(np.array_equal(three,t['q'][list(t['month']).index(d)]) and
                value('primary_sum')==sum(three) and
                sum(three)+value('recycling')==value('supply_printed')==value('total_p13')
                ==value('total_grade_printed')==value('battery_grade')+value('industrial_grade')
                and value('import_p4')==value('import_p15') and
                value('sample_stock')==stocks[d]['subtotal_t'],'Single release and dated cross checks')
        out = result[d] = dict(primary=(sum(three)-1.5,sum(three)+1.5),
                               all=(value('total_p13')-.5,value('total_p13')+.5))
        if i%4==0:
            continue
        out['report'] = [(value(k)-.5,value(k)+.5) for k in ('import_p4','export_p4')]
        for version in ('main','check'):
            item = getattr(versions[d],version)
            out[version] = [(float(item[k].band.lower),float(item[k].band.upper)) for k in ('import','export')]
        if versions[d].conflicts:
            conflicts.append(d)
    return result,dict(levels=len(result),active=6,duplicate_stock=len(result),conflicts=conflicts,
                       anchor=meta['anchor']['pdf_sha256'],grades=meta['grades']['pdf_sha256'])


def boxes(panel,dates,line,version,key):
    q = np.array([panel[d][line] for d in dates])
    m,x = np.array([panel[d][version] for d in dates[1:]]).transpose(1,0,2)
    require((m[:,0]>=x[:,1]).all() and key in CASES,'Importer periods and complete flows')
    a,b = q[1:].T.copy()
    if key=='net':
        a += m[:,0]-x[:,1]
        b += m[:,1]-x[:,0]
    if key in ('gross','leak'):
        b += m[:,1]
    return q[0],a,b


def feasible(use,L,U,a,b,lo,hi,leak=False,r=.99):
    """Eliminate a common monthly conversion. Inside-interval flow choices are free.

    Propagate extrema from every previous stock observation, not only the
    start. A low carry and a high carry are attainable because stocks stay
    positive and the interval for each intervening addition is connected.
    """
    n,k = use.shape
    require((use>0.).all() and np.isfinite(use).all() and L.shape==U.shape==(k+1,) and (L>0.).all()
            and a.shape==b.shape==(k,) and (b>=a).all() and (U>=L).all()
            and (hi>=lo).all() and (lo>=0.).all(),'Quantity and conversion boxes')
    lower,upper = lo.copy(),hi.copy()
    for i in range(k):
        for j in range(i+1,k+1):
            rhs = U[i]+sum(b[i:j])-L[j]
            upper = np.minimum(upper,rhs/use[:,i:j].sum(1))
            if not leak:
                w = r**np.arange(j-i-1,-1,-1)
                rhs = r**(j-i)*L[i]+a[i:j]@w-U[j]
                lower = np.maximum(lower,rhs/(use[:,i:j]@w))
    ok = (upper>=lower)&(upper>0.)
    lam = (lower[ok]+upper[ok])/2
    require((lam>0.).all(),'Strictly positive scale')
    u = use[ok]*lam[:,None]
    bounds = [(np.full(len(lam),L[0]),np.full(len(lam),U[0]))]
    for i in range(k):
        l,h = bounds[-1]
        v = np.full(len(lam),L[i+1]) if leak else np.maximum(L[i+1],r*l+a[i]-u[:,i])
        z = np.minimum(U[i+1],h+b[i]-u[:,i])
        require((v<=z+TOL).all(),'Reachable intermediate stock')
        bounds.append((v,z))
    t = [.5*(bounds[-1][0]+bounds[-1][1])]
    for i in range(k-1,-1,-1):
        y = np.maximum(bounds[i][0],t[-1]+u[:,i]-b[i])
        z = bounds[i][1] if leak else np.minimum(bounds[i][1],(t[-1]+u[:,i]-a[i])/r)
        require((y<=z+TOL).all(),'Common intermediate stocks')
        t.append(.5*(y+z))
    stock = np.column_stack(t[::-1])
    needed = stock[:,1:]+u
    err = float(max(0.,(L-stock).max(initial=0.),(stock-U).max(initial=0.),
                    (needed-stock[:,:-1]-b).max(initial=0.),
                    0. if leak else (r*stock[:,:-1]+a-needed).max(initial=0.)))
    require(err<=TOL,'Joint history in original tonnes')
    return ok,dict(error=err,indices=np.flatnonzero(ok).tolist(),min_scale=lower.tolist(),
                   max_scale=upper.tolist(),witness_lambda=lam.tolist(),witness_total=stock.tolist())


def compare(panel,dates,stocks,t,width,line,version):
    L,U = np.array([gate.rings.bounds(stocks[d],width)['total'] for d in dates],float).T
    use = (t['picked']+t['flex'])[:,1:]
    q0 = t['q'][:,0]
    require(len(use)==4096 and min(q0)>0 and len(dates)==4,'Same original roots')
    data,summary,masks = {},{},{}
    for key in CASES:
        initial,a,b = boxes(panel,dates,line,version,key)
        data[key],summary[key],masks[key] = {},{},{}
        for mode in WEIGHTS:
            l,h = (initial[0]/q0,initial[1]/q0) if mode=='anchor' else (np.zeros(len(q0)),np.full(len(q0),np.inf))
            ok,p = feasible(use,L,U,a,b,l,h,key=='leak')
            data[key][mode],masks[key][mode] = p,ok
            summary[key][mode] = dict(eligible=int(ok.sum()),origins=int(ok.reshape(8,-1).any(1).sum()),
                                      error=p['error'])
        require((~masks[key]['anchor']|masks[key]['free']).all(),'Free conversion contains anchored')
    for mode in WEIGHTS:
        for a,b in [('closed','gross'),('net','gross'),('gross','leak')]:
            require((~masks[a][mode]|masks[b][mode]).all(),'Trade and leakage relaxations')
    return data,summary


def compute(lab):
    code = signature()
    home = basis.folder(lab)
    audit.verify(read(audit.PUBLIC))
    bodies = []
    for ed in 'AB':
        paths,stocks = audit.inputs(lab,ed)
        panel,src = sources(lab,stocks)
        summary = {}
        private = {}
        for d,t in paths.items():
            j = list(stocks).index(d)
            dates = list(stocks)[j-1:j+3]
            for w in gate.rings.WIDTHS:
                for line in LINE:
                    for v in VERSIONS:
                        name = '_'.join([d,w,line,v])
                        private[name],summary[name] = compare(panel,dates,stocks,t,w,line,v)
        f = home/f'external{ed}.json'
        basis.seal(f,private)
        body = dict(id=846,code=code,source=src,private=digest(f),results=summary)
        basis.seal(home/f'external_summary{ed}.json',body)
        bodies.append(body)
    require(bodies[0]==bodies[1] and signature()==code,'Matching original histories')
    return bodies[0]


def verify(d):
    require(d['code']==signature() and d['id']==846 and len(bytes.fromhex(d['private']))==32
            and d['source']['levels']==8 and len(d['results'])==24,'Archive')
    out = {}
    for key,z in d['results'].items():
        for mode in WEIGHTS:
            a,b,c,e = [z[k][mode]['eligible'] for k in CASES]
            require(0<=min(a,b)<=max(a,b)<=c<=e<=4096 and
                    all(p[mode]['error']<=TOL and p[mode]['origins']<=8 for p in z.values()),
                    'All bounds on one common scale')
        require(all(p['anchor']['eligible']<=p['free']['eligible'] for p in z.values()),'Free-scale comparison')
        if 'printed' in key:
            out[key] = [z[k]['anchor']['eligible'] for k in CASES]
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Original source files')
    d = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(d))
    if a.publish:
        basis.seal(PUBLIC,d)
