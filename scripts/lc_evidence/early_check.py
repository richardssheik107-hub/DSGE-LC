"""What changes in the measured co-movement of lithium output by production route?"""
import argparse
from pathlib import Path

import numpy as np

from . import early_check_charts as charts, early_output as prior
from .record import (VERIFY, check_hashes, close, doc, finish, fingerprints, measurement,
                     months, private_directory, read, require, write_json)

PLAN = charts.PLAN
OUT = VERIFY / 'lc_evidence_early_check_20261220.json'
FILES = list(dict.fromkeys([Path(__file__).resolve(), *charts.FILES, *prior.FILES, prior.OUT,
                            doc('measurement')]))
DATES = prior.pv.MAIN
WINDOWS = dict(zip(('early','late'),prior.DATES,strict=True))
POSITIONS = {'route':[2,3,4], 'grade':[0,1]}
MODES = ('monthly','daily','pulse','daily_pulse')
SAMPLE = 'months_local.csv'
PARTS = ('own','cross','remainder')
NAMES = ('lc_output_industrial_grade_t','lc_output_battery_grade_t','lc_output_brine_t',
         'lc_output_lepidolite_t','lc_output_spodumene_t','lc_output_total_t')


def center(v):
    return v-v.mean(axis=0)


def residual(v, pulse):
    """Project every column on the same prespecified, centered level pulse direction."""
    if pulse is None:
        return v
    x = center(np.diff(np.eye(len(v)+1)[:,pulse]))
    return v - np.multiply.outer(x,(x@v)/(x@x))


def decompose(log_price, national, columns, pulse=None):
    """The first k terms are reported flows. The last is a signed accounting difference."""
    t = np.asarray(national,dtype=float)
    x = np.asarray(columns,dtype=float)
    p = np.asarray(log_price,dtype=float)
    require(t.shape == p.shape == (len(x),) and x.ndim == 2 and len(t)>3 and
            np.isfinite(p).all() and np.isfinite(t).all() and np.isfinite(x).all() and
            np.min(x)>0 and np.min(t)>0, 'Domain of observed series')
    y = np.column_stack([x,t-x.sum(axis=1)])
    r = np.diff(t)/t[:-1]
    lm = t[:-1]*np.divide(r,np.log1p(r),out=np.ones_like(r),where=r!=0.)
    raw = np.diff(y,axis=0)/lm[:,None]
    q = np.diff(np.log(t))
    require(np.max(abs(raw.sum(axis=1)-q))<1e-12, 'Physical accounting')
    u = residual(center(raw),pulse)
    b = residual(center(q),pulse)
    a = center(np.diff(p))
    require(np.max(abs(u.sum(axis=1)-b))<1e-12, 'Projected accounting')
    n = len(a)
    mat = (u.T@u)/(n-1)
    known = mat[:-1,:-1]
    own = np.trace(known)
    cross = known.sum()-own
    remainder = mat[-1,-1]+2*mat[:-1,-1].sum()
    v = b@b/(n-1)
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    require(norm > 0, 'Degenerate market')
    close(v,own+cross+remainder,1e-12)
    ca = a@u/norm
    cb = a[:-1]@u[1:]/norm
    # Direct log changes of each named series and their subtotal. No log on the remainder.
    named = residual(center(np.diff(np.log(np.column_stack([x,x.sum(axis=1)])),axis=0)),pulse)
    den = np.linalg.norm(a)*np.linalg.norm(named,axis=0)
    require(np.min(den)>0, 'Degenerate named series')
    out = dict(n=n,variance=float(v),own=float(own),cross=float(cross),remainder=float(remainder),
               named_cov=known.tolist(),same=float(a@b/norm),p_leads=float(a[:-1]@b[1:]/norm),
               same_add=ca.tolist(),p_leads_add=cb.tolist(),
               direct_same=((a@named)/den).tolist(),direct_leads=((a[:-1]@named[1:])/den).tolist())
    return out, raw, u


def extrema(a,b):
    """Infimum and supremum of (a+b*t)/sqrt(1+t**2) over the whole real line."""
    return dict(low=float(-np.hypot(a,b) if a<0 else -abs(b)),
                high=float(np.hypot(a,b) if a>0 else abs(b)))


def break_bound(p,q,step,pulse=None):
    """A multiplicative change of level from a specified month affects only one difference."""
    require(len(p)==len(q)>3 and 0<step<len(q), 'Interior step')
    a = center(np.diff(p))
    b = residual(center(np.diff(q)),pulse)
    z = residual(center(np.eye(len(b))[:,step-1]),pulse)
    require(z@z > 1e-16 and a@a > 0., 'Step and price support')
    unit = z/np.linalg.norm(z)
    perp = b-unit*(unit@b)
    norm = np.linalg.norm(perp)
    require(norm>1e-13,'Quantity entirely in step direction')
    share = float((unit@b)**2/(b@b))
    out = dict(removable=share, variance=float(b@b/(len(b)-1)),
               min_variance=float(norm**2/(len(b)-1)))
    for key,weights in [('same',a),('p_leads',np.r_[0.,a[:-1]])]:
        w = weights/np.linalg.norm(a)
        aa,bb = float(w@perp/norm), float(w@unit)
        out[key] = dict(A=aa,B=bb,observed=float(w@b/np.linalg.norm(b)),**extrema(aa,bb))
    return out


def inputs(base):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    observations = measurement(home,SAMPLE,'计算结果')
    require([z['month'] for z in observations] == DATES == months('2020-01','2025-09') and
            list(prior.pv.core.OUTPUT_COLUMNS) == list(NAMES), 'Monthly ledger')
    x = np.array([[float(z[k]) for k in NAMES] for z in observations])
    _,levels = prior.m.empirical(base)
    require(x.shape == (69,6) and np.min(x)>0 and np.isfinite(x).all() and
            np.max(abs(np.log(x[:,5])-levels[:,1])) < 1e-13, 'Same national totals')
    return levels, x


def split(vertices):
    """A line has two half-segments. A triangle has four half-scale children."""
    n = len(vertices)
    require(n in (2,3), 'Two or three series')
    for row in vertices:
        yield .5*(vertices+row)
    if n==3:
        yield .5*(vertices+np.roll(vertices,1,axis=0))


def bounds(coeff,x,vertices):
    """Each date's ratio is a convex combination with positive, date-specific denominators."""
    y = x@vertices.T
    rates = np.log(y[1:]/y[:-1])
    terms = coeff[:,None]*rates
    score = terms.sum(axis=0)
    return float(terms.min(axis=1).sum()),float(terms.max(axis=1).sum()),score


def box_ends(log_price,levels,half,pulse=None):
    """Linear in log levels. With fixed nonnegative weights each period has one worst endpoint."""
    a = residual(center(np.diff(log_price)),pulse)
    u = np.r_[-a[0],a[:-1]-a[1:],a[-1]]
    shift = (np.asarray(half)*np.sign(u))[:,None]
    require(np.all(np.asarray(half)>=0) and np.min(levels-abs(shift))>0, 'Rounding box')
    return {'minimum':levels-shift,'maximum':levels+shift}


def sign_check(log_price,x,pulse=None,max_depth=9):
    """Test a fixed mixture of physical levels, not a fixed mixture of log growth rates."""
    eps = 1e-10
    a = center(np.diff(log_price))
    require(x.shape==(len(a)+1,x.shape[1]) and x.shape[1] in (2,3) and np.min(x)>0
            and np.isfinite(x).all() and np.linalg.norm(a)>0, 'Mixture domain')
    # The same linear projection is symmetric. Apply it to the weights instead of
    # each candidate output series. Normalization is constant across the triangle.
    coeff = residual(a,pulse)/np.linalg.norm(a)
    d = x.shape[1]
    stack = [(0,'R',np.eye(d))]
    cells = []
    pos = neg = False
    while stack:
        depth,code,vertices = stack.pop()
        lo,hi,v = bounds(coeff,x,vertices)
        pos |= bool(max(v)>eps)
        neg |= bool(min(v)<-eps)
        status = 'positive' if lo>eps else 'negative' if hi < -eps else 'unresolved'
        if status == 'unresolved' and depth<max_depth and not (pos and neg):
            stack.extend((depth+1,code+str(j),u) for j,u in enumerate(split(vertices)))
        else:
            cells.append(dict(code=code,depth=depth,lower=lo,upper=hi,
                              min_score=float(v.min()),max_score=float(v.max()),status=status))
    close(sum((2 if d==2 else 4)**(-r['depth']) for r in cells),1.,1e-12)
    unresolved = sum(r['status']=='unresolved' for r in cells)
    lo,hi = min(r['lower'] for r in cells),max(r['upper'] for r in cells)
    status = ('both' if pos and neg else 'unresolved' if unresolved else
              'positive' if lo>eps else 'negative')
    rec = dict(lower=lo,upper=hi,cells=len(cells),status=status,unresolved=unresolved,
               depth=max(r['depth'] for r in cells),tolerance=eps)
    return rec,cells


def support(x):
    r = x[:,5]-x[:,2:5].sum(axis=1)
    g = x[:,5]-x[:,:2].sum(axis=1)
    k = DATES.index(PLAN['step_month'])
    require(k == np.flatnonzero(r<=0)[-1]+1, 'Positive remainder boundary')
    return dict(months=len(x),all_positive=bool(np.all(x>0)),
                integer_input=bool(np.all(x==np.rint(x))),
                route_nonzero=int(np.count_nonzero(r)),grade_nonzero=int(np.count_nonzero(g)),
                prior_nonzero=int(np.count_nonzero(r[:k])),
                prior_within_one=bool(np.all(abs(r[:k])<=1)),positive_run=int(np.sum(r[k:]>0)))


def diagnostics(levels,x):
    report, table, mixture = {}, [], []
    for mode in MODES:
        daily = mode.startswith('daily')
        monthly = x/prior.DAYS[:,None] if daily else x
        results = {}
        for label,(i,j) in WINDOWS.items():
            require(DATES[i:j] == months(*PLAN['windows'][int(label=='late')]), 'Calendar')
            pulse = DATES.index(PLAN['pulse_month']) if 'pulse' in mode and i==0 else None
            block = monthly[i:j]
            for name,idx in POSITIONS.items():
                d,raw,u = decompose(levels[i:j,0],block[:,5],block[:,idx],pulse)
                half = PLAN['half_width_tonne']/(prior.DAYS[i:j] if daily else 1.)
                ends = box_ends(levels[i:j,0],block[:,idx],half,pulse)
                for key,values in {'mixture':block[:,idx],**ends}.items():
                    d[key],cells = sign_check(levels[i:j,0],values,pulse)
                    mixture.extend(dict(mode=mode,window=label,split=name,scenario=key,**c)
                                   for c in cells)
                results.setdefault(name,{})[label] = d
                for k,t in enumerate(DATES[i+1:j]):
                    for p,s in enumerate(PLAN['sets'][name]+['remainder']):
                        table.append(dict(mode=mode,window=label,split=name,month=t,component=s,
                                          raw=raw[k,p],transformed=u[k,p]))
            if i==0:
                results['step'] = break_bound(levels[i:j,0],np.log(block[:,5]),
                                              DATES.index(PLAN['step_month']),pulse)
        for name in POSITIONS:
            pair = results[name]
            gap = pair['early']['variance']-pair['late']['variance']
            pair['early_minus_late'] = {k:pair['early'][k]-pair['late'][k] for k in PARTS}
            close(sum(pair['early_minus_late'].values()),gap,1e-12)
        late = results['route']['late']['variance']
        results['ratio'] = late/results['route']['early']['variance']
        results['step']['max_ratio'] = late/results['step']['min_variance']
        report[mode] = results
    return report,table,mixture


def validate_chart(data):
    for key,n,k in [('raster',17,5),('vector',6,5),('overlap',5,4)]:
        if key == 'overlap':
            counts = data[key]
        else:
            c = data[key]
            require(c['n']==n and c['columns']==charts.COLUMNS+['total']
                    and c['units_per_tonne']>0 and np.min(np.diff(c['cutoffs']))>0, 'Chart size')
            counts = c['counts']
        values = np.asarray(counts)
        require(values.shape==(3,k) and np.min(values)>=0 and np.max(values)<=n and
                np.min(np.diff(values,axis=0))>=0, 'Chart counts')
    require([p['offset'] for p in data['profiles']]==[None,-2,0,2], 'Image profiles')
    for p in data['profiles']:
        for k in ('mica_spodumene','grades_book','same_page'):
            require(len(p[k])==3 and 0<=p[k][0]<=p[k][1]<=p[k][2]<=17,'Image counts')
    for key,n in [('mix_2021',3),('mix_2022',4),('total_2021_23',3),('mix_2024',2),('growth_2024',4)]:
        require(0<=data['annual'][key]<=n,'Source precision')


def verify_cells(levels,x,table):
    """Rebuild the terminal triangles from codes using log levels and explicit area checks."""
    dimensions = set()
    for mode in MODES:
        for name in POSITIONS:
            for w in WINDOWS:
                dimensions.update((mode,w,name,k) for k in ('mixture','minimum','maximum'))
    groups = {k:[] for k in dimensions}
    for row in table:
        groups[row['mode'],row['window'],row['split'],row['scenario']].append(row)
    worst, margin = 0.,np.inf
    for (mode,w,name,scenario),items in groups.items():
        i,j = WINDOWS[w]
        price = np.diff(levels[i:j,0])
        price -= price.mean()
        price /= np.sqrt(price@price)
        if w=='early' and 'pulse' in mode:
            require(DATES[1] == PLAN['pulse_month'], 'Pulse month')
            price[:2] = price[:2].mean()
        u = x[i:j,POSITIONS[name]]
        if scenario!='mixture':
            sign = np.sign(np.diff(np.r_[0.,price,0.]))
            u = u + (1 if scenario=='minimum' else -1)*PLAN['half_width_tonne']*sign[:,None]
        if 'daily' in mode:
            u = u/prior.DAYS[i:j,None]
        codes = {z['code'] for z in items}
        require(len(items)==len(codes) and all(not any(c[:k] in codes for k in range(1,len(c)))
                for c in codes), 'Repeated or nested cell')
        total = 0.
        for row in items:
            vertices = np.eye(u.shape[1])
            for s in row['code'][1:]:
                other = vertices[[2,0,1]] if s=='3' else vertices[int(s)]
                vertices = (vertices+other)/2.
            total += abs(np.linalg.det(vertices))
            terms = np.diff(np.log(u@vertices.T),axis=0)*price[:,None]
            lower,upper = terms.min(axis=1).sum(),terms.max(axis=1).sum()
            worst = max(worst,abs(lower-row['lower']),abs(upper-row['upper']))
            margin = min(margin,max(lower,-upper,0.))
        close(total,1.,1e-12)
    require(worst<1e-12,'Reconstructed bounds differ')
    return dict(groups=len(groups),cells=len(table),min_gap=float(margin),error=float(worst))


def validate(record):
    check_hashes(record,FILES)
    previous = prior.validate(read(prior.OUT))
    require(record['study']==PLAN['version'] and record['sources']==len(charts.SOURCES)==8
            and record['panel']==read(doc('measurement'))['local_output_sha256']['计算结果'][SAMPLE],
            'Frozen prior')
    s = record['support']
    require(s['months']==69 and s['all_positive'] and s['integer_input'] and s['prior_within_one'] and
            s['positive_run']==len(months(PLAN['step_month'],DATES[-1])) and
            s['route_nonzero']==s['prior_nonzero']+s['positive_run']==47 and
            s['grade_nonzero']==4,'Flow coverage')
    validate_chart(record['charts'])
    results = record['results']
    proof = record['verification']
    cells = [v[name][window][k] for v in results.values() for name in POSITIONS
             for window in WINDOWS for k in ('mixture','minimum','maximum')]
    require(proof['groups']==len(cells)==48 and proof['cells']==sum(x['cells'] for x in cells)
            and 0<=proof['error']<1e-12,'Proof dimensions')
    close(proof['min_gap'],min(max(t['lower'],-t['upper'],0.) for t in cells),1e-12)
    require(set(results)==set(MODES),'Cases')
    for mode,v in results.items():
        for name in POSITIONS:
            pair = v[name]
            d = len(PLAN['sets'][name])
            for label,(i,j) in WINDOWS.items():
                z = pair[label]
                k = np.array(z['named_cov'])
                require(z['n']==j-i-1 and k.shape==(d,d) and np.max(abs(k-k.T))<1e-13
                        and np.linalg.eigvalsh(k).min()>=-1e-12 and z['variance']>0, 'Covariance')
                close(np.trace(k),z['own'],1e-12)
                close(k.sum(),z['own']+z['cross'],1e-12)
                close(sum(z[q] for q in PARTS),z['variance'],1e-12)
                for field in ('same','p_leads'):
                    close(sum(z[field+'_add']),z[field],1e-12)
                for field in ('same_add','p_leads_add','direct_same','direct_leads'):
                    require(len(z[field])==d+1 and np.isfinite(z[field]).all(),'Component support')
                for field in ('variance','same','p_leads'):
                    close(z[field],v['route'][label][field],1e-11)
                for key in ('mixture','minimum','maximum'):
                    mix = z[key]
                    require(0<=mix['depth']<=9 and 0<=mix['unresolved']<=mix['cells'] and
                            mix['cells']>=1 and mix['lower']<=mix['upper'] and
                            mix['tolerance']==1e-10,'Mixture summary')
                    if mix['status'] in ('negative','positive'):
                        direction = 1 if mix['status']=='positive' else -1
                        require(mix['unresolved']==0 and
                                min(direction*mix[k] for k in ('lower','upper'))>mix['tolerance'],
                                'Mixture sign')
                        if key=='mixture':
                            require(min(direction*x for x in z['direct_same'])>0, 'Vertex directions')
                    else:
                        require(mix['status'] in ('unresolved','both') and mix['unresolved']>0,
                                'Unresolved coverage')
            for key in PARTS:
                close(pair['early_minus_late'][key],pair['early'][key]-pair['late'][key],1e-12)
            close(v['ratio'],pair['late']['variance']/pair['early']['variance'],1e-11)
        step = v['step']
        close(step['variance'],v['route']['early']['variance'],1e-12)
        close(step['min_variance'],step['variance']*(1-step['removable']),1e-12)
        close(step['max_ratio'],v['ratio']/(1-step['removable']),1e-11)
        for key in ('same','p_leads'):
            t = step[key]
            close(t['observed'],v['route']['early'][key],1e-11)
            for a,b in extrema(t['A'],t['B']).items():
                close(b,t[a],1e-12)
            require(-1-1e-12<=t['low']<=t['observed']+1e-12<=t['high']+2e-12<=1+3e-12,
                    'Analytic bound')
    refs = [previous['baseline'],previous['calendars']['final_0.0'],previous['pulses']['single']]
    for key,t in zip(('monthly','daily','pulse'),refs,strict=True):
        close(results[key]['ratio'],t['ratio'],1e-10)
        for label in WINDOWS:
            for name in ('same','p_leads'):
                close(results[key]['route'][label][name],t[label][name],1e-10)
    for m,mp in [('monthly','pulse'), ('daily','daily_pulse')]:
        for name in POSITIONS:
            require(results[m][name]['late']==results[mp][name]['late'],'Fixed late window')
    return results


def run(base,raw,out):
    sig = fingerprints(FILES)
    levels,x = inputs(base)
    evidence,pictures = charts.archive(raw,DATES,x)
    result,table,mixture = diagnostics(levels,x)
    panel = read(doc('measurement'))['local_output_sha256']['计算结果'][SAMPLE]
    rec = dict(study=PLAN['version'],sha256_lf=sig,panel=panel,sources=len(charts.SOURCES),
               support=support(x),charts=evidence,results=result,
               verification=verify_cells(levels,x,mixture))
    validate(rec)
    return finish(private_directory(out),rec,{'moments.csv':table,'charts.csv':pictures,
                                              'cells.csv':mixture})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','raw','out','collect'):
        parser.add_argument('--'+name,type=Path)
    a = parser.parse_args()
    args = [a.base,a.raw,a.out]
    if a.collect:
        require(not any(args),'Use a separate directory for public material')
        from .early_output_download import run as fetch
        fetch(PLAN['urls'],a.collect)
    else:
        require(not any(args) or all(args),'Base, raw and output must be supplied together')
        rec = run(*args) if a.base else read(OUT)
        res = validate(rec)
        if a.base and OUT.exists():
            print('Exact saved results:',res==read(OUT)['results'])
        print(rec['support'])
        print('Variance ratios and single-step suprema')
        for m in MODES:
            v = res[m]
            print(m,v['ratio'],v['step']['max_ratio'],v['step']['same']['high'])
