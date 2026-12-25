"""#456. Account for the cost of the basis forecast at a fixed bulletin clock."""
import argparse
from pathlib import Path

import numpy as np

from . import live_dated_children as c, live_curve_bridge as curve
from .record import (ROOT, VERIFY, read, rows, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_basis_increment_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*c.FILES,c.OUT,*curve.FILES,DOC,Path(__file__).resolve()]))
METHODS = P['methods']
EPS = 1.e-12


def equal(a,b):
    require(np.allclose(a,b,rtol=2.e-11,atol=2.e-12),'Inconsistent basis decomposition')


def alternatives(prior,kernel,spread):
    """All hybrids keep the quantity, stock and current spot nowcasts fixed."""
    change = kernel-prior
    return dict(zero=np.zeros_like(kernel),prior=prior,kernel=kernel,increment=change,
                spread=spread,spread_increment=spread+change)


def components(b,alternatives):
    denom = b@b
    require(denom>0.,'Basis norm')
    a,x,d,s = [alternatives[k] for k in ('prior','kernel','increment','spread')]
    equal(a+d,x)
    def penalty(f):
        return float(f@(f-2*b)/denom)
    total,level,delta = map(penalty,(x,a,d))
    cross = 2*(a@d)/denom
    equal(total,level+delta+cross)
    const = penalty(np.full_like(b,x.mean()))
    within = penalty(x-x.mean())
    equal(total,const+within)
    size = (d@d)/denom
    proj = [(d@(b-anchor))/denom for anchor in (0.,a,s)]
    for i,(base,after) in enumerate([('zero','increment'),('prior','kernel'),
                                      ('spread','spread_increment')]):
        equal(penalty(alternatives[after])-penalty(alternatives[base]),size-2.*proj[i])
    return dict(total=total,level=level,change=delta,cross=cross,mean_term=const,
                within=within,size=size,zero_alignment=proj[0],prior_alignment=proj[1],
                spread_alignment=proj[2])


def score(y,spot,q,u,methods,calendar):
    """Full sample and all omissions linking either end of a monthly change."""
    require(list(methods)==METHODS and len(y)>=6 and np.all(np.diff(calendar)>0),'Panel order')
    g = y[:,1]
    p,actual,stock,basis = y[:,2:6].T
    endpoints = np.union1d(calendar-1,calendar)
    drop = (calendar[None,:]==endpoints[:,None]) | (calendar[None,:]-1==endpoints[:,None])
    include = np.vstack([np.ones(len(y),bool),~drop])
    target = np.column_stack([p,actual,stock,basis])
    denom = include@(target**2)
    next_den = include@((p+basis-spot)**2)
    require(min(next_den)>0 and denom.min()>0 and 1<=drop.sum(1).min()<=drop.sum(1).max()<=2,
            'Nondegenerate time blocks')
    e = spot-p
    plain = np.column_stack([e,g-actual,-stock,-basis])
    benchmark = ((include@(plain**2))/denom).mean(1)
    qs = ((include@np.column_stack([(q-actual)**2-(g-actual)**2,
                                     (u-stock)**2-stock**2]))/denom[:,1:3]).sum(1)
    result = {}
    for name,a in methods.items():
        h = a-basis
        residual = np.column_stack([e,q-actual,u-stock,h])
        loss = (include@np.square(residual))/denom
        joint = loss.mean(1)
        equal((joint-benchmark)*4.,qs+loss[:,3]-1.)
        f = (include@np.square(spot+a-(p+basis)))/next_den
        equal(f,(include@(e*e+h*h+2.*e*h))/next_den)
        result[name] = dict(basis=np.sqrt(loss[:,3]),joint=np.sqrt(joint),
                            next_price=np.sqrt(f),reference=np.sqrt(benchmark))
    equal(result['zero']['basis'],1.)
    equal(result['zero']['next_price'],1.)
    split = components(basis,methods)
    equal(result['kernel']['basis'][0]**2-1.,split['total'])
    return result,split,[-1,*endpoints.tolist()]


def margins(key,r):
    x = r[key]
    return (x-r['reference']) if key=='joint' else x-1.


def summarize(cases,main):
    def box(v):
        return [round(float(np.min(v)),4),round(float(np.max(v)),4)]
    counts = {}
    for m in METHODS:
        counts[m] = {}
        for k in ('basis','joint','next_price'):
            changes = [margins(k,r[m]) for r,_ in cases]
            item = dict(better=sum(int(d[0] < -EPS) for d in changes),
                        stable=sum(int(max(d) < -EPS) for d in changes))
            if main:
                item['range'] = box([r[m][k][0] for r,_ in cases])
            counts[m][k] = item
    terms = {}
    for k in cases[0][1]:
        values = [d[k] for _,d in cases]
        terms[k] = dict(positive=sum(int(x>EPS) for x in values),
                        negative=sum(int(x< -EPS) for x in values))
        if main:
            terms[k]['range'] = box(values)
    return dict(scores=counts,terms=terms)


def frozen(study,version,ref):
    directory = study/'实据校核_20261225'/('消息更新'+version)
    out = {}
    for r in rows(directory/'response.csv',ref['local_sha256']['response.csv']):
        if r['leg']!='same' or r['method'] not in ('prior','kernel'):
            continue
        k = (r['name'],r['quote'],r['month'],r['method'])
        require(k not in out,'Duplicate response')
        out[k] = [float(r[i]) for i in ('shift','quantity','stock','basis')]
    return out


def markets(study,version,source):
    dates,_,data,quotes,_ = source
    inputs = c.quote.inputs(study,version)
    px = inputs[1]
    result = {}
    for field,(ok,delta,_) in quotes.items():
        raw = c.quote.extract(inputs,field)[0]
        info = curve.spreads(study,version,field)
        require(list(info)==list(dates) and [r['ok'] for r in info.values()]==ok.tolist(),
                'All dated quotes')
        spread = np.full(len(dates),np.nan)
        for i in np.flatnonzero(ok):
            t = dates[i]
            earlier = px[c.quote.plan.old.src.shift(t,-1)]
            now = px[t]
            entry = raw[t]
            front,later = [entry[key+'_b']['price'] for key in ('same','next')]
            spread[i] = np.log(later/front)
            equal(spread[i],info[t]['spread_b'])
            require(info[t]['d0']<=info[t]['b']<info[t]['forecast'][:10]<info[t]['d']
                    and now['code1']==info[t]['later'],'Fixed delivery and bulletin')
            for spot in ('spot','wind'):
                y = data[spot+'_'+field][i]
                equal(y[0]+delta[i,0],np.log(front/float(earlier[spot])))
                # The same spot cancels out of the combined ex post target.
                equal(y[2]+y[5],np.log(float(now[field+'1'])/float(earlier[spot]))
                      -np.log(float(now['cpi'])/float(earlier['cpi'])))
                equal(y[2]+y[5]-y[0]-delta[i,0]-spread[i],
                      np.log(float(now[field+'1'])/later)-np.log(float(now['cpi'])/float(earlier['cpi'])))
        result[field] = spread
    return result

def run(study,version):
    ref = c.validate(read(c.OUT))
    predictions = frozen(study,version,ref)
    source = c.load(study,version)
    dates,masks,data,quotes,_ = source
    calendar = np.array([c.sc.m.DATES.index(t) for t in dates])
    spreads = markets(study,version,source)
    cases,ledger,details = {},[],[]
    for quote in P['quotes']:
        field = quote.split('_')[1]
        ok,signals,_ = quotes[field]
        cases[quote] = {}
        for win in P['windows']:
            ix = ok&masks[win]
            y = data[quote][ix]
            panel = []
            for record in ref['cases']:
                name = record['name']
                result = record['panels'][quote]['same']['windows'][win]
                prior,current = [np.array([predictions[name,quote,t,method] for t in dates[ix]])
                                 for method in ('prior','kernel')]
                equal(prior[:,0],signals[ix,0])
                equal(current[:,0],signals[ix,0])
                prices = y[:,0]+current[:,0]
                plans = y[:,1]+current[:,1]
                methods = alternatives(prior[:,3],current[:,3],spreads[field][ix])
                scores,split,endpoints = score(y,prices,plans,current[:,2],methods,calendar[ix])
                kernel = scores['kernel']
                require(abs(kernel['joint'][0]-result['kernel']['joint4'])<=5.1e-6 and
                        abs(kernel['basis'][0]-result['kernel']['relative'][2])<=5.1e-5 and
                        abs(kernel['reference'][0]-result['plain']['joint4'])<=5.1e-6 and
                        result['kernel']['linked']==[int((margins('joint',kernel)[1:]< -EPS).sum()),
                                                     len(endpoints)-1],'Reconcile with #452')
                panel.append((scores,split))
                tag = dict(quote=quote,window=win,name=name,n=len(y))
                details.append(dict(**tag,**split))
                for method,scorecard in scores.items():
                    for i,removed in enumerate(endpoints):
                        ledger.append(dict(**tag,method=method,
                            dropped=c.sc.m.DATES[removed] if removed>=0 else 'full',
                            **{k:a[i] for k,a in scorecard.items()}))
            result = summarize(panel,(quote,win)==('spot_close','early'))
            cases[quote][win] = dict(n=len(y),blocks=len(endpoints)-1,**result)
    return dict(sha256_lf=fingerprints(FILES),models=len(ref['cases']),panels=cases),{
            'scores.csv':ledger,'split.csv':details}


def validate(report):
    check_hashes(report,FILES)
    ref = c.validate(read(c.OUT))
    bridge = read(c.quote.OUT)['cases']
    n = report['models']
    require(n==len(ref['cases'])==14 and list(report['panels'])==P['quotes'],'Account for all fits')
    for label,panel in report['panels'].items():
        require(list(panel)==P['windows'],'Every window')
        for win,row in panel.items():
            main = (label,win)==('spot_close','early')
            require(row['n']==bridge[label.split('_')[1]][label.split('_')[0]][win]['n'] and row['n']<row['blocks']<=2*row['n'],'Same months')
            def check(v):
                fields = {'range'} if main else set()
                if main:
                    lo,hi = v['range']
                    require(np.isfinite([lo,hi]).all() and lo<=hi,'Ordered interval')
                return fields
            s,t = row['scores'],row['terms']
            require(list(s)==METHODS and list(t)==['total','level','change','cross','mean_term',
                    'within','size','zero_alignment','prior_alignment','spread_alignment'],'Term list')
            for d in s.values():
                require(list(d)==['basis','joint','next_price'],'Observed targets')
                for v in d.values():
                    require(set(v)==check(v)|{'better','stable'} and 0<=v['stable']<=v['better']<=n,
                            'Score coverage and disclosure')
            for v in t.values():
                require(set(v)==check(v)|{'positive','negative'} and
                        min(v['positive'],v['negative'])>=0 and v['positive']+v['negative']<=n,
                        'Contribution sign')
            require(t['size']['negative']==0 and s['zero']['basis']['better']==0 and
                    s['zero']['next_price']['better']==0,'Benchmark')
            for k,m in [('change','increment'),('level','prior'),('total','kernel')]:
                require(s[m]['basis']['better']==t[k]['negative'],'Consistent component gains')
                if main:
                    require(np.max(abs(np.square(s[m]['basis']['range'])-1.-t[k]['range']))<3.e-4,
                            'Penalty equals excess relative squared error')
            require(t['zero_alignment']['positive']>=s['increment']['basis']['better'],
                    'Alignment is necessary for improvement')
            expectations = [i['panels'][label]['same']['windows'][win] for i in ref['cases']]
            for k,field in [('joint','joint4'),('basis','relative')]:
                def margin(r):
                    if k=='basis':
                        return r['kernel'][field][2]-1.
                    return r['kernel'][field]-r['plain'][field]
                vals = np.array([margin(r) for r in expectations])
                tol = 5.1e-5 if k=='basis' else 1.1e-5
                require((vals< -tol).sum()<=s['kernel'][k]['better']<=(vals<tol).sum(),'Reuses kernel')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Private detailed scores')
    audit,tables = run(args.study,args.version)
    validate(audit)
    finish(private_directory(args.dest),audit,tables)
    if args.public:
        write_json(OUT,audit)
