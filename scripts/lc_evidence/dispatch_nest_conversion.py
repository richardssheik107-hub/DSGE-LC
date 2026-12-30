"""#945. Retrospective same-table price pass-through, without fitting a lag."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_formula_anchor as anchor
from .record import ROOT, VERIFY, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_nest_conversion_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_nest_conversion.py',
         anchor.PUBLIC,Path(anchor.__file__),Path(anchor.archive.__file__),anchor.archive.CORE]
BLOCKS = dict(training=(1,52),transition=(52,55),later=(55,69),full=(1,69))
DOSES = ('low','mid','high')


def series(lab,edition):
    data,ratios,_ = anchor.inputs(lab,edition)
    require(anchor.canonical(data)==read(anchor.PUBLIC)['inputs'],'Retain #935 frequencies and units')
    a,source = anchor.archive.load(lab.parent.parent,edition)
    require(list(a['month'])==list(ratios)==anchor.prices.CAL,'Exact dates including the three bridge months')
    p = np.asarray(a['p'])/np.asarray(a['cpi'])
    product = p/np.array(list(ratios.values()))
    require(np.isfinite([p,product]).all() and min(p.min(),product.min())>0,'Positive CPI-deflated values')
    return p,product,data,anchor.canonical(source['sha256'])


def slopes(x,y):
    def pair(u,v):
        xc,yc = u-u.mean(),v-v.mean()
        require(xc@xc>0,'Identify a slope on each leave-one subset')
        return np.array([u@v/(u@u),xc@yc/(xc@xc)])
    main = pair(x,y)
    if len(x)<4:
        return dict(origin=float(main[0]),centered=float(main[1]),loo=None)
    omitted = np.array([pair(np.delete(x,i),np.delete(y,i)) for i in range(len(x))])
    return dict(origin=float(main[0]),centered=float(main[1]),
                loo=np.stack([omitted.min(axis=0),omitted.max(axis=0)],axis=-1).tolist())


def losses(previous,actual,pred):
    residual = pred-actual
    ok = bool(np.all(pred>0.))
    return dict(rms=float(np.sqrt(np.mean(residual**2))),mae=float(np.mean(abs(residual))),
                bias=float(np.mean(residual)),positive=ok,
                signs=int((np.sign(actual-previous)==np.sign(pred-previous)).sum()),
                log_rms=float(np.sqrt(np.mean(np.log(pred/actual)**2))) if ok else None)


def block(p,y,lo,hi,dose,share):
    require(.0<share<1 and dose>0 and len(p)==len(y) and
            len(p)>=hi>lo>0 and hi-lo>=3 and min(p.min(),y.min())>0 and
            np.isfinite([p,y]).all(),'Positive level alignment and engineering conversion')
    a,b = slice(lo-1,hi-1),slice(lo,hi)
    prev,actual = y[a],y[b]
    x = p[b]-p[a]
    room = y-dose*p
    require(np.all(room>0.),'Positive room for conversion on all dates')
    targets = dict(carry=prev,dose=prev+dose*x,constant_share=prev+(dose/share)*x,
                   implied_level=dose*p[b]/share,fixed_level=dose*p[b]+np.median(room[:52]))
    require(np.allclose(np.diff(room)[lo-1:hi-1],actual-targets['dose'],atol=1.e-9,rtol=0.),
            'Change in processing room equals the signed error')
    out = {k:losses(prev,actual,v) for k,v in targets.items()}
    return dict(n=hi-lo,slopes=slopes(x,actual-prev),loss=out,
                dispersion=float(np.std(np.log(room[b]))),
                relative_median=float(np.median(room[b])/np.median(room[:52])),
                improvement=bool(out['dose']['rms']<min(out[k]['rms'] for k in ('carry','constant_share'))))


def replay(lab,edition):
    p,y,d,sha = series(lab,edition)
    cen = (d['lower']+d['upper'])/2
    out = {}
    for name,dose,share in zip(DOSES,[d['lower'],cen,d['upper']],
                               [d['share_lower'],d['share'],d['share_upper']],strict=True):
        out[name] = {k:block(p,y,l,h,dose,share) for k,(l,h) in BLOCKS.items()}
    passes = {k:all(out[k][g]['improvement'] for g in ('training','later')) for k in DOSES}
    return dict(source=sha,months=len(p),blocks=out,tangent=passes['mid'],robust=all(passes.values()))


def check(spec,r):
    anchor.verify(read(anchor.PUBLIC))
    require(r['months']==69 and spec['comparison']==['2024-08','2025-09'] and
            spec['calibration_end']=='2024-04' and len(bytes.fromhex(r['source']))==32,
            'Original calibration and independent split labels')
    checks = {}
    for name in DOSES:
        z = r['blocks'][name]
        for t,(i,j) in BLOCKS.items():
            x = z[t]
            require(x['n']==j-i and x['slopes']==r['blocks']['mid'][t]['slopes']
                    and x['dispersion']>=0 and x['relative_median']>0,'Quote slope and timing')
            for k,v in x['loss'].items():
                require(0<=v['signs']<=j-i and abs(v['bias'])<=v['mae']+1.e-9 and
                        v['rms']>=v['mae']-1.e-9 and (v['log_rms'] is not None)==v['positive'],
                        'Loss and nonpositive implied levels retained')
                if k=='constant_share':
                    require(abs(v['rms']-r['blocks']['mid'][t]['loss'][k]['rms'])<1.e-8,
                            'Constant-share slope invariant to engineering endpoints')
            require(x['improvement']==(x['loss']['dose']['rms']<min(
                x['loss'][k]['rms'] for k in ('carry','constant_share'))),'Strict comparison')
        checks[name] = z['training']['improvement'] and z['later']['improvement']
    require(checks['mid']==r['tangent'] and all(checks.values())==r['robust'],'Two separate gates')
    return checks


def build(lab):
    runs = [replay(lab.resolve(),e) for e in 'AB']
    require(runs[0]==runs[1],'A and B results must agree')
    result = dict(id=945,sha256_lf=fingerprints(FILES),**runs[0])
    return dict(result,hash=anchor.canonical(result))


def verify(result):
    spec = read(REG)
    require(spec['id']==result['id']==945 and result['sha256_lf']==fingerprints(FILES)
            and anchor.canonical({k:v for k,v in result.items() if k!='hash'})==result['hash'],
            'Signed inputs, output and matching registration')
    return check(spec,result)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Cannot publish without dual private replay')
    result = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if args.lab:
        require(result==read(PUBLIC),'Dual archive equality')
