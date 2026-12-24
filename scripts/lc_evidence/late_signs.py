"""Same-session signs on a later, bounded five-change slice. Never open source workbooks."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear,nnls

from . import late_overlap as late, market_joint as early
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_late_signs_20261225.json'
FILES = [early.OUT,late.OUT,Path(early.__file__).resolve(),Path(late.__file__).resolve(),
         late.REG,Path(__file__).resolve()]
DOC = ROOT/'docs/239_lc_late_signs.md'
METRICS = ['pq','pi','pb','qi','qb','ib','partial_ib_pq']
PLAN = dict(reference=months('2024-05','2025-08'),evaluation=months('2025-09','2026-02'),
            measures=METRICS,session=10,quotes=['close','settle'],stocks=['smm','mysteel'],
            windows=11,corner_count=64,guard=1.e-10,partial_min=5,
            protocol='6fdc4a3f007d75ac4ce660dc172ab5cb5e4ace4f02b52360b4c5fb14589a1d81',
            scope='Retrospective five-change comparison. No later prices or outcomes, no estimation.')
BITS = np.array(list(product([0.,1.],repeat=6)))


def check_inputs():
    protocol = DOC.read_text(encoding='utf8').split('<!-- protocol end -->')[0].rstrip()+'\n'
    require(sha256(protocol.encode()).hexdigest()==PLAN['protocol'],'Fixed evaluation rule')
    a,b = read(early.OUT),read(late.OUT)
    # The two published reports vouch for their own source tables. No reads of the later raw series.
    for d,module in [(a,early),(b,late)]:
        path = Path(module.__file__).resolve()
        require(d['plan']==module.PLAN and
                d['sha256_lf'][path.relative_to(ROOT).as_posix()]==digest(path,True),'Upstream plan')
    require(b['levels']==6 and late.ANCHORS==PLAN['evaluation'] and late.RESERVE=='2026-03-01'
            and b['quotes']['anchor_equal']==17 and b['scale_break']=='2026-01'
            and b['inventory']['original_missing']==5 and b['inventory']['covered']==87 and
            b['schema']==late.SCHEMA and b['sha256_lf'][late.REG.relative_to(ROOT).as_posix()]==
            digest(late.REG,True),'Stock and price bridge')
    return a,b


def inputs(original,new):
    a,b = check_inputs()
    old = rows(original/'calendar.csv',a['local_sha256']['calendar.csv'])
    old = [r for r in old if r['slot']=='10']
    v = rows(new/'levels.csv',b['local_sha256']['levels.csv'])
    require([r['month'] for r in old]==PLAN['reference']+PLAN['evaluation'][:1] and
            [r['month'] for r in v]==PLAN['evaluation'] and list(v[0])==late.SCHEMA and
            [r['day'] for r in v]==b['quotes']['d10'] and
            [r['chart_date'] for r in v]==b['inventory']['dates'],'Date keys')
    for r in old+v:
        require(r['day'][:7]==r['month'] and r['contract']=='LC'+
                str(np.datetime64(r['month'],'M')+1)[2:].replace('-','') and
                min(float(r[k]) for k in ('spot','close','settle','cpi','q'))>0,'Price or quantity')
    for i,r in enumerate(v):
        require(float(r['q'])==sum(float(r[k]) for k in ('sc','mica','salt')) and
                0<float(r['chart_lo'])<=float(r['chart_mid'])<=float(r['chart_hi']) and
                all(bool(r[k])==(i==0) for k in ('stock_smm','stock_mysteel')),'Stock proxy and routes')
    ref,r = old[-1],v[0]
    require(ref['day']==r['day'] and ref['survey']==r['chart_date'] and
            all(float(ref[k])==float(r[k]) for k in ('spot','q','close','settle','cpi')) and
            all(float(ref[k])==float(r['stock_'+k]) for k in PLAN['stocks']) and
            float(r['chart_lo'])<=float(ref['smm'])<=float(r['chart_hi']),'Shared September')
    return old[:-1],v


def values(panel,quote,stock):
    col = lambda k:np.array([float(r[k]) for r in panel])
    p,q,i = [np.diff(np.log(z)) for z in (col('spot')/col('cpi'),col('q'),col(stock))]
    b = np.log(col(quote)/col('spot'))[1:]
    return np.column_stack([p,q,i,b])


def masks():
    t = np.arange(5)
    yield 'all',-1,t
    for j in range(5):
        yield 'drop_pair',j,t[t!=j]
    for j in range(6):
        yield 'drop_month',j,t[(t!=j)&(t+1!=j)]


def projector(x,partial):
    n = len(x)
    a = np.ones((n,1))
    if partial:
        require(n>=PLAN['partial_min'],'Too few points for partial')
        a = np.column_stack([a,x[:,:2]])
    require(np.linalg.matrix_rank(a)==a.shape[1],'Collinear controls')
    q = np.linalg.qr(a)[0]
    return np.eye(n)-q@q.T


def bound(direction,design,lo,hi):
    """Stock log levels form a box. Bound directional cosines by normalized cone projection."""
    norm = np.linalg.norm
    guard = PLAN['guard']
    require(norm(direction)>guard,'Constant comparison')
    y = direction/norm(direction)
    vertices = (lo+BITS*(hi-lo))@design.T
    numerators = vertices@y
    sign = 1 if min(numerators)>guard else -1 if max(numerators)<-guard else 0
    # A feasible support direction bounds the norm from below for the entire convex hull.
    start = design@lo
    delta = design*(hi-lo)[None,:]
    fit = lsq_linear(delta,-start,bounds=(0.,1.),method='bvls',tol=1.e-13)
    nearest = start+delta@fit.x
    floor = (min(vertices@(nearest/norm(nearest))) if norm(nearest)>guard else 0.)
    if floor<=guard:
        return -1.,1.,0,0.
    length = norm(vertices,axis=1)

    def upper(target):
        best = max((vertices@target)/length)
        if best<=0:
            return best
        # Any nonnegative mixture of rays gives a feasible direction. A checked dual residual
        # bounds the maximum even if the projection is not numerically exact.
        rays = (vertices/length[:,None]).T
        coef = nnls(rays,target,maxiter=3000)[0]
        z = rays@coef
        gap = max(0.,max(vertices@(target-z)))
        limit = norm(z)+gap/floor
        require(norm(z)>0 and -guard<=limit-target@z/norm(z)<1.e-7,'Cone certificate')
        return limit

    a,b = max(-1.,-upper(-y)-guard),min(1.,upper(y)+guard)
    require(a<=min(numerators/length)+guard and b>=max(numerators/length)-guard,'Vertex coverage')
    return float(a),float(b),sign,float(floor)


def metrics(x,subset,limits=None):
    z = x[subset]
    for j,key in enumerate(METRICS):
        partial = j==6
        if partial and len(z)<PLAN['partial_min']:
            continue
        a,b = [(0,1),(0,2),(0,3),(1,2),(1,3),(3,2),(3,2)][j]
        mat = projector(z,partial)
        y,u = mat@z[:,a],mat@z[:,b]
        require(min(np.linalg.norm(y),np.linalg.norm(u))>1.e-10,'Zero variance')
        r = float(y@u/np.linalg.norm(y)/np.linalg.norm(u))
        lo,hi,s,floor = r,r,int(np.sign(r)) if abs(r)>PLAN['guard'] else 0,None
        if limits is not None and b==2:
            design = mat@np.diff(np.eye(6),axis=0)[subset]
            lo,hi,s,floor = bound(y,design,*limits)
        require(lo-1.e-11<=r<=hi+1.e-11 and (s==0 or s*r>0),'Point inside propagated range')
        yield dict(metric=key,n=len(z),value=r,lo=lo,hi=hi,sign=s,norm_floor=floor)


def grouped(table):
    report = {}
    for key in METRICS:
        rows0 = [r for r in table if r['metric']==key]
        if not rows0:
            continue
        vals = np.array([r['value'] for r in rows0])
        signs = np.array([r['sign'] for r in rows0])
        report[key] = dict(n=len(rows0),positive=int(sum(vals>PLAN['guard'])),
                           negative=int(sum(vals<-PLAN['guard'])),low=float(min(vals)),high=float(max(vals)),
                           lower=min(r['lo'] for r in rows0),upper=max(r['hi'] for r in rows0),
                           plus=int(sum(signs>0)),minus=int(sum(signs<0)),
                           flat_possible=sum(r['norm_floor']==0. for r in rows0))
    return report


def compare(old,v,quote):
    output = []
    info = {}
    for j,stock in enumerate(PLAN['stocks']):
        x = values(old,quote,stock)
        full = list(metrics(x,np.arange(15)))
        if quote=='close':
            ref = read(early.OUT)['windows']['matched']['primary'][j]
            np.testing.assert_allclose([r['value'] for r in full],ref[:7],atol=1.e-12,rtol=0)
        groups = [dict(origin=stock,quote=quote,mode='full',index=-1,**r) for r in full]
        rolls = [dict(origin=stock,quote=quote,mode='rolling',index=t,**r)
                 for t in range(11) for r in metrics(x,t+np.arange(5))]
        output.extend(groups+rolls)
        info[stock] = dict(full={r['metric']:r['value'] for r in full},rolling=grouped(rolls))
    limits = [np.log([float(r[k]) for r in v]) for k in ('chart_lo','chart_hi')]
    x = values(v,quote,'chart_mid')
    new = [dict(origin='chart',quote=quote,mode=mode,index=j,**r)
           for mode,j,subset in masks() for r in metrics(x,subset,limits)]
    output.extend(new)
    for label in ('all','drop_pair','drop_month'):
        info[label] = grouped([r for r in new if r['mode']==label])
    return info,output


def validate(v):
    check_hashes(v,FILES)
    a,b = check_inputs()
    require(v['plan']==PLAN and v['data']==[a['local_sha256']['calendar.csv'],b['local_sha256']['levels.csv']]
            and list(v['quotes'])==PLAN['quotes'] and len(v['local_sha256']['profiles.csv'])==64,
            'Input provenance')
    for quote,info in v['quotes'].items():
        for stock in PLAN['stocks']:
            require(list(info[stock]['full'])==METRICS and
                    all(-1.<=r<=1. for r in info[stock]['full'].values()),'Full reference')
        for group,n in [('smm',11),('mysteel',11),('all',1),('drop_pair',5),('drop_month',6)]:
            tab = info[group]['rolling'] if n==11 else info[group]
            require(list(tab)==(METRICS if n in (11,1) else METRICS[:6]),'Coverage')
            for key,r in tab.items():
                require(r['n']==n and -1.<=r['lower']<=r['low']<=r['high']<=r['upper']<=1. and
                        0<=r['minus']<=r['negative']<=n and 0<=r['plus']<=r['positive']<=n and
                        r['plus']+r['minus']+r['flat_possible']<=n and r['positive']+r['negative']<=n,
                        'Sign consistency')
        if quote=='settle':
            for key in ('pq','pi','qi'):
                for group in ('all','drop_pair','drop_month'):
                    require(info[group][key]==v['quotes']['close'][group][key],'Unchanged spot statistics')
    return v


def run(original,new,out,publish=False):
    private_directory(out)
    old,v = inputs(original,new)
    a,b = check_inputs()
    audit = dict(plan=PLAN,sha256_lf=fingerprints(FILES),
                 data=[a['local_sha256']['calendar.csv'],b['local_sha256']['levels.csv']],quotes={})
    panel = []
    for quote in PLAN['quotes']:
        report,table = compare(old,v,quote)
        panel.extend(table)
        audit['quotes'][quote] = report
    require(len(panel)==482,'All leave-out records')
    result = finish(out,audit,{'profiles.csv':panel})
    validate(result)
    if publish:
        write_json(OUT,result)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('original','new','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    run(args.original,args.new,args.out,args.publish)
