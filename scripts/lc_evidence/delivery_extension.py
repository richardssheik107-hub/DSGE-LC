"""#481. Is there any historical two-age rule compatible with later aggregate releases?

Never insert a missing route quantity. Allocations are existential restrictions
on the same production lot and are saved solely in the private proof archive.
"""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import delivery_balance as history
from . import delivery_vintage as vintage
from .record import (ROOT, VERIFY, digest, read, require, rows, mapped, months, fingerprints,
                     check_hashes, finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_delivery_extension_20261226.json'
require(digest(DOC,True)=='6994cb3ed8647f9f6adec6b0f26db2500afa51a569b969f99b69446702c9d58a',
        'Frozen #481 design')
OUT,P = VERIFY/DOC.name,read(DOC)
LATE = VERIFY/'lc_evidence_emp_late_20261225.json'
FILES = list(dict.fromkeys([*history.FILES,history.OUT,*vintage.FILES,vintage.OUT,LATE,DOC,
                            Path(__file__).resolve(),Path(__file__).with_name('delivery_extension_check.py')]))
DATES = months(*P['window'])
KINDS = P['designs']
LIMIT = P['limits']
T,EPS = LIMIT['tonnes'],LIMIT['lower_months']
require((T,EPS)==(history.T,history.EPS) and len(DATES)==5,'Same retrospective tolerances')
KEY = history.LABELS[:6]
ROUTES = history.route.ROUTES
split = history.split


@dataclass(frozen=True)
class Releases:
    levels: np.ndarray
    q: np.ndarray
    half: np.ndarray
    proxy: np.ndarray

    def for_prefix(self,h,scope):
        q = self.q[:h]
        e = self.half[:h] if scope=='band' else 0.
        return self.levels[:h],q-e,q+e


def releases(study,v):
    directory = study/'数据归档_20261226'/('归档'+v)
    signed = vintage.verify(directory)
    def data(label):
        file = vintage.SUB+'/'+label+'.csv'
        return rows(directory/file,signed['files'][file])
    screened = {(r['数据表'],r['指标'],r['统计期']):r for r in data('正文筛选表')
                if r['统计期'] in DATES and r['数据表'] in ('碳酸锂产量与排产','冶炼厂月库存')
                and r['指标'] in ('调研产量吨','数量吨')}
    require(len(screened)==10 and signed['changed_amounts']==0,'Confirmed survey amounts')
    production = mapped(data('碳酸锂产量与排产'),'统计月')
    stocks = mapped(data('冶炼厂月库存'),'统计月')
    plan = history.src.PIN['live_plan']
    actual = mapped(rows(study/'实据校核_20261225'/('排产'+v)/'issues.csv',
                         read(plan)['local_sha256']['issues.csv']),'target')
    tape = []
    for t in DATES:
        a,q,s = actual[t],production[t],stocks[t]
        for table,col,full in [('碳酸锂产量与排产','调研产量吨',q),('冶炼厂月库存','数量吨',s)]:
            item = screened[table,col,t]
            require(item['单位']=='吨' and float(item['数值'])==float(full[col]) and
                    all(item[k]==full[k] for k in ('发布时点','证据','来源')) and '正文' in item['证据'],
                    'Source, evidence, units, dates')
        require(float(a['reported'])==float(q['调研产量吨']) and a['report_source']==q['来源']
                and a['release'][:16]==q['发布时点'] and s['发布时点'][:7]>t,
                'Prior #359 issue, no forecast substitution')
        tape.append(dict(month=t,stock=float(s['数量吨']),reported=float(a['reported']),
                         half=float(a['actual_half']),q_label=q['证据'],i_label=s['证据'],
                         q_time=q['发布时点'],i_time=s['发布时点'],q_source=q['来源'],i_source=s['来源']))
    th = rows(study/'真实校准_20261225'/('工艺延后'+v)/'th_targets.csv',
              read(LATE)['local_sha256']['th_targets.csv'])
    require([z['month'] for z in th]==DATES and th[0]['issued']=='2026-08-28'
            and th[0]['status']=='paired' and all(not z[k] for z in th[1:] for k in ROUTES),
            'Do not fill later missing routes')
    x = np.array([float(th[0][k]) for k in ROUTES])
    require(min(x)>0 and x.sum()==float(th[0]['total']) and 'recycle' in ROUTES,
            'Printed July total including recycled production')
    levels,q,e = np.array([[r[k] for k in ('stock','reported','half')] for r in tape]).T
    require(min(levels)>0 and (q>e).all() and (e>=0).all(),'Positive observations')
    return Releases(levels,q,e,x/x.sum()),tape


@dataclass(frozen=True)
class Task:
    panel: history.Sample
    fixed: tuple
    line: str
    direction: str
    measured: np.ndarray
    low: np.ndarray
    high: np.ndarray
    proxy: object = None

    def conditions(self):
        a = self.panel
        L,U = self.fixed
        # Eliminate a different b_t each month; the older data stay exact.
        mat = [a.matrix(a.low_flow)/a.qlo[:,None], -a.matrix(a.high_flow)/a.qhi[:,None],
               np.kron(np.eye(8),[[1.,0.],[-1.,1.]])]
        rhs = [a.hi/a.qlo-L,U-a.lo/a.qhi,np.tile([1.,0.],8)]
        if self.line!='joint':
            restricted = history.route.restrict(self.line,self.direction)[:,:16]
            mat.append(restricted)
            rhs.append(np.zeros(len(restricted)))
        return np.vstack(mat),np.concatenate(rhs)

    def layout(self):
        n = len(self.measured)
        eye = np.eye(16+12*n+1)
        return (eye[:16],eye[16:16+4*n].reshape(n,4,-1),
                eye[16+4*n:-1].reshape(n,4,2,-1),eye[-1])

    def outer(self,box,fix_rate=None,fix_share=None):
        """Bound w*s for unobserved shares w and unknown age-specific survival s."""
        H,k = self.conditions()
        S,W,Z,d = self.layout()
        n = len(W)
        R = S[8:].reshape(4,2,-1)
        pieces,values = [],[]
        def add(A,b):
            pieces.append(A.reshape(-1,len(d)))
            values.append(np.broadcast_to(b,A.shape[:-1]).reshape(-1))
        def equal(A,b):
            add(A,b)
            add(-A,-np.asarray(b))
        add(H@S,k)
        left,right = (v.reshape(4,2) for v in box)
        add(R,right)
        add(-R,-left)
        equal(W.sum(1),1.)
        if self.proxy is not None:
            equal(W[0],self.proxy)
        # Rectangular products + monotonicity for the allocated and unallocated portions.
        for edge,sign in [(left,-1.),(right,1.)]:
            f = edge[:,:,None]
            add(sign*(Z-W[:,:,None,:]*f),0.)
            add(sign*(R-Z+W[:,:,None,:]*f),sign*edge)
        add(Z[:,:,1]-Z[:,:,0],0.)
        add((R-Z)[:,:,1]-(R-Z)[:,:,0],0.)
        if fix_rate is not None:
            equal(S,fix_rate)
        if fix_share is not None:
            equal(W,fix_share)
            equal(Z-fix_share[:,:,None,None]*R,0.)
        if fix_rate is not None:
            equal(Z-fix_rate[8:].reshape(4,2,1)*W[:,:,None,:],0.)
        # The inventory equations use a single joint allocation per production month.
        L,U = self.fixed
        for supply,prior,offset,sign in [(self.low,self.panel.low_flow,L,1.),
                                          (self.high,self.panel.high_flow,U,-1.)]:
            current = Z[:,:,0].sum(1)
            before = np.empty_like(current)
            before[0] = prior[-1]@R[:,1]/supply[0]
            before[1:] = Z[:-1,:,1].sum(1)*(supply[:-1]/supply[1:])[:,None]
            add(sign*(current+before)-d,sign*(self.measured/supply-offset))
        upper = np.ones(len(d))
        # Conditional on any historical rates, true assignments are bounded by
        # current and lagged output. Use this bound for dual coefficient corrections.
        upper[-1] = 2.+U+max(self.measured/self.low)+max(max(self.high),self.panel.high_flow[-1].sum())/min(self.low)
        return np.vstack(pieces),np.concatenate(values),upper


def fit(A,b):
    tol = LIMIT['solver_tolerance']
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',
                                category=OptimizeWarning)
        solution = linprog(np.eye(1,A.shape[1],A.shape[1]-1).ravel(),A_ub=A,b_ub=b,
                           bounds=(0.,None),method='highs-ds',
                           options={'threads':1,'primal_feasibility_tolerance':tol,
                                    'dual_feasibility_tolerance':tol})
    require(solution.status in (0,2),'Unexpected solver return '+str(solution.message))
    return solution


def corrected(A,b,limit,solution):
    if not solution.success:
        # A split can remove every historically admissible rate. Certify an
        # empty box separately with a normalized nonnegative separating vector.
        n,m = A.shape
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',
                                    category=OptimizeWarning)
            s = linprog(b,A_ub=-A.T,b_ub=np.zeros(m),A_eq=np.ones((1,n)),b_eq=[1.],
                        bounds=(0.,None),method='highs-ds',options={'threads':1})
        if not s.success:
            return None
        dual = -np.maximum(s.x,0.)
        cost = np.zeros(m)
    else:
        dual = np.minimum(solution.ineqlin.marginals,0.)
        cost = np.zeros(len(limit))
        cost[-1] = 1.
    floor = float(dual@b-np.maximum(A.T@dual-cost,0.)@limit)-LIMIT['dual_buffer']
    if floor>EPS:
        return dict(kind='margin' if solution.success else 'empty',lower=floor,dual=dual.tolist())
    return None


def try_witness(problem, x):
    from .delivery_extension_check import witness
    rates = x[:16]
    weights = x[16:16+4*len(problem.measured)].reshape(-1,4)
    evidence = dict(kind='possible',rates=rates.tolist(),weights=weights.tolist())
    return evidence if witness(problem,evidence,False) else None


def search(problem):
    explored = 0
    def visit(box,depth):
        nonlocal explored
        if explored>=LIMIT['nodes_per_prefix']:
            return dict(kind='open')
        explored += 1
        A,b,limit = problem.outer(box)
        sol = fit(A,b)
        exclusion = corrected(A,b,limit,sol)
        if exclusion:
            return exclusion
        if not sol.success:
            return dict(kind='open')
        direct = try_witness(problem,sol.x)
        if direct:
            return direct
        # Since w and s are both unknown, feasibility of the relaxation alone
        # proves nothing. Keep only an explicit common cohort witness.
        rates = sol.x[:16]
        for _ in range(LIMIT['alternating_rounds']):
            fit1 = fit(*problem.outer(box,fix_rate=rates)[:2])
            if not fit1.success:
                break
            proof = try_witness(problem,fit1.x)
            if proof:
                return proof
            w = fit1.x[16:16+4*len(problem.measured)].reshape(-1,4)
            fit2 = fit(*problem.outer(box,fix_share=w)[:2])
            if not fit2.success:
                break
            proof = try_witness(problem,fit2.x)
            if proof:
                return proof
            if max(abs(rates-fit2.x[:16]))<1.e-10:
                break
            rates = fit2.x[:16]
        if depth>=LIMIT['depth']:
            return dict(kind='open')
        n = len(problem.measured)
        w = sol.x[16:16+4*n].reshape(n,4)
        z = sol.x[16+4*n:-1].reshape(n,4,2)
        residual = abs(z-w[:,:,None]*sol.x[8:16].reshape(4,2)).max(0).ravel()
        j = int(np.argmax(residual))
        if residual[j]<1.e-10 or box[1,j]-box[0,j]<1.e-10:
            return dict(kind='open')
        left,right = box.copy(),box.copy()
        left[1,j] = right[0,j] = box[:,j].mean()
        first = visit(left,depth+1)
        if first['kind']=='possible':
            return first
        second = visit(right,depth+1)
        if second['kind']=='possible':
            return second
        if 'open' in (first['kind'],second['kind']):
            return dict(kind='open')
        return dict(kind='partition',column=j,left=first,right=second)
    proof = visit(np.stack([np.zeros(8),np.ones(8)]),0)
    state = proof['kind'] if proof['kind'] in ('possible','open') else 'excluded'
    return state,proof,explored

def key(z):
    return tuple(z[k] for k in KEY)


def follow(study,v,base):
    from .delivery_extension_check import review
    report = history.validate(read(history.OUT))
    require(read(base/'audit.json')==report and not base.resolve().is_relative_to(ROOT),
            'Signed #477 comparison')
    previous = [z for z in rows(base/'balances.csv',report['local_sha256']['balances.csv'])
                if z['test']=='free']
    flags = {key(z):z['status'] for z in previous}
    require(len(flags)==len(previous)==520,'Every #477 history')
    supplies,tape = releases(study,v)
    ledger = []
    for k,a,bands,_,old in history.cases(study,v):
        for dom in history.DOMAINS:
            tag = (*k,dom)
            accepted = flags.pop(tag)
            old_test = history.solve(a,*k[-2:],bands[dom],'free')
            require(old_test['status']==accepted,'Reproduced historical admissibility')
            for design,h in product(KINDS,range(1,len(DATES)+1)):
                label = dict(zip(KEY,tag),history=accepted,design=design,h=h)
                if accepted!='zero':
                    state = 'failed_history' if accepted=='positive' else 'open_history'
                    proof,detail,nodes = {},{},0
                else:
                    require(dom!='dated','No extrapolation of dated model series')
                    proxy = supplies.proxy if design=='july_proxy' else None
                    problem = Task(a,bands[dom],*k[-2:],*supplies.for_prefix(h,k[2]),proxy)
                    state,proof,nodes = search(problem)
                    detail = review(problem,state,proof)
                ledger.append(dict(**label,status=state,nodes=nodes,details=json.dumps(detail,allow_nan=False),
                                   proof=json.dumps(proof,allow_nan=False)))
    require(not flags and len(ledger)==5200,'All histories retained')
    return ledger,tape


def summarize(ledger):
    index = {(key(z),z['design'],int(z['h'])):z for z in ledger}
    require(len(index)==len(ledger)==5200,'No missing cells')
    cases = []
    for dom in history.DOMAINS:
        keys = [(*k,*rule,dom) for k in product(split.SOURCES,history.src.GROUPS,split.prior.SCOPES)
                for rule in history.RULES]
        for k in keys:
            for design in KINDS:
                chain = [index[k,design,h]['status'] for h in range(1,6)]
                for j,t in enumerate(chain):
                    require(t!='excluded' or 'possible' not in chain[j:],'Every prefix is necessary')
                if design=='july_proxy':
                    for j,t in enumerate(chain):
                        require(t!='possible' or index[k,'arbitrary',j+1]['status']!='excluded',
                                'July proxy is a subset')
        for design in KINDS:
            for h in range(1,6):
                states = [index[k,design,h] for k in keys]
                count = [sum(x['status']==t for x in states)
                         for t in ('failed_history','open_history','excluded','possible','open')]
                cases.append(dict(domain=dom,design=design,h=h,outcomes=count,
                            joint=sum(x['route']=='joint' and x['status']=='possible' for x in states),
                            steel=sum(x['source']=='steel' and x['status']=='possible' for x in states)))
    return cases


def compute(study,v,base):
    ledger,tape = follow(study,v,base)
    rec = dict(id=481,sha256_lf=fingerprints(FILES),history=520,checks=len(ledger),
               attempted=sum(z['history']=='zero' for z in ledger),cases=summarize(ledger))
    return rec,{'bounds.csv':ledger,'labels.csv':tape}


def validate(r):
    check_hashes(r,FILES)
    raw = history.validate(read(history.OUT))
    vintage.validate(read(vintage.OUT))
    require(set(r)=={'id','sha256_lf','history','checks','attempted','cases','local_sha256'}
            and r['id']==481 and r['history']==520 and r['checks']==5200
            and len(r['cases'])==50 and set(r['local_sha256'])=={'bounds.csv','labels.csv'}
            and all(len(bytes.fromhex(q))==32 for q in r['local_sha256'].values()),
            'Grouped extension with no fitted inputs')
    total = 0
    verified = {}
    for z,(d,design,h) in zip(r['cases'],product(history.DOMAINS,KINDS,range(1,6)),strict=True):
        require(set(z)=={'domain','design','h','outcomes','joint','steel'}
                and (z['domain'],z['design'],z['h'])==(d,design,h),'All cutoffs')
        v = z['outcomes']
        old = [x['free'] for x in raw['cases'] if x['domain']==d]
        require(len(v)==5 and sum(v)==104 and all(type(i) is int and i>=0 for i in v)
                and v[:2]==[sum(x[i] for x in old) for i in (1,2)]
                and all(type(z[k]) is int and max(0,v[3]+n-104)<=z[k]<=min(v[3],n)
                        for k,n in [('joint',8),('steel',52)]),'Original and extended classifications')
        total += sum(v[2:])
        for shorter in range(1,h):
            previous = verified[d,design,shorter]
            require(v[3]<=previous[3]+previous[4],'Earlier necessary conditions')
        if design=='july_proxy':
            baseline = verified[d,'arbitrary',h]
            require(v[3]<=baseline[3]+baseline[4],'No gain from restriction')
        verified[d,design,h] = v
    require(total==r['attempted'],'Retained histories times ten')
    return r


def audit(study=None,folders=()):
    from .delivery_extension_check import review
    report = validate(read(OUT))
    if study is None:
        return dict(checked=report['attempted'],private=False)
    require(len(folders)==2 and folders[0].resolve()!=folders[1].resolve(),'A and B')
    for v,path in zip('AB',folders,strict=True):
        require(not path.resolve().is_relative_to(ROOT) and read(path/'audit.json')==report,'Both signed editions')
        bound = rows(path/'bounds.csv',report['local_sha256']['bounds.csv'])
        saved = rows(path/'labels.csv',report['local_sha256']['labels.csv'])
        data,labels = releases(study,v)
        require(saved==[{k:str(t) for k,t in z.items()} for z in labels]
                and summarize(bound)==report['cases'],'Predeclared coverage')
        lookup = {k:(a,bands) for k,a,bands,_,_ in history.cases(study,v)}
        for z in bound:
            if z['history']!='zero':
                require(z['status'] in ('failed_history','open_history') and z['proof']=='{}','Unavailable history')
                continue
            k = key(z)
            a,bands = lookup[k[:5]]
            p = Task(a,bands[k[-1]],*k[3:5],*data.for_prefix(int(z['h']),k[2]),
                     data.proxy if z['design']=='july_proxy' else None)
            require(review(p,z['status'],json.loads(z['proof']))==json.loads(z['details']),
                    'Replayed private certificate')
    return dict(checked=report['attempted'],private=True)


def run(study,v,base,dest,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and (v=='B')==(match is not None)
            and (not publish or match is not None),'Independent private runs')
    result,tables = compute(study,v,base)
    final = validate(finish(private_directory(dest),result,tables))
    if match:
        require(match.resolve()!=dest.resolve() and not match.resolve().is_relative_to(ROOT)
                and read(match/'audit.json')==final and all(digest(match/k)==h
                for k,h in final['local_sha256'].items()),'A/B evidence')
        if publish:
            if OUT.exists():
                require(read(OUT)==final,'Keep prior certificates')
            else:
                write_json(OUT,final)
    print(v,'verified',final['attempted'],'conditional screens')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('study','base','dest'):
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    a = cli.parse_args()
    run(a.study,a.version,a.base,a.dest,a.match,a.public)
