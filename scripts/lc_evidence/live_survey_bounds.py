"""#460. Verify remaining survey inequalities on both sides of the paired loss."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import live_survey_mixture as m
from .record import (ROOT, VERIFY, read, rows, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_survey_bounds_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*m.FILES,m.OUT,DOC,Path(__file__).resolve()]
T = m.CFG['certificate']
CODES = m.STATES
LIM = 2047


def partition(split,vertices,lo,hi):
    if split=='alpha':
        mid = (lo+hi)/2.
        require(lo<mid<hi,'Positive length')
        return (vertices,lo,mid),(vertices,mid,hi)
    i,j = split
    require(0<=i<j<len(vertices),'Bisection edge')
    left,right = vertices.copy(),vertices.copy()
    left[i] = right[j] = (vertices[i]+vertices[j])/2.
    return (left,lo,hi),(right,lo,hi)


def coefficients(data,v,lo,hi,tangent=None):
    """Upper triangle of homogeneous form; rows may be global minorants."""
    l,q = m.forms(*data)
    if tangent is not None:
        r,d,a = data
        deviation = d+a-(tangent@(d+a))[:,None,:]
        q -= (deviation@deviation.transpose(0,2,1))/np.square(r).sum(1)[:,None,None]
    i,j = np.triu_indices(len(v))
    level = l@v.T
    initial = (level[:,i]+level[:,j])/2.
    slope = (v@q@v.T)[:,i,j]
    return np.hstack([initial+k*slope for k in ([lo,hi] if hi>lo else [lo])])


def strategy(matrix):
    k,size = matrix.shape
    outcome = linprog(np.r_[np.zeros(size),1.],
                      A_ub=np.column_stack([matrix,-np.ones(k)]),b_ub=np.zeros(k),
                      A_eq=[np.r_[np.ones(size),0.]],b_eq=[1.],
                      bounds=[(0.,None)]*size+[(None,None)],method='highs')
    require(outcome.success,'LP solver issue; cannot certify')
    return m.normal(-outcome.ineqlin.marginals),m.normal(outcome.x[:-1])


def witness(data,w,a):
    if a>0. and max(m.direct(*data,w,a))< -m.CFG['witness']:
        return ('feasible',dict(weights=w.tolist(),alpha=float(a)))


def solve(data,flexible):
    n = data[1].shape[1]
    nodes = [0]
    def visit(v,lo,hi,depth):
        nodes[0] += 1
        if depth>22 or nodes[0]>LIM:
            return ('undetermined',{})
        matrix = coefficients(data,v,lo,hi)
        i,j = np.triu_indices(n)
        planes = []
        while True:
            dual,distribution = strategy(matrix)
            if min(dual@matrix)>T:
                return 'excluded',dict(planes=planes,dual=dual.tolist())
            pairs = distribution.reshape(-1,len(i))
            a = lo if hi==lo else lo+(hi-lo)*pairs[-1].sum()
            mass = pairs.sum(0)
            w = m.normal((mass@(v[i]+v[j]))/2.)
            found = witness(data,w,a)
            if found:
                return found
            if len(planes)==12 or any(np.linalg.norm(w-old)<1.e-9 for old in planes):
                break
            plane = coefficients(data,v,lo,hi,w)
            if (plane@distribution).max()<=1.e-10:
                break
            matrix = np.vstack([matrix,plane])
            planes.append(w.tolist())
        # Split alpha to prevent incompatible scales from different weight pairs.
        score = mass*np.square(v[i]-v[j]).sum(1)
        if hi>lo and ((hi-lo)>.02 or score.max()<1.e-10):
            split = 'alpha'
        else:
            if score.max()<1.e-15:
                return 'undetermined',{}
            best = int(np.argmax(score))
            split = [int(i[best]),int(j[best])]
        left,right = partition(split,v,lo,hi)
        s0,f0 = visit(*left,depth+1)
        if s0=='feasible':
            return s0,f0
        s1,f1 = visit(*right,depth+1)
        if s1=='feasible':
            return s1,f1
        if s0==s1=='excluded':
            return 'excluded',dict(split=split,left=f0,right=f1)
        return 'undetermined',{}
    return visit(np.eye(n),0. if flexible else 1.,1.,0)


def verify(data,flexible,status,proof):
    n = data[1].shape[1]
    def prob(x):
        return min(x)>=0. and abs(sum(x)-1.)<1.e-10
    if status=='feasible':
        w = np.array(proof['weights'])
        a = proof['alpha']
        require(len(w)==n and prob(w) and 0.<a<=1. and (flexible or a==1.)
                and max(m.direct(*data,w,a))< -m.CFG['witness'],'Strict paired improvements')
        return
    if status=='undetermined':
        require(not proof,'Empty undecided record')
        return
    require(status=='excluded','Outcome')
    r,d,a = data
    den = (r*r).sum(1)
    def check(node,v,lo,hi):
        if 'split' in node:
            for key,part in zip(('left','right'),partition(node['split'],v,lo,hi),strict=True):
                check(node[key],*part)
            return
        dual = np.asarray(node['dual'])
        planes = node['planes']
        require(prob(dual) and len(dual)==(1+len(planes))*len(r) and len(planes)<=12,'Bound weights')
        # Check every ordered pair in residual space rather than using the LP matrix.
        delta,moving = v@d,v@a
        first = (r[:,None,:]*delta).sum(2)
        line = -(first[:,:,None]+first[:,None,:])
        slope = (delta+moving)@(delta+moving).transpose(0,2,1)-moving@moving.transpose(0,2,1)
        for alpha in {lo,hi}:
            full = line+alpha*slope
            bound = np.einsum('k,kij->ij',dual[:len(r)]/den,full)
            for z,weights in zip(planes,dual[len(r):].reshape(len(planes),len(r)),strict=True):
                require(len(z)==n and prob(z),'Valid supporting point')
                gap = delta+moving-(np.asarray(z)@(d+a))[:,None,:]
                val = full-alpha*(gap@gap.transpose(0,2,1))
                bound += np.einsum('k,kij->ij',weights/den,val)
            require(bound.min()>T,'All pairs strictly excluded')
    check(proof,np.eye(n),0. if flexible else 1.,1.)

def data_for(data,windows,row,items):
    obs = m.sample(data,windows[row['window']],row['scope'],row['clock'])
    return tuple(x[list(items)] for x in obs)


def run(study,version):
    ref = m.validate(read(m.OUT))
    data = m.s.load(study,version)
    masks = m.s.windows(data[3])
    previous = rows(study/'实据校核_20261225'/('调查混合'+version)/'proof.csv',ref['local_sha256']['proof.csv'])
    require(m.counts(previous)==ref['totals'],'Frozen earlier results')
    public = []
    detailed = []
    def assess(row,items):
        tag = {k:row[k] for k in ['window','scope','clock','scale']}
        selected = data_for(data,masks,tag,items)
        flex = tag['scale']=='flexible'
        status,proof = solve(selected,flex)
        verify(selected,flex,status,proof)
        detailed.append(dict(**tag,items=json.dumps(items),status=status,proof=json.dumps(proof)))
        return status
    for row in previous:
        items = list(range(m.METHODS[row['targets']]))
        if row['status']=='undetermined':
            row['status'] = assess(row,items)
            public.append(row['status'])
        else:
            row['margin'] = float(row['margin'])
            m.verify(row,data_for(data,masks,row,items))
    print('Open cases revisited',len(public),flush=True)
    checks = {}
    for clock in ['last','proportional']:
        pairs = {}
        for i in [1,2]:
            for ids in combinations(range(7),i):
                tag = dict(window='paired',scope='all',scale='flexible',clock=clock)
                pairs['+'.join(map(str,ids))] = assess(tag,list(ids))
        checks[clock] = pairs
    results = {}
    for key in m.METHODS:
        items = [r for r in previous if r['targets']==key]
        results[key] = dict(total=m.counts(items),
              extended=m.counts([r for r in items if r['window']=='extended']),
              removals=m.counts([r for r in items if r['window'].startswith('without_')]))
    return dict(sha256_lf=fingerprints(FILES),prior=ref['totals'],
                revised=[public.count(k) for k in CODES],totals=m.counts(previous),
                status=CODES,summary=results,screens=checks),{'cases.csv':detailed}


def validate(report):
    check_hashes(report,FILES)
    prior = m.validate(read(m.OUT))['totals']
    counts = report['revised']
    require(report['prior']==prior and report['status']==CODES and len(counts)==3 and min(counts)>=0
            and sum(counts)==prior[-1]==47 and np.array_equal(np.array(prior[:2]+[0])+counts,
            report['totals']),'Account for all earlier outcomes')
    require(list(report['summary'])==list(m.METHODS) and
            list(report['screens'])==['last','proportional'],'Release scope')
    totals = np.zeros(3,int)
    for key,item in report['summary'].items():
        for field,n in [('total',144),('removals',120),('extended',8)]:
            require(len(item[field])==3 and min(item[field])>=0 and sum(item[field])==n,'Every group')
        rest = np.array(item['total'])-item['removals']-item['extended']
        require(rest.min()>=0 and np.array_equal(rest,sum((np.array([
                row[key]['main'][:2].count(k) for k in CODES]) for row in read(m.OUT)['panels'].values()),
                start=np.zeros(3,int))),'Keep already settled windows')
        totals += item['total']
    require(np.array_equal(totals,report['totals']),'Revised totals')
    for screen in report['screens'].values():
        ids = ['+'.join(map(str,t)) for n in [1,2] for t in combinations(range(7),n)]
        require(list(screen)==ids and all(screen[k] in CODES for k in ids),'All singletons and pairs')
        for key in ids:
            if screen[key]=='feasible':
                require(all(screen[i]!='excluded' for i in key.split('+')),'Nested comparisons')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Private proof trees')
    result,tables = run(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
