"""Separate fixed stock coverage from a decision about when to release finished goods."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_frontier as ff
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,require,write_json)

fr,qa = ff.fr,ff.qa
OUT = VERIFY/'lc_evidence_feed_book_20261223.json'
FILES = [*ff.FILES,ff.OUT,Path(__file__).resolve()]
PLAN = dict(window='extended',target='routes',ceiling='max',news='all',
            measurements=['common_last','monthly'],diagnostic=[0.,.01,.05],
            load=[0.,.5],waiting=68,
            description='After seeing the convex screen, check QS and QS + PS/2. '
                        'Diagnostic perturbations are not new acceptance tolerances. '
                        'One full week/month survey is used at a time. '
                        'All agents use the same news mix within a given model.')


def candidates(v,dist):
    return [k for k,s in v['cases'].items()
            if s['windows'][PLAN['window']][PLAN['news']][PLAN['target']]['errors'][PLAN['ceiling']]['value']
            <=dist+ff.PLAN['tol']]


def components(a,y):
    """Return log linear responses for separately normalised stock and delivery blocks."""
    m = a.m
    def cols(k):
        return y[:,:,fr.fa.MEASURES.index(k)]
    def start(k):
        return float(a.anchor[k][0])
    def tons(k):
        return cols(k)*start(k)
    free,lock = cols('inv'),cols('earmarked')
    due = cols('due')
    sale = start('physical_delivery')-m.tau*start('due')
    require(0.<m.tau<1. and min(sale,start('due'),start('inv'),start('earmarked'),start('client'))>0.,
            'Positive stationary groups')
    own = (tons('physical_delivery')-m.tau*tons('due'))/sale
    issue = tons('q')-tons('physical')
    issue[1:] += m.loss*tons('physical')[:-1]
    for check in [cols('earmarked')-cols('client'),
                  tons('physical')-tons('earmarked')-tons('client')-tons('inv'),
                  issue-tons('physical_delivery'),issue-tons('due')-tons('ds'),
                  sale*own-(1.-m.tau)*tons('due')-tons('ds')]:
        close(abs(check).max(),0.,1.e-11)
    yield 'free',free
    yield 'locked',lock
    for k,v in [('free_previous',free),('locked_previous',lock)]:
        yield k,np.vstack([np.zeros_like(v[:1]),v[:-1]])
    for label,seq in [('client',due),('seller',own)]:
        total = np.zeros_like(seq)
        for length in range(1,PLAN['waiting']+1):
            total[length-1:] += seq[:len(seq)+1-length]
            yield label+'_'+str(length),total/length


def scores(a,y,g,dates):
    block = np.delete(y[:,:,:13],3,axis=1).transpose(0,2,1)
    close(abs(fr.am.moments(block,dates)-g).max(),0.,1.e-11)
    names,projection = [],[]
    for label,seq in components(a,y):
        block[:,2,:] = np.delete(seq,3,axis=1)
        s = fr.am.moments(block,dates)
        names.append(label)
        projection.append(s[:,[qa.PS,qa.QS]].T/g[:,qa.P])
    return names,np.array(projection)


def constraint(entry,g,t,limit,dist):
    C,v = ff.compile_window(entry,g)
    eq = ff.rows(g,t,ff.SETS[PLAN['target']])
    A = np.vstack([C,-C])-limit*v
    b = np.zeros(len(A))
    E = np.ones((1,len(v)))
    d = np.ones(1)
    if dist:
        A = np.vstack([A,eq,-eq])
        b = np.r_[b,np.full(2*len(eq),dist)]
    else:
        E = np.vstack([E,eq])
        d = np.r_[d,np.zeros(len(eq))]
    return A,b,E,d


def observations(stock):
    session = stock['sessions'][PLAN['window']]
    return {k:[t[qa.QS]+f*t[qa.PS] for f in PLAN['load']]
            for k in PLAN['measurements'] for t in [session[k][-1]]}


def study(v,ref=None):
    first = ref is None
    stock,source,levels = ff.sources()
    names = ['free','locked','free_previous','locked_previous']+[
        n+'_'+str(i+1) for n in ['client','seller'] for i in range(PLAN['waiting'])]
    actual = observations(stock)
    if first:
        ref = dict(sha256_lf=fingerprints(FILES),plan=PLAN,measures=names,target=actual,windows={})
    else:
        check_hashes(ref,FILES)
        require(ref['plan']==PLAN and ref['measures']==names and ref['target']==actual and
                list(ref['windows'])==list(map(str,PLAN['diagnostic'])),'Study')
    outputs,cache = [],{}
    w = PLAN['window']
    require(PLAN['waiting']==qa.PERIODS[w][1],'End of window')
    for dist in PLAN['diagnostic']:
        if first:
            ref['windows'][str(dist)] = {}
        cases = ref['windows'][str(dist)]
        feasible = candidates(v,dist)
        if not first:
            require(list(cases)==feasible,'No excluded designs')
        for key in feasible:
            g,t = ff.prepare(w,key,stock,source)
            if key not in cache:
                a = fr.fa.Access(*fr.CASES[key])
                z,y = fr.solve(a,fr.derivatives(a),fr.forcing())
                labels,score = scores(a,y,g,qa.PERIODS[w])
                require(labels==names,'Order')
                cache[key] = score
            linear = constraint(v['cases'][key],g,t,levels[PLAN['ceiling']],dist)
            if first:
                cases[key] = {str(j):{} for j in PLAN['load']}
            for j in PLAN['load']:
                parts = cases[key][str(j)]
                worst = 0.
                for label,(p,q) in zip(names,cache[key],strict=True):
                    prob = (q+j*p,*linear)
                    if first:
                        parts[label] = ff.result(*prob)
                    _,gap = ff.assess(parts[label],*prob)
                    worst = max(worst,gap)
                    outputs.append(dict(key=key,dist=dist,measure=label,coefficient=j,
                                        value=parts[label]['value'],gap=gap))
                require(list(parts)==names,'Components')
                if first:
                    print(key,dist,j,min(s['value'] for s in parts.values()),worst,flush=True)
    return ref,outputs


def validate(report):
    v = read(ff.OUT)
    check_hashes(v,ff.FILES)
    return study(v,report)[0]


def run(out):
    private_directory(out)
    v = ff.validate(read(ff.OUT))
    rec,log = study(v)
    return finish(out,validate(rec),{'book.csv':log})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.out is None:
        require(not args.publish,'Use fresh solution')
        validate(read(OUT))
    else:
        result = run(args.out)
        if args.publish:
            write_json(OUT,result)
