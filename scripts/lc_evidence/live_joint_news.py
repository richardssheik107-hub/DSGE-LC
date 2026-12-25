"""#430. Resolve demand, cost and investment siblings with the same published plan."""
import argparse
from pathlib import Path

import numpy as np

from . import live_scale_decision as h
from .record import (ROOT,VERIFY,require,digest,read,fingerprints,
                     private_directory,finish,write_json,months)

DOC = ROOT/'references/lc_evidence_live_joint_news_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*h.FILES,DOC,Path(__file__).resolve()]
src,same = h.src,h.same
fields = h.names[:4]


def shifted(m,state,capital,signal):
    x = state.copy()
    old = h.net.capacity(x,m.p.ramp_weights)
    x[6] += old*np.expm1(capital)
    x[17] = state[4]*np.exp(signal)
    same(np.log(h.net.capacity(x,m.p.ramp_weights)/old),capital)
    same(np.log(x[17]/state[4]),signal)
    np.testing.assert_array_equal(np.delete(x,[6,17]),np.delete(state,[6,17]))
    return x


def children(t,base):
    t.s = t.center.copy()
    z = t.allocation(t.s[None],base[0])
    x = t.m.successors(t.s[None],z)[0]
    require(x.shape==(16,27),'All contemporaneous states')
    same(np.delete(x[1::2],3,axis=1),np.delete(x[::2],3,axis=1))
    same(x[1::2],t.move(t.s[None],z)[0])
    same(x[:,0]-.8*t.s[0],np.asarray(t.m.primitive[0])*t.m.eps[:,0]/4.)
    np.testing.assert_array_equal(t.m.eps[:8,1:],t.m.eps[8:,1:])
    same(t.m.eps[:,0],np.repeat([-1.,1.],8))
    return x,h.physical(t,base)


def branch(t,base,index,mode,i,j,states,reference,capital,signal,folder,solve):
    high,low = [shifted(t.m,states[2*j+sign],capital,signal) for sign in [1,0]]
    t.s = high.copy()
    calls = []
    for seed,v in [('subtree',src.base.child(base,j)),('anchor',base)]:
        target = folder/f'm{i:02}'/f'b{j}'/seed
        meta = dict(index=index,arm=mode,month=i,branch=j,seed=seed,policy=t.artifact,
                    anchor=t.origin,sha256_lf=fingerprints(FILES),signal=signal,capital=capital)
        if solve and not (target/'audit.json').exists():
            r,u = src.solve(t,target,meta,v)
        else:
            r,u = src.recover(t,target,meta,True)
        line = dict(seed=seed,audit=digest(target/'audit.json'),**{k:r[k] for k in
                    ('check','limit','accepted','error') if k in r})
        calls.append(line)
        if u is None:
            continue
        current = h.physical(t,u)
        t.s = low.copy()
        companion = src.check.tree(t,t.state(u),u)
        mate = t.errors(t.state(u),u)['limit']
        same(h.physical(t,u),current)
        line['twin'] = dict(peak=mate,failed=companion['failed'],bad=companion['bad'],
                            branches=companion['branches'])
        t.s = high.copy()
        if companion['bad'] or companion['failed'] or mate>src.base.op.T['raw']:
            line['accepted'] = False
            continue
        y = h.values(reference,current,0.)[:4]
        same(y[:3],np.log(current[:3])-np.log(reference[:3]))
        return y,calls
    return None,calls


def run(study,index,mode,version,folder,solve):
    plan,_,_,_,adaptive,_ = h.inputs(study,version)
    t,base,_,_ = src.build(study,index,version)
    states,reference = children(t,base)
    all_calls,table = [],[]
    for i,m in enumerate(months(*P['dates'])):
        growth,signal,external = h.assign(mode,plan[i],0.,adaptive[i])
        require(not external,'No observation scaling')
        for j in range(8):
            outcome,calls = branch(t,base,index,mode,i,j,states,reference,
                                  growth,signal,folder,solve)
            all_calls.extend(calls)
            table.append(dict(month=m,branch=j,plan=signal,capital=growth,
                         accepted=int(outcome is not None),attempts=len(calls),
                         **dict(zip(fields,[None]*4 if outcome is None else outcome,strict=True))))
        print('Siblings',index,mode,i,sum(r['accepted'] for r in table),flush=True)
    summary = h.ref.panel.archive.stats.summary(all_calls)
    twins = [r['twin'] for r in all_calls if 'twin' in r]
    summary.update(other=len(twins),twin_branches=sum(r['branches'] for r in twins),
                   twin_rejected=sum(bool(r['failed'] or r['bad'] or r['peak']>src.base.op.T['raw'])
                                     for r in twins),
                   complete=sum(all(r['accepted'] for r in table[k:k+8]) for k in range(0,len(table),8)))
    require(len(table)==184 and summary['solved']==sum(t['accepted'] for t in table),'All 23 x 8')
    return dict(sha256_lf=fingerprints(FILES),arm=mode,index=index,origin=t.origin,stats=summary),table


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--index',type=int,choices=P['cases'],required=True)
    parser.add_argument('--arm',choices=P['arms'],required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--solve',action='store_true')
    a = parser.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT) and not a.dest.resolve().is_relative_to(ROOT),
            'Private experiment')
    d = a.arm+str(a.index)
    target = private_directory(a.dest/d)
    report,table = run(a.study,a.index,a.arm,a.version,a.archive/d,a.solve)
    finish(target,report,{'siblings.csv':table})
