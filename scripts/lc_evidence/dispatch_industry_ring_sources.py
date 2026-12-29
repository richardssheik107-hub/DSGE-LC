"""#847. Change complete survey definitions, never splice a single endpoint."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_transfer_evidence as old, dispatch_industry_retention as ret
from .record import ROOT,VERIFY,digest,read,require,fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_ring_sources_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*old.FILES,old.PUBLIC,*ret.FILES,ret.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_ring_sources.py']))
gate,basis = ret.gate,ret.basis


def signature():
    require(read(REG)['id']==847,'Scope fixed after the independent source warning')
    return basis.canonical(fingerprints(FILES))


def boxes(row,scope,mode):
    require(scope in ('RC','RCO') and mode in gate.rings.WIDTHS,'Printed boundaries')
    w = .5 if mode=='printed' else 5.
    v = sum(row[k] for k in scope)
    lo,hi = v-w*len(scope),v+w*len(scope)
    if mode=='printed' and scope=='RCO':
        lo,hi = max(lo,row['T']-w),min(hi,row['T']+w)
    require(0<lo<=hi,'Original total interval')
    return lo,hi


def study_case(t,rows,scope,width):
    b = (t['q']-t['picked']-t['flex'])[:,1:]
    L,U = np.array([boxes(row,scope,width) for row in rows]).T
    allow = ((b>0.)|(L[1:]<=U[:-1])).all(1)
    raw,brief = {},dict(no_gain=int(allow.sum()))
    for key,r in gate.KEEP.items():
        pos,neg = L[1:]>r*U[:-1],U[1:]<r*L[:-1]
        ok,proof = gate.intersection(b,L,U,r)
        signs = gate.sign_cell(b,L,U,r)
        require((~ok|signs.all(1)).all() and (~signs.all(1)|allow).all(),'Nested history')
        brief[key] = dict(direction=(pos.astype(int)-neg.astype(int)).tolist(),
                          individual=signs.sum(0).tolist(),joint_direction=int(signs.all(1).sum()),
                          supported=int(ok.sum()),error=proof['error'])
        raw[key] = proof
    total = sum(rows[0][k] for k in scope)
    raw['free'],wide = ret.diagnostic(b,L/total,U/total)
    brief['flexible'] = wide['either']
    return raw,brief


def compute(lab):
    sig = signature()
    h = basis.folder(lab)
    ret.verify(read(ret.PUBLIC))
    require(old.compute(lab.parent.parent)==read(old.PUBLIC),'Replayed #741')
    reg = read(old.REG)
    reports = old.records(lab.parent.parent,reg)
    out = []
    for ed in 'AB':
        paths,stocks = ret.inputs(lab,ed)
        raw,brief = {},{}
        for meta,table in zip(reg['reports'][1:],reports[1:],strict=True):
            for d,t in paths.items():
                i = list(stocks).index(d)
                dates = list(stocks)[i-1:i+3]
                if dates[-1] not in table:
                    require(d=='2026-02' and meta['cover']=='2026-02-23','No E column')
                    continue
                rows = [table[m] for m in dates]
                eq = [v['R']==stocks[m]['refinery_t'] and v['C']==stocks[m]['downstream_t']
                      for m,v in zip(dates,rows,strict=True)]
                for scope in ('RC','RCO'):
                    for w in gate.rings.WIDTHS:
                        k = '_'.join((meta['cover'],d,scope,w))
                        raw[k],brief[k] = study_case(t,rows,scope,w)
                        brief[k]['same_two_components'] = eq
        file = h/f'replacement{ed}.json'
        basis.seal(file,raw)
        record = dict(id=847,private=digest(file),code=sig,results=brief)
        basis.seal(h/f'replacement_summary{ed}.json',record)
        out.append(record)
    require(out[0]==out[1] and signature()==sig,'Duplicate extraction and analytic checks')
    return out[0]


def verify(d):
    require(d['id']==847 and d['code']==signature() and len(bytes.fromhex(d['private']))==32
            and len(d['results'])==12,'All eligible reports')
    result = {}
    for k,v in d['results'].items():
        for key in gate.KEEP:
            z = v[key]
            require(len(z['direction'])==3 and z['error']<=1.e-8 and
                    0<=z['supported']<=z['joint_direction']<=v['no_gain']<=4096,'Same-address comparisons')
        g = v['flexible']
        require(g['feasible']==4096 and g['reconstruction']<=1.e-8 and g['best']>=0.,'Loss sensitivity')
        if 'printed' in k:
            result[k] = [v['no_loss']['direction'],v['original']['direction'],
                         v['original']['joint_direction'],v['original']['supported'],g['best']]
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Signed archives only')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
