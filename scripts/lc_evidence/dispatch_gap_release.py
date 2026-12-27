"""Verify aggregate counts against the explicit schema. Private run is a separate check."""
from pathlib import Path
import argparse
import hashlib
import json
from . import dispatch_gap as g, dispatch_use_bridge as use, dispatch_trade_bridge as trade
from .record import ROOT, read, require, fingerprints, write_json

PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_gap_20261227.json'
SCOPE = ('gap','remaining','gain')
STATES = ('positive','negative','crosses_zero')


def code():
    files = [*g.flow.FILES,*g.old.SOURCE_FILES,g.REG,Path(g.__file__).resolve(),g.catalog.INDEX,
             g.catalog.RECEIPT,*(Path(z.__file__).resolve() for z in (g.catalog,trade,use))]
    return fingerprints(list(dict.fromkeys(files)))


def counts(r, labels, n):
    require(set(r)==set(labels) and all(type(j) is int and 0<=j<=n for j in r.values()) and
            sum(r.values())==n,'Only complete nonnegative integer counts')
    return [r[label] for label in labels]


def project(r):
    local = code()
    require(r['id']==615 and r['sha256_lf']==local,'Current version of the analysis')
    seal = hashlib.sha256(json.dumps(local,sort_keys=True).encode()).hexdigest()
    runs = {}
    for mode in g.MODES:
        for size in (1,4):
            k = mode+str(size)
            a = r['results'][k]
            scope = a['strict']
            require(scope['n']==scope['neighbors']==14,'Same strict support')
            compact = {name:counts(scope[name],STATES,14) for name in SCOPE}
            compact['adjacent'] = counts(scope['consecutive'],('same','opposite','unknown'),12)
            for name in ('lag','lead'):
                q = scope[name]
                require(q['total'] in STATES,'Aggregate interval sign')
                compact[name] = dict(total=q['total'],**{m:counts(q[m],STATES,14)
                                    for m in ('gain','current_better','leave_one_out')})
            for name,n in [('inclusive',21),('market',12),('old_six',6)]:
                section = a[name]
                require(section['n']==n,'Fixed calendar')
                compact[name] = {p:counts(section[p],STATES,n) for p in ('gain','remaining')}
            runs[k] = compact
    return dict(id=615,source_count=len(local),source_sha256_lf=seal,
                order=list(STATES),adjacent_order=['same','opposite','unknown'],
                sample=dict(strict=14,inclusive=21,market=12,old_six=6,adjacent=12),
                results=runs)


def verify(r):
    rows = {}
    def expand(x,n,labels=STATES):
        require(type(x) is list and len(x)==3,'Exactly three categories')
        y = dict(zip(labels,x,strict=True))
        counts(y,labels,n)
        return y
    for k,x in r['results'].items():
        view = dict(n=14,neighbors=14,**{name:expand(x[name],14) for name in SCOPE})
        view['consecutive'] = expand(x['adjacent'],12,('same','opposite','unknown'))
        for field in ('lag','lead'):
            view[field] = dict(total=x[field]['total'],**{m:expand(x[field][m],14)
                               for m in ('gain','current_better','leave_one_out')})
        rows[k] = dict(strict=view)
        for name,n in [('inclusive',21),('market',12),('old_six',6)]:
            rows[k][name] = dict(n=n,**{p:expand(x[name][p],n) for p in ('gain','remaining')})
    require(r==project(dict(id=615,sha256_lf=code(),results=rows)),'Unchanged released schema and source')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--private',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.publish:
        require(args.private is not None,'Supply a fresh, authorized result')
        write_json(PUBLIC,project(read(args.private)))
    data = read(PUBLIC)
    verify(data)
    if args.private:
        require(data==project(read(args.private)), 'Counts differ from the archived run')
    print('Authorized receipt agrees' if args.private else 'Portable schema and sources only')
