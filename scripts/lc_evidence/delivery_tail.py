"""#483. Additional factory-stock roots on both sides of the reference solution."""
import argparse
from pathlib import Path
from . import delivery_book as b, delivery_clock as clk
from .record import (ROOT, VERIFY, digest, fingerprints, mapped, months, read, require,
                     rows, write_json)

DOC = ROOT/'references/lc_evidence_delivery_tail_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*b.FILES,*clk.FILES,clk.OUT,DOC,Path(__file__).resolve()]))
DATES = months(*P['months'])


def sources(study,v):
    folder = study/'数据归档_20261226'/('归档'+v)
    b.vintage.verify(folder)
    sub = folder/'10_surveys'
    actual,stock = [mapped(rows(sub/f),'统计月') for f in ('碳酸锂产量与排产.csv','冶炼厂月库存.csv')]
    return actual,stock,clk.inputs(study,v)


def vintages(study,v):
    actual,stock,clock = sources(study,v)
    seq = months('2026-05',DATES[-1])
    data = {}
    for i,d in enumerate(DATES):
        first,root = seq[i:i+2]
        old,prev,plan = stock[first],actual[first],actual[root]
        stamps = []
        for r in (old,prev,plan,stock[root],stock[d],actual[d]):
            c = clock[r['来源']]
            require(c['period']==r['统计月'] and c['shown']==r['发布时点'] and
                    c['screened']=='1' and c['safe_day']>=r['发布时点'][:10],'Dated body')
            stamps.append(c['safe_day'])
        require(max(stamps[:2])<plan['发布时点'][:10] and
                prev['下月']==root and plan['下月']==d,'Opening known by both clocks')
        require((d>='2026-09')==('登录' in stock[d]['证据']),'Stock evidence upgrades')
        data[d] = dict(date=d,root=root,month=first,layer=0,
                       opening=float(old['数量吨'])/float(prev['调研产量吨']),
                       published=old['发布时点'],volume_release=prev['发布时点'],
                       deadline=plan['发布时点'],source=old['来源'],plan_source=prev['来源'],
                       safe=stamps[:3])
    return data


def construct(study,v,ix,mode,depth):
    t,u = b.construct(study,v,ix,mode,depth)
    t.names = fingerprints(FILES)
    return t,u


def schedule(data,at):
    keys = sorted(data,key=lambda d:(data[d]['opening'],d))
    return [[k for k in keys if data[k]['opening']>=at],
            [k for k in reversed(keys) if data[k]['opening']<at]]


def replay(data,at,origin,solve):
    """The callback runs a trial or verifies a saved decision at the exact target."""
    anchor = solve('base',at,0,origin)
    require(anchor is not None,'Same anchor required')
    records = {}
    for group in schedule(data,at):
        current,stamp = at,anchor
        for key in group:
            goal = data[key]['opening']
            step,tries,keep = .10,0,{}
            while True:
                amount = min(goal,current+step) if goal>current else max(goal,current-step)
                name = f'{key}/start{tries:02}'
                z = solve(name,amount,0,stamp)
                tries += 1
                if z is not None:
                    current,stamp,step = amount,z,.10
                    if current==goal:
                        keep['0'] = name
                        break
                else:
                    step = abs(amount-current)/2
                    if step<.0125-1.e-12:
                        break
            if '0' in keep:
                for sign in b.P['offsets'][1:]:
                    name = key+'/shift'+str(sign)
                    z = solve(name,goal,sign,stamp)
                    if z is None:
                        mid = solve(name+'_half',goal,sign/2,stamp)
                        if mid is not None:
                            name += '_retry'
                            z = solve(name,goal,sign,mid)
                    if z is not None:
                        keep[str(sign)] = name
            records[key] = dict(keep=keep,target=data[key],baseline_attempts=tries)
    return records

def run(study,archive,ix,mode,depth,resume):
    dest = b.group(archive,ix,mode,depth)
    require(not dest.resolve().is_relative_to(ROOT) and (resume or not dest.exists()),
            'Fresh private run or verified resume')
    t,initial = construct(study,'A',ix,mode,depth)
    data = vintages(study,'A')
    at = b.inventory_anchor(t)
    require([len(x) for x in schedule(data,at)]==[4,1],'Two directions')
    for item in data.values():
        for sign in b.P['offsets']:
            b.inherited(t,item['opening'],sign)
    history = []
    seeds = {t.origin:initial}

    def trial(name,cover,offset,source):
        path = dest/name
        if resume and (path/'audit.json').is_file():
            r,u = b.read_trial(t,path,cover,offset,source)
        else:
            r,u = b.one(t,path,cover,offset,seeds[source],source)
        history.append(dict(path=name,audit=digest(path/'audit.json'),passed=r['passed'],
                            artifact=r.get('artifact'),previous=source))
        if r['passed']:
            if offset==0 or abs(offset)==.5:
                seeds[r['artifact']] = u
            return r['artifact']
        return None

    records = replay(data,at,t.origin,trial)
    outcome = dict(sha256_lf=t.names,ix=ix,mode=mode,depth=depth,origin=t.origin,
                   attempts=history,calendar=records,policy=t.artifact)
    if (dest/'index.json').exists():
        require(read(dest/'index.json')==outcome,'Replayed index')
    else:
        write_json(dest/'index.json',outcome)
    print('Scenarios',len(records),len(history),sum(len(a['keep']) for a in records.values()),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--ix',type=int,choices=b.P['timings'],required=True)
    p.add_argument('--mode',choices=b.P['positions'],required=True)
    p.add_argument('--depth',type=int,choices=b.P['depths'],required=True)
    p.add_argument('--resume',action='store_true')
    run(**vars(p.parse_args()))
