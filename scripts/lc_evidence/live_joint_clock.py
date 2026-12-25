"""#443. A single distribution for prior signals and current observations."""
import argparse
from pathlib import Path

import numpy as np

from . import live_arrival_market as x, live_envelope as lp
from .record import (ROOT, VERIFY, read, require, check_hashes, fingerprints, private_directory,
                     finish, write_json, digest)

DOC = ROOT/'references/lc_evidence_live_joint_clock_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*x.FILES,*lp.FILES,DOC,Path(__file__).resolve()]))
u,s,m = x.u,x.s,x.m
T = lp.T


def observations(study,version):
    g,b,windows,y = m.inputs(study,version)
    support,w = x.pair.data(study,version)
    idx = windows['early']
    for name in windows:
        np.testing.assert_array_equal(w[name],windows[name])
    labels = np.asarray(m.DATES[1:])[idx]
    tapes = {}
    for q in m.QUOTES:
        tag = '_'.join(q)
        a = np.column_stack([b[q],g,y[q],support[tag+'_primary'][:,2:]])[idx]
        u.same(a[:,6:8],a[:,2:4]-a[:,:2])
        tapes[tag] = a
    return labels,{k:windows[k][idx] for k in x.P['windows']},tapes


def solved(t,states,v):
    z,k,stats = x.measure(t,states,v,3)
    old = t.allocation(states[3],v[3])
    new = t.allocation(states[4],v[4])
    def change(field):
        return np.log(new[field]/np.repeat(old[field],8))
    a = np.column_stack([k[:,:2],change('spot'),change('q'),change('physical'),
                         np.log(new['forward']/new['spot']),k[:,2:]])
    u.same(a[:,6:],a[:,2:4]-a[:,:2])
    u.same(a[:,2:6].reshape(512,8,4).mean(1),z[:,3:7])
    u.same(a[:,:2],np.repeat(z[:,[2,0]],8,axis=0))
    return a,stats


def models(study,version,archive):
    data,meta = {},{}
    earlier = u.d.validate(read(u.d.OUT))
    for tag in P['models']:
        timing,mode = tag.split('_')
        if timing=='original':
            witness = next(k for k in earlier['cases'] if k['mode']==mode)
            t,a,v,r = u.saved(study,version,mode,5,witness)
        else:
            i = dict(front=1,half=3)[timing]
            t = s.system(study,i,mode,version)
            r,a,v = s.read_solution(t,s.folder(archive,i,mode,5),5)
            require(r['reason']!='deadline' and s.d.accepted(x.audit.verify.tree(t,a,v),
                    r['trace'][-1]['limit']),'No failed depth five case')
        table,info = solved(t,a,v)
        data[tag] = table
        meta[tag] = dict(artifact=r['artifact'],statistics=info)
    data['pooled'] = np.concatenate(list(data.values()))
    for clock in ['original','front','half']:
        data[clock] = np.concatenate([data[clock+'_'+m] for m in ('free','near')])
    return data,meta


def assess(a,y,masks,labels,ledger,scenario,key):
    require(a.shape[1]==y.shape[1]==8 and len(y)==22 and lp.T==1.e-7,'Same study')
    scale = np.sqrt((y*y).mean(0))
    require(min(scale)>0.,'Full calendar scales')
    a,y = a/scale,y/scale
    summary = {name:{} for name in masks}
    all_hits = {}
    for name,cols in P['subsets'].items():
        outcomes = []
        sample = np.ascontiguousarray(a[:,cols])
        for date,row in zip(labels,y[:,cols],strict=True):
            result = lp.project(sample,row)
            ledger.append(dict(model=scenario,observables=name,quote=key,month=date,**result))
            outcomes.append(result)
        low,high,box = [np.array([v[k] for v in outcomes]) for k in ['lower','upper','box']]
        outside = low>T
        require((outside|(high<=T)).all(),'Decisive numerical bound')
        all_hits[name] = outside
        for tag,take in masks.items():
            summary[tag][name] = dict(n=int(take.sum()),outside=int(outside[take].sum()),
                    axes=int((box[take]>T).sum()),rms=float(np.sqrt(np.mean(low[take]**2))),
                    gap=float(np.max(abs(high[take]-low[take]))))
    check_sets(all_hits)
    for label,mask in masks.items():
        q = all_hits['linked']&~(all_hits['prior']|all_hits['errors'])
        summary[label]['counts'] = dict(link=int(q[mask].sum()))
        for variable,name in [('stock','basis'),('basis','inventory')]:
            rescue = all_hits['market']&~all_hits[name]
            summary[label]['counts'][variable] = int(rescue[mask].sum())
    return summary


def check_sets(hits):
    for key,parts in [('linked',['prior','errors','pq']),('complete',['linked','market']),
                      ('market',['inventory','basis']),('inventory',['pq']),('basis',['pq'])]:
        for name in parts:
            require((~hits[name]|hits[key]).all(),'Projection nesting '+key+'/'+name)


def run(study,version,archive):
    labels,masks,tapes = observations(study,version)
    data,meta = models(study,version,archive)
    cases,table = {},[]
    for key,y in tapes.items():
        for tag,v in data.items():
            if key!='spot_close' and tag!='pooled':
                continue
            cases.setdefault(key,{})[tag] = assess(v,y,masks,labels,table,tag,key)
            print('Clock',key,tag,len(table),flush=True)
    return dict(sha256_lf=fingerprints(FILES),cases=cases,models=meta),table

def validate(r,full=True):
    check_hashes(r,FILES)
    require(list(r['models'])==P['models'] and list(r['cases'])==['_'.join(q) for q in m.QUOTES],
            'All evidence')
    if full:
        report = x.validate(read(x.OUT))
        control = u.validate(read(u.OUT))
        for name,c in r['models'].items():
            timing,mode = name.split('_')
            if timing=='original':
                a = next(z for z in control['cases'] if z['mode']==mode and z['depth']==5)
                require(a['artifact']==c['artifact'],'Original tree')
            else:
                key = dict(front='1_',half='3_')[timing]+u.table_key(mode,5,3)
                z = next(i for i in report['cases'] if i['name']==key)
                require(z['source']==c['artifact'] and z['stats']==c['statistics'],'Repriced sample')
    for key,scenes in r['cases'].items():
        require(len(scenes)==(10 if key=='spot_close' else 1) and 'pooled' in scenes,'Cases')
        for tag,windows in scenes.items():
            require(list(windows)==x.P['windows'],'All dates')
            for group,n in zip(x.P['windows'],[22,13,9,15],strict=True):
                w = windows[group]
                for name in P['subsets']:
                    q = w[name]
                    require(q['n']==n and 0<=q['axes']<=q['outside']<=n and q['gap']<=T
                            and q['outside']>=scenes['pooled'][group][name]['outside'],'Nested sets')
                    if group=='early':
                        require(q['outside']==sum(windows[g][name]['outside']
                                for g in ('initial','extension')),'Same full-window normalization')
                counts = w['counts']
                require(0<=counts['link']<=w['linked']['outside'] and
                   counts['stock']==w['market']['outside']-w['basis']['outside'] and
                   counts['basis']==w['market']['outside']-w['inventory']['outside'],
                   'Relaxing restrictions')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    p.add_argument('--publish-after-review',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT) and not a.archive.resolve().is_relative_to(ROOT),
            'Private inputs')
    if a.publish_after_review:
        require(a.public and (a.dest/'audit.json').is_file(),'Review after numerical acceptance')
        result = read(a.dest/'audit.json')
        require(digest(a.dest/'evidence.csv')==result['local_sha256']['evidence.csv'],'Original ledger')
    else:
        result,table = run(a.study,a.version,a.archive)
        validate(result,False)
        finish(private_directory(a.dest),result,{'evidence.csv':table})
    if a.public:
        validate(result,True)
        write_json(OUT,result)
