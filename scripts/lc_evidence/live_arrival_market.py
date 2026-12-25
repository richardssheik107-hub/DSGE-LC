"""#442. Evaluate new demand-arrival trees on the same data and stronger benchmarks."""
import argparse
from pathlib import Path

import numpy as np

from . import (live_arrival_report as audit, live_innovation_pair as pair,
               live_parent_support as prior, live_anchor_compare as race)
from .live_paired_public import redact
from .record import (ROOT, VERIFY, read, require, digest, check_hashes, fingerprints,
                     private_directory, finish, write_json)

s,m = audit.s,pair.market
u = m.inner
same = u.same
DOC = ROOT/'references/lc_evidence_live_arrival_market_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*audit.FILES,*pair.FILES,pair.OUT,*prior.FILES,prior.OUT,*race.FILES,
                            race.OUT,DOC,Path(__file__).resolve()]))
METHODS = ['notice_price','both','survey','replace_pq','add_wedges']


def measure(t,x,v,j):
    """An innovation pair uses the same parent, same other signs and unchanged book."""
    z,worst = u.extract(t,x,v,j)
    z1 = pair.branches(t,x,v,j,z)
    y0 = t.allocation(x[j],v[j])
    y1 = t.allocation(x[j+1],v[j+1])
    columns = ['spot','q','physical']
    delta = np.column_stack([np.log(y1[key]/np.repeat(y0[key],8)) for key in columns])
    same(delta[:,:2],z1[:,:2]+z1[:,2:])
    same(delta.reshape(-1,8,3).mean(1),z[:,3:6])
    within = (delta-np.repeat(z[:,3:6],8,axis=0))
    cov = (delta-delta.mean(0)).T@(delta-delta.mean(0))/len(delta)
    between = np.cov(z[:,3:6].T,ddof=0)
    same(within.T@within/len(delta)+between,cov)
    same(t.m.eps[1:8:2,1:],t.m.eps[9::2,1:])
    same(t.m.eps[1::2,0],[-1.]*4+[1.]*4)
    conditioned = delta.reshape(-1,8,3)
    contrast = (conditioned[:,4:]-conditioned[:,:4]).reshape(-1,3)
    scale = np.sqrt(cov[1,1]*cov[2,2])
    return z,z1,dict(peak=worst,parents=len(z),children=len(z1),root=u.summary(z),
             output_stock=float(cov[1,2]/scale),dates=float(between[1,2]/scale),
             conditional=float(within[:,1]@within[:,2]/len(delta)/scale),
             contrast=contrast.mean(0).tolist(),positive=(contrast>0.).sum(0).tolist(),
             output_price=pair.co(z1))


def evaluate(tag,z,cloud,inputs,observed,rows):
    """No date-level commercial results leave the local study folder."""
    g,b,windows,y = inputs
    planes = pair.planes(cloud[:,2:])
    result = {}
    for quote in m.QUOTES:
        label = '_'.join(quote)
        target = np.column_stack([g,b[quote]])/prior.WIDTH
        geo = prior.geometry(z[:,[0,2]]/prior.WIDTH,target)
        estimates = race.stack(z,g,b[quote],m.P['sensitivity'][0])
        for key in P['windows'] if quote==m.QUOTES[0] else ['early']:
            take = windows[key]
            a = y[quote][take]
            q = prior.summarize(geo,target,take)
            outcomes = {}
            for scope in ['primary','survey']:
                sample = observed[label+'_'+scope][take,2:]
                v = pair.test(planes,sample)
                v['sd_ratio'] = (cloud[:,2:].std(0)/sample.std(0)).tolist()
                outcomes[scope] = v
            scores = {}
            for k in ['none',*METHODS]:
                w = estimates[k][take] if k!='none' else np.broadcast_to(z[:,3:7].mean(0),a.shape)
                scores[k] = m.scores(a,w,len(a))
                if quote==m.QUOTES[0] and key=='early':
                    rows.extend(dict(tree=tag,method=k,month=date,p=p,q=q0,u=stock,basis=basis)
                                for date,(p,q0,stock,basis) in zip(
                                np.array(m.DATES[1:])[take],w,strict=True))
            result[label+'_'+key] = dict(n=len(a),plan=q['outside'],missing=q['joint_extra'],
                      prior_distance=q['hull']['distance'],outcomes=outcomes,scores=scores)
    return result


def run(study,version,archive,report):
    receipt = audit.validate(read(report))
    control = u.validate(read(u.OUT))
    simple = race.validate(read(race.OUT))
    original = pair.validate(read(pair.OUT))
    prior.validate(read(prior.OUT))
    observations,w = pair.data(study,version)
    values = m.inputs(study,version)
    for key in P['windows']:
        np.testing.assert_array_equal(w[key],values[2][key])
    ledger,cases,omissions = [],[],[]
    for item in receipt['cases']:
        i,mode,h = (item[k] for k in ['ix','mode','depth'])
        if not item['passed']:
            omissions.append([i,mode,h])
            continue
        t = s.system(study,i,mode,version)
        r,x,v = s.read_solution(t,s.folder(archive,i,mode,h),h)
        require(r['artifact']==item['artifact'],'Unchanged solved states')
        for dep,j in u.P['layers']:
            if dep!=h:
                continue
            base = u.table_key(mode,h,j)
            tag = str(i)+'_'+base
            z,cloud,stats = measure(t,x,v,j)
            source = control['layers'][base]['statistics']
            require(source['n']==len(z) and len(cloud)==original['cases'][base]['physical'],
                    'Unchanged population')
            panels = evaluate(tag,z,cloud,values,observations,ledger)
            for key in P['windows']:
                current = panels['spot_close_'+key]['scores']['notice_price']
                ref = simple['cases'][base]['panels'][key]['table']['notice_price']
                same(current['relative'],ref['relative'])
            cases.append(dict(name=tag,base=base,source=r['artifact'],stats=stats,panels=panels))
            print('Scored',tag,len(z),flush=True)
        del x,v,t
    require(ledger,'No admissible trees for market evaluation')
    return dict(sha256_lf=fingerprints(FILES),evidence=digest(report,True),
                extension=receipt['extension'],cases=cases,omitted=omissions),ledger

def validate(r,report=s.OUT):
    check_hashes(r,FILES)
    cert = audit.validate(read(report))
    require(r['evidence']==digest(report,True) and r['extension']==cert['extension'],'Precise solution')
    expected,omitted = [],[]
    for c in cert['cases']:
        if not c['passed']:
            omitted.append([c['ix'],c['mode'],c['depth']])
            continue
        for h,j in u.P['layers']:
            if c['depth']==h:
                name = u.table_key(c['mode'],h,j)
                expected.append((str(c['ix'])+'_'+name,name,c['artifact']))
    require(r['omitted']==omitted and
            [(v['name'],v['base'],v['source']) for v in r['cases']]==expected,'No rejected histories')
    ref = m.validate(read(m.OUT))
    for c in r['cases']:
        stats = c['stats']
        n = ref['cases'][c['base']]['parents']
        require(stats['parents']==n and stats['children']==8*n and stats['peak']<=u.T and
                stats['root']['range_break']==0 and max(stats['positive'])<=4*n,'All conditions')
        same(stats['dates']+stats['conditional'],stats['output_stock'])
        require(len(c['panels'])==len(P['windows'])+3,'Windows and quotes')
        for key,panel in c['panels'].items():
            k = dict(early=22,initial=13,extension=9,clean=15)[key.split('_')[-1]]
            require(k==panel['n'] and 0<=panel['missing']<=panel['plan']<=k,'Parent observations')
            require(list(panel['scores'])==['none',*METHODS],'Benchmark set')
            for v in panel['outcomes'].values():
                require(0<=v['joint_only']<=v['outside']<=k and v['n']==k and
                        max(v['axes'])<=v['outside']-v['joint_only'] and v['shift']<=v['origin']+1.e-7
                        and max(v['drop'])<=v['shift']+1.e-7,'Joint support')
            for method,v in panel['scores'].items():
                if k!=22 and method=='none' and set(v)=={'n','coarse'}:
                    require(v['n']==k and v['coarse']==round(v['coarse'],2),'Rounded constant benchmark')
                    continue
                same(v['joint'],np.linalg.norm(v['relative'])/2.)
                same(v['without_q'],np.linalg.norm(np.asarray(v['relative'])[[0,2,3]])/np.sqrt(3.))
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--report',type=Path,default=s.OUT)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT) and not a.archive.resolve().is_relative_to(ROOT)
            and (not a.public or a.report.resolve()==s.OUT.resolve()),'Private forecasts')
    result,table = run(a.study,a.version,a.archive,a.report)
    validate(result,a.report)
    finish(private_directory(a.dest),result,{'expectations.csv':table})
    if a.public:
        require(result['extension'],'Complete design')
        write_json(OUT,redact('arrival_market',result))
