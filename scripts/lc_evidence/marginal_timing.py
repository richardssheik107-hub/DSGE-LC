"""Public summary of 495 timing solutions, directional screens and holdout discrepancies."""
import argparse
from pathlib import Path

import numpy as np

from . import marginal_joint_check as jc
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

mw,mn = jc.mw,jc.mn
FILES = [*jc.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_marginal_timing_20261223.json'
KEYS = ['pq','lag','ps','qs','rise','output','sd_p','sd_q','relative_sd',
        'previous_order','previous_plan','current_order','current_due','running']
QUOTES = ['now','future','serial','ratio','error_corr','spread']
CAPS = ['p','q','relative','spread','surprise']
COUNT = list(mw.tails(np.zeros((1,len(mw.METRICS))),mw.targets()))
CHECK = ['raw','linear','slope','qz','hedge','finite','variance','minimum']
PLAN = dict(windows=mw.PLAN,joint=jc.PLAN,spec=list(mn.cases()),keys=KEYS+QUOTES,
            cap=CAPS,counts=COUNT,quality=CHECK,
            note='Row index is the zero-based experiment number within a named production case. '
            'Simulation arrays cover independent draws across seeds, not independent policies.')


def recheck(folder,obj,iidx):
    data = rows(folder/'seeds.csv',obj['local_sha256']['seeds.csv'])
    nn = len(PLAN['spec'])
    if iidx==0:
        idx = {(int(r['case']),int(r['seed'])):r for r in data}
        seeds = mw.PLAN['seeds']
        require(len(idx)==len(data)==len(seeds)*nn,'Screen log')
        for i,r in enumerate(obj['cases']):
            for k,n in r['counts'].items():
                close(sum(int(idx[i,s][k]) for s in seeds),n,0.)
    else:
        idx = {(int(r['case']),int(r['seed']),r['group']):r for r in data}
        seeds = jc.PLAN['seeds']
        require(len(idx)==len(data)==len(seeds)*nn*len(jc.GROUPS),'Joint log')
        for i,r in enumerate(obj['cases']):
            for k,counts in r['counts'].items():
                for survey,count in zip(jc.SOURCES,counts,strict=True):
                    close(sum(int(idx[i,s,k][survey]) for s in seeds),count,0.)


def assemble(name,root):
    a,b,c = [root/k/name for k in ('消息批次A','同期窗口A','联合偏差A')]
    model,x = mw.load(a)
    screen = mw.validate(read(b/'audit.json'))
    joint = jc.validate(read(c/'audit.json'))
    h = [digest(k/'audit.json') for k in [a,b,c]]
    require(model['name']==screen['name']==joint['name']==name and
            h[0]==screen['inputs']==joint['inputs'],'Model provenance')
    recheck(b,screen,0)
    recheck(c,joint,1)
    m = mn.mr.Margins(mn.mr.design(name))
    log = []
    v = dict(files=h,metrics=[],ceilings=[],diagnostics=[],counts=[],groups=[],supported=[])
    for i,u in enumerate(model['experiments']):
        t = u['score']
        direct = mn.ms.stats(m,x[i])
        actual = [t[k] for k in KEYS]+[t['chain'][k] for k in QUOTES]
        z = [direct[k] for k in KEYS]+[direct['chain'][k] for k in QUOTES]
        close(abs(np.subtract(z,actual)).max(),0.,1.e-10)
        j = joint['cases'][i]
        cap = jc.ceiling(mw.panels(x[i]))
        for k in CAPS:
            close(cap[k],j['ceiling'][k],1.e-12)
        d = dict(u['quality'],minimum=min(u['floor'].values()))
        v['metrics'].append(actual)
        v['ceilings'].append([cap[k] for k in CAPS])
        v['diagnostics'].append([d[k] for k in CHECK])
        v['supported'].append(u['supported'])
        counts = screen['cases'][i]['counts']
        v['counts'].append([counts[k] for k in COUNT])
        v['groups'].append([j['counts'][k] for k in jc.GROUPS])
        score = abs(jc.sources()-j['center'])/j['iqr']
        for n,key in enumerate(jc.SOURCES):
            log.append(dict(name=name,case=i,source=key,
                            **dict(zip(jc.PLAN['metrics'],score[n],strict=True)),
                            worst=jc.PLAN['metrics'][np.argmax(score[n])]))
    return v,log


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==mn.PLAN['names'] and
            v['market']==mn.ms.validate(read(mn.ms.OUT))['market'],'Plan')
    n = len(PLAN['spec'])
    for name,w in v['cases'].items():
        for key,cols in [('metrics',PLAN['keys']),('ceilings',CAPS),('diagnostics',CHECK),
                         ('counts',COUNT)]:
            a = np.array(w[key])
            require(a.shape==(n,len(cols)) and np.isfinite(a).all(),'Dimensions')
        d = dict(zip(CHECK,np.array(w['diagnostics']).T,strict=True))
        require(all(max(d[k])<1.e-8 for k in CHECK[:4]) and max(d['hedge'])<1.e-7
                and min(d['variance'])>0. and (d['minimum']>0).tolist()==w['supported'],'Quality')
        counts = np.array(w['counts'])
        require(min(np.array(w['ceilings']).ravel())>0. and counts.dtype.kind=='i' and
                counts.min()>=0 and counts.max()<=mw.N,'Counts')
        c = dict(zip(COUNT,counts.T,strict=True))
        for left,right in [('all','inventory'),('all','production_contract'),
                           ('production_contract','composition'),('price_contract','contract'),
                           ('production_contract','price_contract'),('price_contract','price_quantity')]:
            require((c[left]<=c[right]).all(),'Intersection')
        a = np.array(w['groups'])
        require(a.shape==(n,len(jc.GROUPS),3) and a.dtype.kind=='i' and
                0<=a.min()<=a.max()<=jc.N,'Holdout')
        for i,k in enumerate(jc.GROUPS):
            if 4 not in jc.GROUPS[k]:
                require((np.ptp(a[:,i],axis=1)==0).all(),'Unpaired survey')
        for i,z in enumerate(PLAN['spec']):
            if z['inventory']==1 and z['revision']=='locked' and z['arrival']=='now':
                ref = read(mn.ms.OUT)['cases'][name]['score']
                for j,k in enumerate(KEYS):
                    close(w['metrics'][i][j],ref[k],1.e-8)
    return v


def run(root,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),market=read(mn.ms.OUT)['market'],cases={})
    log = []
    for name in mn.PLAN['names']:
        v['cases'][name],extra = assemble(name,root)
        log.extend(extra)
        print(name,flush=True)
    return finish(out,validate(v),{'distance.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.root,args.out)
    if args.publish:
        write_json(OUT,v)
