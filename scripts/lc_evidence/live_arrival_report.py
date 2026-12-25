"""#441. Stream all timing-aware checks over the exact saved conditional trees."""
import argparse
from pathlib import Path

from . import live_arrival as s, live_arrival_verify as verify
from .record import (ROOT, read, require, check_hashes, fingerprints, private_directory, write_json)

FILES = list(dict.fromkeys([*s.FILES,*verify.FILES,Path(__file__).resolve()]))
P = s.P


def design():
    return [(ix,m,5) for ix in P['timings'] for m in P['modes']]+[(i,'free',6) for i in P['timings']]


def one(study,archive,version,ix,mode,dep):
    t = s.system(study,ix,mode,version)
    path = s.folder(archive,ix,mode,dep)
    r,x,v = s.read_solution(t,path,dep)
    if dep==5:
        origin,initial = s.original(study,t,5)
    else:
        previous,_,initial = s.read_solution(t,s.folder(archive,ix,mode,5),5)
        origin = previous['artifact']
    old = t.init(dep,initial)
    require(r['previous']==origin and dict(alpha=0.,**t.measure(*old))==r['trace'][0],
            'Starting solution, control scaling and horizon')
    del old,initial
    check = verify.tree(t,x,v)
    limit = r['trace'][-1]['limit']
    data = {k:r[k] for k in ['ix','mode','depth','previous','policy','timing','scale','reason',
                              'workers','artifact','parity']}
    data.update(initial=r['trace'][0]['limit'],steps=len(r['trace'])-1,limit=limit,
                verification=check,passed=r['reason']!='deadline' and s.d.accepted(check,limit))
    margins = s.d.margins(t,x,v)
    data['margins'] = [{k:u[k] for k in ('month','n','min_debt','net','over','nonpositive')}
                       for u in margins]
    print('Checked',ix,mode,dep,data['passed'],limit,check['failed'],check['bad'],flush=True)
    return data


def validate(r):
    check_hashes(r,FILES)
    expected = design() if r['extension'] else design()[:4]
    require([(c['ix'],c['mode'],c['depth']) for c in r['cases']]==expected,'Design')
    for c in r['cases']:
        i,tag,family = s.old.src.alt.CASES[c['ix']]
        require(i==6 and c['timing']==s.old.src.alt.P['designs'][tag] and family=='energy','Physical clock')
        sig = s.old.src.alt.loading(s.old.src.sc.CASES[i][-1],tag,family)
        require(abs(c['scale']-sig)<=1.e-12,'Pre-data normalization')
        if c['depth']==6:
            parent = next(y for y in r['cases'] if y['ix']==c['ix'] and y['mode']=='free' and y['depth']==5)
            if c.get('omitted'):
                require(not parent['passed'] and not c['passed'],'Failed parent only')
                continue
            require(parent['passed'] and parent['artifact']==c['previous'],'No changed parent')
        check = c['verification']
        require(c['passed']==(c['reason']!='deadline' and s.d.accepted(check,c['limit'])) and
                check['branches']==16*(8**c['depth']-1)//7 and
                [z['n'] for z in c['margins']]==[8**i for i in range(c['depth']+1)],
                'All nodes and conditional branches')
        require(c['steps']<=18 and (c['parity'] is not None and c['parity']<=s.deep.D['serial']
                or c['reason']=='prior_pass'),'Serial comparison')
        if c['passed']:
            require(all(z['over']==z['nonpositive']==0 for z in c['margins']),
                    'Budget and net processing fee')
    return r


def run(study,archive,version,extend):
    result = []
    for ix,m,d in design():
        if d==6:
            if not extend:
                break
            parent = next(c for c in result if c['ix']==ix and c['mode']=='free')
            if not parent['passed']:
                result.append(dict(ix=ix,mode=m,depth=d,passed=False,omitted=True,
                                   timing=parent['timing'],scale=parent['scale']))
                continue
        result.append(one(study,archive,version,ix,m,d))
    return validate(dict(sha256_lf=fingerprints(FILES),cases=result,extension=extend))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--extend',action='store_true')
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT) and not a.archive.resolve().is_relative_to(ROOT)
            and (not a.public or a.extend),'Private witnesses, publish complete audit only')
    r = run(a.study,a.archive,a.version,a.extend)
    write_json(private_directory(a.dest)/'audit.json',r)
    if a.public:
        write_json(s.OUT,r)
