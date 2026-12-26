"""#505. Check household wealth at exactly the candidates saved by #504."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import delivery_checkpoint as job, delivery_wealth as w
from .record import (ROOT, digest, fingerprints, finish, private_directory, read, require, rows,
                     write_json)

FIELDS = ('status','history_status','face_status','clearing_status')
KEYS = job.pre.KEYS


def prior(dest,family):
    old = job.pair(dest,'budgets',family)
    newer = job.pair(dest,'resources',family)
    summary = job.resource.compare(*newer,antecedent_dirs=old)
    require(summary['source']==family,'Same source family')
    return newer


def key(z):
    return int(z['ix']),z['mode'],z['month']


def sources(family):
    return fingerprints([*w.FILES,*job.paths(family),Path(__file__).resolve()])


def probe(entry,expected):
    t,month,x,u = entry[:4]
    require(key(expected)==(t.ix,t.mode,month),'Identical policy and preceding balance')
    result = {k:expected[k] for k in ('ix','mode','month','outcome')}
    result.update(resource=expected['status'],resource_history=expected['history_status'],
                  **dict.fromkeys(FIELDS,'not_tested'),evidence='')
    require(len(entry) in (4,5),'Known family format')
    flag = entry[4] if len(entry)==5 else None
    if x is None or u is None:
        why = str(flag or 'missing_pair')
        require(expected['outcome']==(why if why in job.pre.MISSING+job.pre.FAILURES else 'other_failure'),
                'Same failure category')
        require(x is None and u is None and expected['outcome']!='complete' and not expected['evidence'],
                'Only recorded failures may lack roots')
        return result
    require(flag in (None,'accepted') and expected['outcome']=='complete','No unrecorded root')
    value = w.independent(t,x,u,json.loads(expected['evidence']))
    require(value['resource_status']==expected['status'] and
            value['resource_history_status']==expected['history_status'],'Same joint feasibility')
    for k in FIELDS:
        result[k] = value[k]
    result['evidence'] = json.dumps(value,allow_nan=False,sort_keys=True,default=lambda z:z.item())
    return result


def check(table,source):
    require(len(table)==len(source) and tuple(map(key,table))==tuple(map(key,source))==KEYS,
            'Complete dated evidence')
    for y,s in zip(table,source,strict=True):
        require((y['resource'],y['resource_history'],y['outcome'])==
                (s['status'],s['history_status'],s['outcome']),'Same prior statuses')
        if y['outcome']!='complete':
            require(not y['evidence'] and not s['evidence'] and all(y[k]=='not_tested' for k in FIELDS),
                    'Missing families remain untested')
            continue
        z = json.loads(y['evidence'])
        original = json.loads(s['evidence'])
        job.resource.verify(original)
        require(z['resource_status']==original['status']==y['resource'] and
                z['resource_history_status']==original['history_status']==y['resource_history'] and
                all(z[k]==y[k] for k in FIELDS),'Same signed restriction rows')
        values = z['branches']
        require(set(values)==set(original['branches']),'No omitted message')
        if not values:
            require(z['status']==original['status'] and z['history_status']==original['history_status']
                    and z['face_status']==z['clearing_status']=='ineligible','No synthetic root')
            continue
        for k,v in values.items():
            require(v['resource_status']==original['branches'][k]['status'],'Same resource branch')
            if v['old_face'] is not None:
                require(abs(v['old_face']-(v['expenditure']-v['payroll']))<=w.STATE
                        and v['face_status']==w.bound(v['floor_gap']),'Individual wealth equation')
                if k in w.HISTORY:
                    require(v['ceiling_status']==w.bound(v['ceiling_gap']) and
                            v['clearing_status']==w.intersection([v['face_status'],v['ceiling_status']]),
                            'Earlier assets must clear')
            require((v['status'],v['reason'])==w.joint(original['branches'][k],v,k in w.HISTORY),
                    'Same candidate resource and wage')
        require(w.combine(values,w.OPEN)==(z['status'],z['reason']) and
                w.combine(values,w.HISTORY)==(z['history_status'],z['history_reason']) and
                z['face_status']==w.union([values[k]['face_status'] for k in w.OPEN]) and
                z['clearing_status']==w.union([values[k]['clearing_status'] for k in w.HISTORY]),
                'Same branch unions')


def summarize(table):
    good = [z for z in table if z['outcome']=='complete']
    require(all(z['evidence'] and all(z[k] in {'compatible','contradicted','ambiguous','ineligible'}
                for k in FIELDS) for z in good),'Explicit classifications')
    return dict(total=len(table),tested=len(good),missing=len(table)-len(good),
                counts={k:dict(Counter(z[k] for z in good)) for k in FIELDS},
                new_single=sum(z['resource']=='compatible' and z['status']=='contradicted' for z in good),
                new_history=sum(z['resource_history']=='compatible' and z['history_status']=='contradicted'
                                for z in good))


def run(study,base,dest,archive,version,family):
    folders = prior(dest,family)
    f = folders['AB'.index(version)]/'resources.csv'
    old = {key(z):z for z in rows(f)}
    require(tuple(old)==KEYS,'Complete ordered resource ledger')
    seen = {}
    for entry in job.cv.families(study,base,archive,version,family):
        t,m = entry[:2]
        k = t.ix,t.mode,m
        require(k not in seen and k in old,'Every balance exactly once')
        seen[k] = probe(entry,old[k])
    require(set(seen)==set(old),'No omitted balance')
    table = [seen[k] for k in KEYS]
    proof = dict(id=505,source=family,version=version,resource_sha256=digest(f),
                 summary=summarize(table),sha256_lf=sources(family))
    return finish(private_directory(dest/('wealth'+version)),proof,{'wealth.csv':table})


def compare(dest,family):
    tables,reports = [],[]
    for parent,version in zip(prior(dest,family),'AB',strict=True):
        root = dest/('wealth'+version)
        r = read(root/'audit.json')
        require(r.pop('version')==version and r['source']==family and r['id']==505 and
                r['sha256_lf']==sources(family) and digest(parent/'resources.csv')==r['resource_sha256'],
                'Matching inputs for each replica')
        data = rows(root/'wealth.csv',r['local_sha256']['wealth.csv'])
        check(data,rows(parent/'resources.csv'))
        require(tuple(key(z) for z in data)==KEYS and r['summary']==summarize(data),
                'Recompute all counts')
        tables.append(data)
        reports.append(r)
    require(tables[0]==tables[1] and reports[0]==reports[1],'Private A/B disagreement')
    return reports[0]


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family',required=True,type=int,choices=(489,495))
    p.add_argument('--version',choices=('A','B'))
    for field in ('study','base','dest','archive'):
        p.add_argument('--'+field,type=Path,required=field=='dest')
    args = p.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Outside the publication copy')
    if args.version:
        print(run(**vars(args))['summary'])
    else:
        print(compare(args.dest,args.family)['summary'])
