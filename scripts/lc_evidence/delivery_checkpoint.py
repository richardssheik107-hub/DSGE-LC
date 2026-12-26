"""Compare open and partially closed predecessors using the same frozen evidence.

All outputs here are private. The report program separately selects disclosure fields.
The only time an optimizer is started is the feasibility LP inside the hull audit.
"""
import argparse
from pathlib import Path
from . import (delivery_antecedent as pre, delivery_closure_verify as cv, delivery_news_score as news,
               delivery_rescore as again, delivery_resource_check as resource, delivery_support as sup)
from .record import (check_hashes, digest, fingerprints, private_directory, read, require, write_json, rows, months, ROOT)

c,op,a,r = cv.c,cv.op,cv.a,cv.r
TASKS = ('budgets','resources','support','score')


def paths(family):
    require(family in (489,495),'Only registered rules')
    files = [a.OUT, op.OUT, Path(__file__).resolve(),Path(cv.__file__).resolve(),
             Path(cv.sol.__file__).resolve(), Path(c.__file__).resolve()]
    if family==495:
        files.append(c.OUT)
    return files


def run(study,base,dest,archive,version,family,task):
    require(not dest.resolve().is_relative_to(ROOT),'Keep private evidence outside the publication tree')
    require(version in ('A','B') and task in TASKS,'Separate experiments')
    source = paths(family)
    label = dest/(task+version)
    require(not label.resolve().is_relative_to(ROOT),'No private evidence redirection')
    stamp = fingerprints(source)
    r.validate()
    op.validate()
    if family==495:
        require(archive is not None,'Need signed closure trials')
        cv.validate()
    elif archive is not None:
        raise ValueError('Only the known first-sign archive is allowed for #489')
    branches = lambda i,m: cv.observations(base,version,i,m)
    if task in ('budgets','resources'):
        stream = cv.families(study,base,archive,version,family)
        if task=='budgets':
            pre.run(family,version,stream,label,inputs=source)
        else:
            resource.run(family,version,stream,label,dest/('budgets'+version),inputs=source)
    elif task=='support':
        args = (dict(archive=base/'首月创新A') if family==489 else dict(callback=branches))
        sup.run(study,base,version,label,family=family,inputs=source,**args)
    elif family==495:
        again.run(study,base,version,label,branches,source)
    else:
        news.run(study,base,version,label,base/'首月创新A')
    require(stamp==fingerprints(source),'Snapshot identity changed')
    sign = dict(family=family,version=version,task=task,sha256_lf=stamp,audit=digest(label/'audit.json'))
    write_json(label/'binding.json',sign)
    print('signed',family,task,version,flush=True)


def pair(dest,task,family):
    dirs = tuple(dest/(task+v) for v in 'AB')
    require(not dest.resolve().is_relative_to(ROOT) and all(not x.resolve().is_relative_to(ROOT) for x in dirs),
            'Only external private replicas')
    for v,d in zip('AB',dirs,strict=True):
        proof = read(d/'binding.json')
        check_hashes(proof,paths(family))
        require((proof['family'],proof['version'],proof['task'])==(family,v,task)
                and proof['audit']==digest(d/'audit.json'),'Different upstream or wrong replica')
    return dirs


def verify_dates(table,scores):
    labels = [sup.REPORT.tag(*p,4) for p in r.keys()]
    expected = {(k,d):name for k in labels for name,module in sup.REPORT.SOURCES.items()
                for d in module.DATES}
    unique = {(row['policy'],row['date']):row for row in table}
    require(len(table)==len(unique)==108 and set(unique)==set(expected) and
            set(scores)==set(labels),'One row for each design and dated root')
    seq = months('2024-06','2026-11')
    for (k,date),section in expected.items():
        z = unique[k,date]
        depth = int(date==news.DELAYED)
        n,factor = news.shape(date,True)
        missing = int(z['missing_compressed'])
        require(z['section']==section and int(z['layer'])==depth and
                z['opening_month']==seq[seq.index(date)-2-depth] and
                int(z['expected_compressed'])==n*8 and 0<=missing<=8*n and missing%n==0 and
                int(z['missing_expanded'])==factor*missing,'Correct layer, support and vintage')
        require(all(z[j] in ('True','False') for j in ('neutral','candidate','paired'))
                and (z['candidate']=='True')==(missing==0) and
                (z['paired']=='True')==(z['neutral']==z['candidate']=='True'),'Correct flags')
    for k in labels:
        for section,module in sup.REPORT.SOURCES.items():
            z = scores[k][section]
            require(z['expected']==len(module.DATES) and
                    all(z[key]==sum(unique[k,d][key]=='True' for d in module.DATES)
                        for key in ('neutral','candidate','paired')),'Reconcile actual date cohorts')
        require(int(unique[k,'2026-02']['missing_compressed'])*8==int(unique[k,'2026-03']['missing_compressed']),
                'December has one signed opening')


def verify_score(score,family):
    expected = {489:(492,dict(fixed='four_step_neutral',news=489)),495:(495,dict(fixed=489,news=495))}
    require(family in expected and (score['id'],score['arms'])==expected[family],
            'Same scoring arms and family')


def support(dirs,family):
    proofs = []
    for d,v in zip(dirs,'AB',strict=True):
        z = read(d/'audit.json')
        check_hashes(z,sup.FILES)
        require(z.pop('version')==v and z['id']==501 and z['depth']==4 and z['family']==family,
                'Independent support labels')
        require(z['input_sha256']=={str(path):digest(path) for path in paths(family)},'All inputs')
        require(set(z['local_sha256']) in ({'status.csv'}, {'status.csv','bounds.csv','means.csv'}),
                'Recognized support tables')
        require(all(digest(d/name)==h for name,h in z['local_sha256'].items()),'Frozen support')
        proofs.append(z)
    require(proofs[0]==proofs[1],'Both supporting archives agree')
    scores = proofs[0]['scores']
    require(list(scores)==[sup.REPORT.tag(*p,4) for p in r.keys()],'All policy designs')
    for group in scores.values():
        for name,n in [('book',22),('tail',5)]:
            case = group[name]
            n1,n2,k = case['neutral'],case['candidate'],case['paired']
            require(case['expected']==n and max(0,n1+n2-n)<=k<=min(n1,n2)<=max(n1,n2)<=n,
                    'All observations retained')
    verify_dates(rows(dirs[0]/'status.csv'),scores)
    return scores


def compare(dest,family,output):
    require(not dest.resolve().is_relative_to(ROOT) and not output.resolve().is_relative_to(ROOT),
            'Keep private evidence outside the publication tree')
    prior = pair(dest,'budgets',family)
    broad = pre.compare(*prior)
    money = resource.compare(*pair(dest,'resources',family),antecedent_dirs=prior)
    votes = support(pair(dest,'support',family),family)
    score = again.compare(*pair(dest,'score',family))
    verify_score(score,family)
    require(broad['source']==money['source']==family and
            not broad['totals']['outcomes'].get('audit_error',0),'No internal computation errors')
    result = dict(source=family,budgets=broad,resources=money,support=votes,score=score,
                  receipts={k:[digest(p/'binding.json') for p in pair(dest,k,family)] for k in TASKS},
                  sha256_lf=fingerprints(paths(family)))
    path = private_directory(output)
    write_json(path/'comparison.json',result)
    print('compared',family,broad['totals']['outcomes'],flush=True)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family',type=int,choices=(489,495),required=True)
    for key in ('study','base','archive','dest','output'):
        p.add_argument('--'+key,type=Path,required=key=='dest')
    p.add_argument('--version',choices=('A','B'))
    p.add_argument('--task',choices=TASKS)
    q = p.parse_args()
    if q.output:
        require(q.version is None and q.task is None,'Do not re-run when comparing')
        compare(q.dest,q.family,q.output)
    else:
        require(q.study and q.base and q.task and q.version,'Missing replay entry')
        run(q.study,q.base,q.dest,q.archive,q.version,q.family,q.task)
