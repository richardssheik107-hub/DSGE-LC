"""#670. Freeze the signed parent, replace only its immediate continuation controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_renew_solve as solve, dispatch_renew_root as renewal
from .record import ROOT, digest, read, require, write_json, fingerprints

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_renew_20261228.json'
FILES=list(dict.fromkeys([*solve.FILES,*renewal.FILES,Path(__file__).resolve()]))
src=solve.init.src
six=solve.six


def canonical(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def signature():
    return canonical(fingerprints(FILES))


def check_child(root,child,x,v,parent,stamp):
    folder=root/'runs670'/f'child{child}'
    path=solve.init.folder(root,child)
    opening,_,token=src.child(x,v,child)
    head=read(folder/'registration.json')
    header=head['initial']
    item=read(path/'initial.json')
    initial=read(path/'source.json')
    require(set(initial)=={'parent','child','sha256_lf','leaf'}
            and all(initial[k]==header[k] for k in ('parent','child','sha256_lf')),
            'Same signed parent and initializer')
    require(head['id']==670 and head['sha256_lf']==stamp and parent['children'][child]==token
            and header['child']==token and header['parent']==parent and header['first']==head['first']
            and header['sha256_lf']==fingerprints(solve.init.FILES) and
            header['initializer']==digest(path/'initial.json') and item['source']==digest(path/'source.json')
            and item['array']==digest(path/'terminal.npy') and header['report']==item['report'],
            'Bound inherited state, local initializer and exact child index')
    trial=read(folder/'trial.json')
    six.trace(trial)
    solve.checkpoints(folder,root/'steps670'/f'child{child}',head)
    audit=six.signed(folder,head)
    status=dict(passed=audit['passed'],warm=header['report']['converged'],
                steps=len(trial['trace'])-1,parity=header['report']['parity'])
    if 'error' in trial:
        require(not audit['passed'] and audit['error']==trial['error'],'Retain numerical failure')
        return dict(status,error=trial['error']),None
    checks=audit['checks']
    require(audit['passed']==six.review.check_pair(checks,4,six.EDGES)
            and checks[0]['limit']==trial['trace'][-1]['limit'],'Same child verdict')
    y,w=six.load(folder/'tree.npz',trial['sha'])
    np.testing.assert_array_equal(opening,y[0][0])
    control=w[0][0].copy()
    return dict(status,errors=sorted({k for c in checks for k in (*c['failed'],*c['bad'])}),
                maximum=max(c['limit'] for c in checks),
                edges=sum(c['branches'] for c in checks),
                terminal_binding=[c['worker_binding'] for c in checks],
                changed=float(np.max(abs(control-v[1][child])))),control


def peak(checks,key):
    return float(np.max(np.abs([r[key] for r in checks])))


def project(base,root):
    stamp=signature()
    code=fingerprints(solve.FILES)
    t,x,v,parent=src.prepare(base,root,'B')
    rows=[check_child(root,k,x,v,parent,code) for k in range(8)]
    reports,controls=zip(*rows,strict=True)
    passed=sum(c['passed'] for c in reports)
    result=None
    if passed==8:
        with six.d5.model.installed(t,'both'),solve.tp.terminal(t):
            data=renewal.audit(t,x,v,np.stack(controls))
        # Full 32-vectors and finance margins remain private.
        out=root/'renewed670.json'
        if not out.exists():
            write_json(out,data)
        require(read(out)==data,'Unchanged signed root check')
        before,after=data['original'],data['renewed']
        result=dict(stage=data['stage'],original_raw=peak(before,'raw_rows'),
                    original_scaled=peak(before,'scaled_rows'),renewed_raw=peak(after,'raw_rows'),
                    renewed_scaled=peak(after,'scaled_rows'),signs_passed=sum(c['passed'] for c in after),
                    raw_by_row=np.max(abs(np.array([c['raw_rows'] for c in after])),axis=0).tolist(),
                    scaled_by_row=np.max(abs(np.array([c['scaled_rows'] for c in after])),axis=0).tolist(),
                    bounds=data['bounds'])
    body=dict(id=670,source=stamp,children=list(reports),passed=passed,root=result)
    verify(body)
    return body


def verify(body):
    c=body['children']
    result=body['root']
    require(set(body)=={'id','source','children','passed','root'}
            and type(body['passed']) is int,'Only aggregate release keys')
    require(body['id']==read(solve.init.REG)['id']==670 and body['source']==signature()
            and len(c)==8 and body['passed']==sum(r['passed'] for r in c)
            and all(type(r['passed']) is bool and type(r['warm']) is bool and
                    0.<=r['parity']<=1.e-10 and 0<=r['steps']<=18 for r in c),'Eight signed attempts')
    for r in c:
        base={'passed','warm','steps','parity'}
        require(type(r['steps']) is int and type(r['parity']) in (float,int),'Local counters')
        if 'error' in r:
            require(not r['passed'] and set(r)==base|{'error'} and type(r['error']) is str,'No dropped failures')
        else:
            require(set(r)==base|{'errors','maximum','edges','terminal_binding','changed'}
                    and type(r['edges']) is int and all(type(u) is int for u in r['terminal_binding'])
                    and type(r['changed']) in (float,int) and type(r['maximum']) in (float,int)
                    and r['maximum']>=0. and isinstance(r['errors'],list)
                    and all(type(k) is str for k in r['errors']),'Signed finite counters')
            require(r['edges']==2*599184 and len(r['terminal_binding'])==2 and
                    all(0<=u<=262144 for u in r['terminal_binding']) and r['changed']>=0.
                    and (not r['passed'] or (not r['errors'] and 0<=r['maximum']<=1.e-8)),
                    'Full two-sign child validation')
    if body['passed']<8:
        require(result is None,'Never select successors')
    else:
        require(result is not None and type(result['signs_passed']) is int
                and set(result)=={'stage','original_raw','original_scaled','renewed_raw','renewed_scaled',
                                  'signs_passed','raw_by_row','scaled_by_row','bounds'}
                and result['stage'] in ('consistent','root_rejected')
                and (result['stage']=='consistent')==(result['signs_passed']==2)
                and 0<=result['signs_passed']<=2,'Both frozen root checks')
        for scale in ('raw','scaled'):
            r=result[scale+'_by_row']
            require(0.<=result['original_'+scale]<=1.e-8 and len(r)==32 and min(r)>=0
                    and max(r)==result['renewed_'+scale] and np.isfinite(r).all()
                    and (result['stage']!='consistent' or max(r)<=1.e-8),'All 32 rows')
        b=result['bounds']['joint']
        require(set(result['bounds'])==set(renewal.support.BLOCKS),'Common and individual lower bounds')
        for row in result['bounds'].values():
            eps=renewal.support.EPS
            require(set(row)=={'low','high','stage'} and 0<=row['low']<=row['high']
                    and row['low']<=b['high']+1.e-10
                    and row['stage']==('excluded' if row['low']>eps else
                            'compatible' if row['high']<=eps else 'uncertain'),'Verified bound status')
        require(0<=b['low']<=b['high']<=max(result['renewed_raw'],result['renewed_scaled'])+1.e-10,
                'Common-weight lower bound and unchanged law')
    return canonical(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
