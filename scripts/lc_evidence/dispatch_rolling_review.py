"""#722. Joint signed end checks on four renewed and four retained trees."""
import argparse
from pathlib import Path
import re
import numpy as np

from . import dispatch_rolling_projected as run
from .record import ROOT, read, require, write_json, digest, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_rolling_review_20261229.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_rolling_review_20261229.json'
FILES=list(dict.fromkeys([*run.FILES,REG,Path(__file__).resolve()]))
parent=run.old.parent
six=parent.six
NORM={'raw','score','limit','merit'}
FIELDS={'child','passed','stop','error','start','steps','alphas','limits','final','peak',
        'failed','edges','controls','parity'}


def signature():
    return run.canonical(fingerprints(FILES))


def number(x):
    return type(x) in (int,float) and 0<=x<np.inf


def sha(x):
    return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) is not None


def metric(m):
    require(set(m)==NORM and len(m['raw'])==len(m['score'])==7 and
            all(number(x) for x in [*m['raw'],*m['score'],m['merit'],m['limit']]) and
            m['merit']==m['limit']==max(*m['raw'],*m['score']), 'All native residual maxima')


def trial(items,m,pass_step):
    metric(m)
    require(1<=len(items)<=11 and all(number(a['alpha']) and a['alpha']==2.**-i for i,a in enumerate(items))
            and (pass_step or len(items)==11), 'Full step then halvings')
    for i,a in enumerate(items):
        require((a.get('merit',np.inf)<m['merit'])==(pass_step and i==len(items)-1),
                'First strict decrease')
        if 'error' in a:
            require(set(a)=={'error','alpha'} and isinstance(a['error'],str),'No accepted exception')
        else:
            require(set(a)==NORM|{'alpha','edits'},'Complete projected trial')
            metric({k:a[k] for k in NORM})
            require(len(a['edits'])==6 and all(type(n) is int and 0<=n<=8**j
                    for j,n in enumerate(a['edits'])), 'Projection counts')


def parity(k,steps,stop,recorded):
    # #721 resets its parity list on resume. The #719 direction is checked
    # in its own receipt. Only a *completed* direction can reach the 12 blocks.
    expected=steps-int(k==4)+int(stop=='backtrack')
    require(type(recorded) is int and int(stop=='backtrack')<=recorded<=expected,
            'Recorded serial comparisons cannot exceed completed #721 directions')
    status='no_direction' if not expected else 'complete' if recorded==expected else 'partial'
    return dict(expected=expected,recorded=recorded,status=status)


def signed(checks):
    """Replay #670's verdict from the two B reports, including economic margins."""
    passed=six.review.check_pair(checks,4,six.EDGES)
    guard=parent.solve.guard
    for r in checks:
        maxima,minima,margins=r['maxima'],r['minima'],r['margins']
        require(number(r['limit']) and r['fraction']==1. and
                {'initial','state_replay','transition_plan','shock_all'}<=maxima.keys()
                and set(guard.terminal.leaf.WORKER_KEYS)<=maxima.keys()
                and all(number(v) for v in maxima.values()) and minima
                and np.isfinite(list(minima.values())).all()
                and [(m['month'],m['n']) for m in margins]==[(j,8**j) for j in range(7)]
                and all(np.isfinite(list(m.values())).all() for m in margins),
                'Complete signed layer checks')
        fail={k:v for k,v in maxima.items() if v>guard.screen.ck.threshold(
              guard.prior.prior.STATE_ROWS.get(k,k))}
        bad={k:v for k,v in minima.items() if v<=0.}
        ok=r['limit']<=run.PLAN['tol'] and not fail and not bad and not any(
            m['nonpositive'] or m['over'] for m in margins)
        require(fail==r['failed'] and bad==r['bad'] and r['passed'] is ok,'Signed verdict replay')
    return passed


def child(root,folder,k,stamp):
    path=folder/f'child{k}'
    start,end,review=(read(path/(n+'.json')) for n in ('start','end','review'))
    origin=read(root/'runs670'/f'child{k}'/'registration.json')
    require(start['id']==721 and start['child']==k==end['child']==origin['initial']['child']['child']
            and origin['id']==670 and origin['initial']['report']['converged'] is True and
            sha(start['start']) and type(end['workers']) is int and 1<=end['workers']<=8 and
            start['source']==stamp and run.canonical(origin['initial'])==start['opening'] and
            start['first']==origin['first'] and review['last']==digest(path/'end.json')
            and review['edition']=='B', 'Signed independent opening')
    m=start['first']
    metric(m)
    history=[]
    if k==4:
        saved=read(run.feasible.PUBLIC)
        require(start['reused']==[saved['attempts']] and m==saved['first'],'Same first trial')
        history.append(saved['attempts'])
        trial(history[0],m,True)
    else:
        require(not start['reused'],'Original unrepaired start')
    metric(start['current'])
    require(all((history[0][-1] if history else m)[a]==b for a,b in start['current'].items()), 'Entry point')
    require(type(end['count']) is int and len(history)<=end['count']<=18, 'Original update budget')
    expected={f'step{n:02d}.{ext}' for n in range(len(history)+1,end['count']+1)
              for ext in ('json','npz')}
    require({p.name for p in path.glob('step*')}==expected,'Exactly paired checkpoints')
    m=start['current']
    link=digest(path/'start.json')
    file=None
    for n in range(len(history)+1,end['count']+1):
        item=path/f'step{n:02d}.json'
        file=item.with_suffix('.npz')
        r=read(item)
        require(r['number']==n and r['previous']==link and digest(file)==r['sha'],'All saved iterates')
        trial(r['history'],m,True)
        metric(r['state'])
        run.trace(r,m)
        history.append(r['history'])
        m,link=r['state'],digest(item)
    require(m==end['last'] and link==end['previous'] and end['count']==len(history)
            and all(type(v) is int and v==12 for v in end['parity']),'Final iterate')
    comparisons=parity(k,len(history),end['code'],len(end['parity']))
    if end['code']=='backtrack':
        trial(end['failed_trials'],m,False)
    else:
        require(not end['failed_trials'],'Classified exit')
    checks=review['checks']
    passed=signed(checks)
    require(checks[0]['limit']==m['limit'] and review['passed'] is passed,'B original signed conditions')
    summary=dict(child=k,passed=passed,stop=end['code'],error=end['detail'],
                 start=start['first']['limit'],steps=len(history),alphas=[r[-1]['alpha'] for r in history],
                 limits=[r[-1]['limit'] for r in history],final=m['limit'],peak=int(np.argmax(
                     np.maximum(m['raw'],m['score']))),failed=sorted({key for a in checks
                     for key in (*a['failed'],*a['bad'])}),edges=sum(a['branches'] for a in checks),
                 controls=run.canonical(dict(start=start['start'],final=link)),parity=comparisons)
    if passed:
        require(file is not None,'Approved new controls')
        with np.load(file,allow_pickle=False) as z:
            return summary,z['arr_0'][0].copy()
    return summary,None


def project(base,root,out):
    stamp=signature()
    original=read(parent.PUBLIC)
    parent.verify(original)
    initial=run.signature()
    data=[child(root,out,k,initial) for k in range(4,8)]
    n=4+sum(v['passed'] for v,_ in data)
    result=None
    if n==8:
        t,x,v,source=parent.src.prepare(base,root,'B')
        code=fingerprints(parent.solve.FILES)
        previous=[parent.check_child(root,k,x,v,source,code) for k in range(4)]
        require(all(a==original['children'][i] and a['passed'] for i,(a,_) in enumerate(previous)),
                'Original four approvals')
        with six.d5.model.installed(t,'both'),parent.solve.tp.terminal(t):
            check=parent.renewal.audit(t,x,v,np.stack([b for a,b in previous+data]))
        path=out/'parent.json'
        if not path.exists():
            write_json(path,check)
        require(read(path)==check,'Exact parent review')
        after=check['renewed']
        result=dict(stage=check['stage'],passed=sum(r['passed'] for r in after),
                    raw=parent.peak(after,'raw_rows'),scaled=parent.peak(after,'scaled_rows'))
    body=dict(id=722,source=stamp,passed=n,updated=[v for v,_ in data],parent=result)
    verify(body)
    return body


def verify(body):
    original=read(parent.PUBLIC)
    parent.verify(original)
    saved=read(run.feasible.PUBLIC)
    run.feasible.verify(saved)
    require(set(body)=={'id','source','passed','updated','parent'} and type(body['passed']) is int
            and body['id']==read(REG)['id']==722 and body['source']==signature() and
            [a['passed'] for a in original['children']]==[True]*4+[False]*4 and
            all(set(a)==FIELDS and type(a['child']) is int and type(a['passed']) is bool
                for a in body['updated']) and
            [a['child'] for a in body['updated']]==[4,5,6,7] and
            body['passed']==4+sum(a['passed'] for a in body['updated']), 'Original roster')
    for a in body['updated']:
        trace=[a['start'],*a['limits']]
        require(type(a['steps']) is int and 0<=a['steps']<=18 and a['steps']==len(a['limits'])==len(a['alphas'])
                and number(a['final']) and trace[-1]==a['final'] and type(a['peak']) is int and 0<=a['peak']<=6
                and type(a['edges']) is int and a['edges']==1198368 and sha(a['controls'])
                and all(isinstance(k,str) and re.fullmatch('[a-zA-Z0-9_]+',k) for k in a['failed'])
                and a['failed']==sorted(set(a['failed']))
                and all(number(v) for v in trace)
                and all(u>v and u>1.e-10 for u,v in zip(trace,trace[1:])) and
                all(number(v) and v in [2.**-j for j in range(11)] for v in a['alphas']) and
                a['stop'] in ('internal','iterations','backtrack','direction_error')
                and isinstance(a['error'],str) and (not a['error'] or re.fullmatch('[A-Za-z]+',a['error']))
                and ((a['stop']=='direction_error')==bool(a['error']))
                and (a['stop']!='iterations' or a['steps']==18) and
                (a['steps']<18 or a['stop'] in ('internal','iterations')) and
                ((a['stop']=='internal')==(a['final']<=1.e-10)) and
                (not a['passed'] or (not a['failed'] and a['final']<=1.e-8)), 'End check')
        p=a['parity']
        require(type(p['expected']) is int and p==parity(a['child'],a['steps'],a['stop'],p['recorded']),
                'Report missing serial comparisons after restart')
        if a['child']==4:
            first=saved['attempts'][-1]
            require(saved['decreased'] and a['steps']>=1 and a['start']==saved['first']['limit']
                    and a['alphas'][0]==first['alpha'] and a['limits'][0]==first['limit'],
                    'Count the signed #719 step exactly once')
        old=original['children'][a['child']]
        if old['steps']==0:
            require(a['start']==old['maximum'],'Original unchanged #670 start')
    p=body['parent']
    require((p is None)==(body['passed']<8), 'No partial parent check')
    if p is not None:
        require(set(p)=={'passed','stage','raw','scaled'} and number(p['raw']) and number(p['scaled'])
                and type(p['passed']) is int and 0<=p['passed']<=2 and p['stage'] in ('consistent','root_rejected')
                and (p['passed']==2)==(p['stage']=='consistent') and
                (p['passed']<2 or max(p['raw'],p['scaled'])<=1.e-8),'Original two signs')
    return run.canonical(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','root','out'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.root)==bool(args.out),'Supply all private roots')
    data=project(args.base,args.root,args.out) if args.base else None
    if args.publish:
        require(data,'Paired original controls')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    require(data is None or result==data,'Exact private checks')
    print('Verified',verify(result))
