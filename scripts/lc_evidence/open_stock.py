"""Audit the one-date liquidation grid with B continuation and its extra depth check."""
import argparse
from collections import Counter
from pathlib import Path

from . import open_stock_depth as depth
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require)

s=depth.s
OUT=VERIFY/'lc_evidence_open_stock_20261219.json'
FILES=[*depth.FILES,Path(__file__).resolve()]


def design():
    for num in [None,*s.DESIGN['indices']]:
        grid=s.DESIGN['center_ratios' if num is None else 'shock_ratios']
        for j,value in enumerate(grid):
            yield f'case_{num}_{j:02d}.json',num,value


def outcome(nodes,n):
    require(len(nodes)==n,'Node count')
    for b in nodes:
        ok=(b['peak']<=s.TOL and b['settlement']<=s.SETTLE and min(b['margin'].values())>0)
        require(ok==b['passed'],'Gate')
        if not ok:
            eq=b['residuals']
            require(len(eq)==s.rp.PLAN['record_count'] and max(map(abs,eq.values()))==b['peak'],
                    'Failed residuals preserved')
    failures=[b for b in nodes if not b['passed']]
    peak=max(nodes,key=lambda b:b['peak'])
    return dict(failed=len(failures),peak=peak['peak'],settlement=max(b['settlement'] for b in nodes),
                worst=peak['worst_other'],slack=min(min(b['margin'].values()) for b in nodes),
                reasons=dict(Counter(b['reason'] for b in failures)))


def audit(r,ref,index):
    c=r['choice']
    a=r['current']
    eq=r['residuals']
    y=r['attempts'][r['best']]
    require(c['inventory']==0 and r['state']['inventory_prev']==r['opening']
            and len(eq)==s.rp.PLAN['record_count'] and max(map(abs,eq.values()))==a['peak'],
            'Liquidation candidate')
    close(r['opening'],index['anchor_Q']*r['ratio'],1e-15)
    close(r['available'],index['alpha']*r['opening'],1e-15)
    close(c['q']+r['available'],c['flexible']+r['state']['commitment_prev'],s.TOL)
    close(a['E24'],a['margin']['inventory_gap'],1e-15)
    close(min(0,a['E24']),eq['E24.inventory.dual_violation'],1e-15)
    ok=y['peak']<=s.TARGET and a['peak']<=s.TOL and min(a['margin'].values())>0
    future=outcome(r['successors'],16)
    require(ok==(a['passed'] and y['peak']<=s.TARGET) and r['passed']==(ok and not future['failed']),
            'Separate current and successor gates')
    drop=ref['q']-c['q']
    extra=c['flexible']-ref['flexible']
    close(drop+extra,r['available'],s.TOL)
    return dict(draw=r['draw'],ratio=r['ratio'],available=r['available'],solver=y['success'],
                evaluations=sum(z['nfev'] for z in r['attempts']),reduced=y['peak'],
                current=ok,raw=a['peak'],nonstock=a['nonstock'],E24=a['E24'],E09=a['E09'],E25=a['E25'],
                successors=future,passed=r['passed'],P=c['spot'],F=c['forward'],Q=c['q'],use=c['flexible'],
                dP=c['spot']-ref['spot'],dF=c['forward']-ref['forward'],dQ=-drop,d_use=extra,
                dJ=c['investment']-ref['investment'],dC=c['commitment']-ref['commitment'],
                d_bI=c['next_bonds'][1]-ref['next_bonds'][1],
                d_hI=c['positions'][0]-ref['positions'][0],
                crowdout=drop/r['available'] if r['available'] else None)


def load(folder,files):
    path=folder/'index.json'
    m=read(path)
    check_hashes(m,files)
    require(set(m['files'])=={p.name for p in folder.glob('*.json') if p!=path},'Unlisted case')
    records={}
    for name,h in m['files'].items():
        require(digest(folder/name)==h,'Modified record')
        records[name]=read(folder/name)
    return m,records


def frequency(rows):
    return dict(total=len(rows),solver=sum(r['solver'] for r in rows),
                reduced=sum(r['reduced']<=s.TARGET for r in rows),
                current=sum(r['current'] for r in rows),passed=sum(r['passed'] for r in rows),
                negative_E24=sum(r['E24']<0 for r in rows),
                successor_states=len(rows)*16,failed_successors=sum(r['successors']['failed'] for r in rows),
                peak_nonstock=max(r['nonstock'] for r in rows),
                peak_e09=max(abs(r['E09']) for r in rows),peak_e25=max(abs(r['E25']) for r in rows),
                peak_accepted=max(r['successors']['peak'] for r in rows if r['passed']))


def run(source,extra,out):
    sig=fingerprints(FILES)
    index,records=load(source,s.FILES)
    idx,checks=load(extra,depth.FILES)
    require(idx['source']==digest(source/'index.json'),'Depth origin')
    summary=[]
    require(set(records)=={name for name,_,_ in design()},'Fixed grid')
    for name,num,ratio in design():
        r=records[name]
        require(r['draw']==num and r['ratio']==ratio,'Grid')
        ref=records[f'case_{num}_00.json']
        summary.append(audit(r,ref['choice'],index))
    ext=[]
    outcomes=[]
    for num,ratio in enumerate(depth.PLAN['center_opening_ratios']):
        case=checks[f'depth_{num}.json']
        require(case['ratio']==ratio and records[case['name']]['ratio']==ratio and
                records[case['name']]['draw'] is None and case['parent']==records[case['name']]['passed']
                and set(case['nodes'])=={f'{j}_{k}' for j in range(16) for k in range(16)},'Depth')
        nodes=list(case['nodes'].values())
        facts=outcome(nodes,256)
        ext.append(dict(ratio=ratio,through_first=case['parent'],through_second=case['parent'] and
                        not facts['failed'],decimal=max(x['decimal_gap'] for x in case['probes']),**facts))
        for tag,b in case['nodes'].items():
            outcomes.append(dict(ratio=ratio,path=tag,passed=b['passed'],peak=b['peak'],
                reason=b['reason'],settlement=b['settlement'],E24=b['E24']))
    result=dict(policy=index['policy'],index=digest(source/'index.json'),depth=digest(extra/'index.json'),
        anchor_Q=index['anchor_Q'],alpha=index['alpha'],grid=summary,counts=frequency(summary),
        extended=ext,control_error=max(r['diff_from_B'] for r in records.values() if not r['ratio']))
    receipt=dict(sha256_lf=sig,summary=result)
    validate(receipt)
    flat=[{**{k:v for k,v in r.items() if k!='successors'},
           **{'next_'+k:v for k,v in r['successors'].items()}} for r in summary]
    return finish(private_directory(out),receipt,{'liquidation.csv':flat,'depth.csv':ext,
                   'successors.csv':outcomes})


def validate(receipt):
    check_hashes(receipt,FILES)
    u=receipt['summary']
    prior=s.au.validate(read(s.au.OUT))
    g=u['grid']
    require(prior['accepted'] and u['policy']==prior['policy'] and
            [(r['draw'],r['ratio']) for r in g]==[(n,x) for _,n,x in design()] and
            frequency(g)==u['counts'],'Frozen policy and exact grid')
    for r in g:
        t=r['successors']
        require(r['current']==(r['reduced']<=s.TARGET and r['raw']<=s.TOL and r['E24']>0)
                and r['passed']==(r['current'] and t['failed']==0)
                and t['failed']==sum(t['reasons'].values()) and 0<=t['failed']<=16
                and (t['failed']==0)==(t['peak']<=s.TOL and t['settlement']<=s.SETTLE and t['slack']>0),
                'Current or first step acceptance')
        close(r['available'],u['anchor_Q']*u['alpha']*r['ratio'],1e-14)
        close(-r['dQ']+r['d_use'],r['available'],s.TOL)
        if r['ratio']:
            close(r['crowdout']*r['available'],-r['dQ'],1e-14)
    require([x['ratio'] for x in u['extended']]==depth.PLAN['center_opening_ratios'],'Depth cases')
    for x in u['extended']:
        origin=next(r for r in g if r['draw'] is None and r['ratio']==x['ratio'])
        require(x['through_first']==origin['passed'] and
                x['through_second']==(origin['passed'] and x['failed']==0) and x['decimal']<2e-14
                and x['failed']==sum(x['reasons'].values()) and 0<=x['failed']<=256 and
                (x['failed']==0)==(x['peak']<=s.TOL and x['settlement']<=s.SETTLE and x['slack']>0),
                'Depth coverage')
    return u


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('source','extra','out'):
        cli.add_argument('--'+key,type=Path)
    args=cli.parse_args()
    require(bool(args.source)==bool(args.extra)==bool(args.out),'All three directories required')
    record=run(args.source,args.extra,args.out) if args.source else read(OUT)
    print(validate(record)['counts'])
