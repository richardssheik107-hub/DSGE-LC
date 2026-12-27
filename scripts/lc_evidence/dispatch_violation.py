"""#637. Trace failures of the strict plant and financial margins without editing a tree."""
from pathlib import Path
import argparse
import numpy as np

from . import dispatch_high as high
from .record import ROOT, read, digest, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_violation_20261228.json'
FILES=[*high.FILES,REG,Path(__file__).resolve()]
six=high.six
screen=six.solver.screen


def scan(t,x,v):
    """Record all violating row addresses; do not fold multiple conditions into one."""
    issues={}
    worst=float('inf')
    for j,(states,controls) in enumerate(zip(x,v,strict=True)):
        require(len(states)==len(controls)==8**j,'Complete reduced layers')
        for i in range(0,len(states),640):
            g=slice(i,i+640)
            z=t.allocation(states[g],controls[g])
            book=screen.accounts.detail(t,states[g],z)
            margins=dict(book['margins'])
            for k in ('urgency','inv','debt_D'):
                margins.pop(k)
            for name,value in margins.items():
                col=np.asarray(value)
                require(col.shape==(len(states[g]),) and np.isfinite(col).all(),'One slack per state')
                worst=min(worst,float(col.min()))
                rejected=np.flatnonzero(col<=0.)
                if not len(rejected):
                    continue
                report=issues.setdefault(name,{})
                layer=report.setdefault(str(j),dict(rows=[],worst=None,minimum=None))
                layer['rows'].extend((i+rejected).tolist())
                arg=int(np.argmin(col))
                if layer['minimum'] is None or col[arg]<layer['minimum']:
                    layer.update(worst=i+arg,minimum=float(col[arg]))
    for failures in issues.values():
        for key,layer in failures.items():
            depth=int(key)
            layer['paths']=[describe(x,v,depth,k) for k in sorted({layer['rows'][0],layer['worst']})]
    return dict(issues=issues,minimum=worst)


def describe(x,v,j,k):
    """Positions are reduced 8-way indices; do not assert a specific unobserved twin history."""
    require(j in range(len(x)) and k in range(8**j),'Tree address')
    addresses=[k//8**(j-h) for h in range(j+1)]
    return dict(position=k,branches=[t%8 for t in addresses[1:]],
                states=[x[h][r].tolist() for h,r in enumerate(addresses)],
                controls=[v[h][r].tolist() for h,r in enumerate(addresses)])


def summarize(result):
    totals={}
    for z in result:
        for label,issues in z['issues'].items():
            atoms=totals.setdefault(label,{})
            for d,row in issues.items():
                require(len(row['rows'])==len(set(row['rows']))<=8**int(d) and
                        row['worst'] in row['rows'] and row['minimum']<=0.,'Complete violation index')
                entry=atoms.setdefault(d,dict(positions=0,signs=0,minimum=0.))
                entry['signs']+=1
                entry['positions']+=len(row['rows'])
                entry['minimum']=min(row['minimum'],entry['minimum'])
    return totals


def trace(base,root,pair):
    directory=root/'runs636'/f'pair{pair}'
    t,key,_,head=high.prepare(base,root,pair,'B')
    audit=six.signed(directory,head)
    require(not audit['passed'] and 'checks' in audit,'Trace only rejected saved solutions')
    trial=read(directory/'trial.json')
    x,v=six.load(directory/'tree.npz',trial['sha'])
    prior=root/'runs613full'/high.P['arm']/f'pair{pair}'/key['day']/'audit.json'
    require(head['seals']['five']==digest(prior),'Same prior depth')
    source=read(prior)
    require(source['passed'] and all(u['passed'] and u['minima']['strict']>0. for u in source['checks']),
            'Same matched incumbent admissible')
    results=[]
    with six.d5.model.installed(t,high.P['arm']):
        for chk in audit['checks']:
            sign=chk['sign']
            state=screen.old.root(t,key['cover'],sign,key['ratio'],key['delta'])
            t.s=six.d5.model.opening(t.m,state)
            rebuilt=screen.arrival.b.states(t,v)
            for j,(stored,now) in enumerate(zip(x,rebuilt,strict=True)):
                gap=stored-now
                if sign!=key['sign']:
                    gap[:,3]-=2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                screen.arrival.rr.close(gap,0.,screen.arrival.b.K['state'])
            found=scan(t,rebuilt,v)
            require(np.isclose(found['minimum'],chk['minima']['strict'],atol=1.e-11,rtol=0.)
                    and bool(found['issues'])==('strict' in chk['bad']),'Rebuilt strict minimum')
            results.append(dict(sign=sign,**found))
            del rebuilt
    return dict(receipt=digest(directory/'review.json'),results=results,summary=summarize(results))


def run(base,root,pair):
    require(pair in range(1,8) and not root.resolve().is_relative_to(ROOT),'Dedicated private inputs')
    stamp=fingerprints(FILES)
    result=trace(base,root,pair)
    require(stamp==fingerprints(FILES),'Unchanged program')
    body=dict(id=637,sha256_lf=stamp,**result)
    out=root/f'violation637_{pair}.json'
    if not out.exists():
        write_json(out,body)
    require(read(out)==body,'Same signed margins')
    print('pair',pair,result['summary'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--pair',type=int,required=True)
    run(**vars(cli.parse_args()))
