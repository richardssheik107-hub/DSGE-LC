"""Re-entry test for a frozen G6 rule at independently reached D diagnostic states.

Centres have conditional-mean exogenous coordinates and are NOT realizations.
Check the predecessor/candidate link separately from all G6-only checks.
No interpolation between policies, state repair, or selection by initial success.
"""
import argparse
from pathlib import Path

import numpy as np

from . import robust_read as rr
from .record import (VERIFY,check_hashes,close,digest,fingerprints,private_directory,
                     read,require,write_json)

ea,ca,ot,cr = rr.ea,rr.hr.ca,rr.ot,rr.cr
FILES = [*rr.FILES,rr.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_return_domain_20261223.json'
PLAN = dict(keys=rr.jc.ds.er.names(),roles=rr.hs.PLAN['roles'],stocks=[0,2,3,4],
            regimes=['baseline','joint3'],dates=[3,4,6,9,12,16,20,24],starts=[20,24],
            paths=4,length=32,steps=8,seed=202612232011,limits=[ea.LIMIT,ea.CASH],
            scope='D provides diagnostic states only. Mean-state tests are off support. '
                  'Old D controls at t-1 are never refitted. G6 both now and next on every '
                  'probe and at every date of the two predetermined restarts.')


def tapes():
    return np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['paths'],PLAN['length']))


def score(row,centre=False):
    """Never turn a centre into a valid history by dropping the support residual."""
    raw = row['raw']
    peak = max(abs(v) for k,v in raw.items() if k!='innovation')
    close(row['peak'],max(peak,abs(raw['innovation'])),1.e-13)
    if centre:
        close(raw['innovation'],.01,1.e-13)
    else:
        require(raw['innovation']<1.e-12,'Dated demand innovation')
    return dict(ok=ea.accepted(row['peak'],row['floor'],row['settlement']),
                equations=ea.accepted(peak,row['floor'],row['settlement']),
                peak=peak,bonds=max(abs(v) for k,v in raw.items() if k.startswith('E35.')),
                stock=abs(raw['stock_interior']),
                futures=max(abs(v) for k,v in raw.items() if k.startswith('E22.')),
                floor=row['floor'],cash=row['settlement'])


def audit(m,f,x,control=None):
    """A provided control is D at t-1 for the separate, deliberately unrefitted link."""
    now = f(x) if control is None else control
    y = m.successors(x,now)
    u = y.reshape(-1,m.ns)
    g = ot.old.repeat_controls(m,f,y,np.arange(len(u))//2)
    b,bc = ca.detail(m,x,now),ca.detail(m,u,g)
    rows = list(ca.fa.branches(m,x,now,y,g,b,bc))
    for j,r in enumerate(rows):
        s = slice(j*16,(j+1)*16)
        r.update(x=x[j].tolist(),opening=float(x[j,18]/m.c0.q),
                 current={k:float(now[k][j]) for k in ('spot','q','inv','forward','hurry')},
                 current_gap=float(b['rush_gap'][j]),future_gap=bc['rush_gap'][s].tolist(),
                 current_extra=b['temporary'][j].tolist(),future_extra=bc['temporary'][s].tolist(),
                 branch_floor=bc['floor'][s].tolist(),branch_ledger=bc['peak'][s].tolist())
    return rows,y


def path(m,sign,i,scenario,data,bank):
    """Forward D to the state entering 24. Do not use its terminal tangent as a policy."""
    draws = tapes()
    x = np.tile(ot.parent.exp.setup(m,'base',sign)[0],(len(draws),1))
    x[:,18] += rr.hs.PLAN['amounts'][i]*m.c0.q
    rank = np.zeros(len(draws),dtype=int)
    control = data[f'i{i}_{scenario}']
    states = {}
    books = []
    for t in range(24):
        if t in PLAN['dates'] or t+1 in PLAN['starts']:
            states[t] = x.copy()
        if t<3:
            loss,cap = rr.jc.case(scenario,3)[t]
            z = ot.operating(m,x,control[(8**t-1)//7+rank],loss,cap)
            book = rr.jr.dr.detail(m,x,z,cap)
            rank = 8*rank+draws[:,t]//2
        else:
            z = cr.rule(m,bank,t)[1](x,True)
            book = ca.detail(m,x,z)
        books.append(dict(peak=book['peak'].tolist(),floor=book['floor'].tolist(),
                          urgency=book['rush_gap'].tolist()))
        x = m.successors(x,z)[np.arange(len(draws)),draws[:,t]]
    states[24] = x
    return states,books


def summarize(rows,centre=False):
    scores = [score(r,centre) for r in rows]
    return dict(n=len(rows),passed=sum(v['ok'] for v in scores),
                equations=sum(v['equations'] for v in scores),
                failed=[j for j,a in enumerate(scores) if not a['ok']],
                peak=max(a['peak'] for a in scores),slack=min(a['floor'] for a in scores),
                cash=max(a['cash'] for a in scores),
                no_rush=sum(r['current_gap']<=0. or min(r['future_gap'])<=0. for r in rows),
                extra=sum(max([*r['current_extra'],*np.ravel(r['future_extra'])])>1.e-12 for r in rows),
                opening=[min(r['opening'] for r in rows),max(r['opening'] for r in rows)],
                **{k:max(a[k] for a in scores) for k in ('bonds','stock','futures')})


def diagnose(m,f,sign,i,scenario,data,bank):
    draws = tapes()
    states,books = path(m,sign,i,scenario,data,bank)
    record = dict(books=books,dated={},links={},runs={})
    probe = {}
    for t in PLAN['dates']:
        probe[t] = audit(m,f,states[t])
        record['dated'][str(t)] = probe[t][0]
    for t in PLAN['starts']:
        x = states[t-1]
        prev = cr.rule(m,bank,t-1)[1](x,True)
        link,y = audit(m,f,x,prev)
        require(np.array_equal(y[np.arange(len(x)),draws[:,t-1]],states[t]),'Predecessor')
        record['links'][str(t)] = link
        seq = []
        # The first G6 control is identical to the corresponding point diagnostic.
        rows,y = probe[t]
        for j in range(1,PLAN['steps']):
            x = y[np.arange(len(x)),draws[:,t+j-1]]
            rows,y = audit(m,f,x)
            seq.append(rows)
        record['runs'][str(t)] = seq
    return record


def summary(record):
    groups = {k:summarize(rows) for k,rows in record['dated'].items()}
    bridges = {}
    for k,seq in record['runs'].items():
        run = [record['dated'][k],*seq]
        by_path = [[score(r)['ok'] for r in block] for block in zip(*run,strict=True)]
        first = [None if all(tape) else int(k)+tape.index(False) for tape in by_path]
        bridges[k] = dict(link=summarize(record['links'][k]),first=first,
                          run=summarize([item for part in run for item in part]))
    b = record['books']
    return dict(probes=groups,restarts=bridges,
                D_static=max(max(row['peak']) for row in b),D_slack=min(min(row['floor']) for row in b))


def run(base,out):
    private_directory(out)
    parent = rr.validate(read(rr.OUT))['jobs']
    folder = base/'高库存持续降载_20261223'/'高库存求解D'
    rec = dict(plan=PLAN,sha256_lf=fingerprints(FILES),tapes=tapes().tolist(),jobs={})
    previous = None
    for key in PLAN['keys']:
        job = parent[key]
        role = job['role']
        if role!=previous:
            m,f = ot.c.load(base/'夜间推进_20261223',PLAN['roles'][role])
            ca.fa.check_model(m)
            previous = role
        source = folder/key/'joint.npz'
        require(digest(source)==job['policy'],'Unchanged D')
        frozen = read(base/'夜间推进_20261223'/'原料投影政策'/PLAN['roles'][role]/'metadata.json')
        result = dict(D=job['policy'],G6=frozen['policy'],correction=frozen['correction'],stocks={})
        with np.load(source,allow_pickle=False) as data:
            for i in PLAN['stocks']:
                bank = [data[f'curve{i}_main_'+k] for k in ('state','value','slope','square')]
                require(all(len(a)==22 for a in bank),'D bank')
                ref = bank[0][np.array(PLAN['dates'])-3]
                cent,_ = audit(m,f,ref)
                tests = {str(t):summarize([r],True) for t,r in zip(PLAN['dates'],cent,strict=True)}
                details = dict(centres=cent)
                result['stocks'][str(i)] = row = dict(centres=tests)
                print(key,i,'centre',[int(a['equations']) for a in tests.values()],flush=True)
                for tag in PLAN['regimes']:
                    raw = diagnose(m,f,job['sign'],i,tag,data,bank)
                    row[tag] = st = summary(raw)
                    details[tag] = raw
                    print(key,i,tag,[v['passed'] for v in st['probes'].values()],
                          [(a['link']['passed'],a['run']['passed']) for a in st['restarts'].values()],
                          st['D_static'],st['D_slack'],flush=True)
                name = f'{key}_i{i}.json'
                write_json(out/name,details)
                row['sha256'] = digest(out/name)
        rec['jobs'][key] = result
    write_json(out/'audit.json',validate(rec))


def check_group(a,n,centre=False):
    require(a['n']==n and a['failed']==sorted(set(a['failed'])) and
            set(a['failed'])<=set(range(n)) and a['passed']==n-len(a['failed']),'Counts')
    require((a['equations']==n)==ea.accepted(a['peak'],a['slack'],a['cash'])
            and 0<=a['equations']<=n and 0<=a['extra']<=n and 0<=a['no_rush']<=n,'Gates')
    require((a['passed']==0 if centre else a['passed']==a['equations']) and
            0<=a['opening'][0]<=a['opening'][1] and
            0<=max(a['bonds'],a['stock'],a['futures'])<=a['peak'],'Domain')


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['tapes']==tapes().tolist() and
            list(v['jobs'])==PLAN['keys'],'Design')
    parent = read(rr.OUT)['jobs']
    for key,job in v['jobs'].items():
        require(job['D']==parent[key]['policy'] and list(job['stocks'])==list(map(str,PLAN['stocks'])),
                'Parent')
        for row in job['stocks'].values():
            require(list(row['centres'])==list(map(str,PLAN['dates'])) and len(row['sha256'])==64,'Cases')
            for g in row['centres'].values():
                check_group(g,1,True)
            for tag in PLAN['regimes']:
                a = row[tag]
                require(list(a['probes'])==list(row['centres']) and
                        list(a['restarts'])==list(map(str,PLAN['starts'])),'Support')
                for g in a['probes'].values():
                    check_group(g,PLAN['paths'])
                for t,b in a['restarts'].items():
                    check_group(b['link'],PLAN['paths'])
                    check_group(b['run'],PLAN['paths']*PLAN['steps'])
                    failed = b['run']['failed']
                    require(b['first']==[next((int(t)+j for j in range(PLAN['steps'])
                            if j*PLAN['paths']+u in failed),None) for u in range(PLAN['paths'])]
                            and [k for k in failed if k<PLAN['paths']]==a['probes'][t]['failed'],'Restarts')
    return v


def collect(folder):
    v = validate(read(folder/'audit.json'))
    for key,job in v['jobs'].items():
        for i,row in job['stocks'].items():
            p = folder/f'{key}_i{i}.json'
            require(row['sha256']==digest(p),'Private files')
            data = read(p)
            require(all(summary(data[tag])==row[tag] for tag in PLAN['regimes']) and
                    [summarize([r],True) for r in data['centres']]==list(row['centres'].values()),'Summaries')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    if args.publish:
        write_json(OUT,collect(args.out))
    else:
        run(args.base,args.out)
