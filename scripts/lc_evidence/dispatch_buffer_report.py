"""#773. Balance a complete candidate against D, with no replacement of failed starts."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_buffer_solve as fit, dispatch_buffer_metrics as score
from .record import ROOT, digest, fingerprints, read, require


FILES = list(dict.fromkeys([*fit.FILES,*score.FILES,Path(__file__).resolve()]))
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_buffer_solve_20261229.json'
DAYS = fit.DAYS
EPS = fit.SPEC['tol']
canonical = fit.canonical
save = fit.pre.save_json


def eligibility(summary):
    c = summary['coverage']
    require(c['pairs']==24 and c['signed']==48 and c['edges']==449280 and
            c['retained']==640 and c['reused']+c['corrected']==24 and
            0<=c['accepted']<=24 and c['corrected']>=1 and c['reused']>=0,
            'Three dates, twenty-four pairs, both signs, full branch accounting')
    require(c['accepted']==24 and 0.<=summary['limit']<=EPS,'Only complete validated pilots')
    m = summary['score']
    require(m['months']==3 and set(m['hits'])=={'old','new'},'Fixed three-date receipt')
    for arm in m['hits'].values():
        require(0<=arm['joint_sign']<=3 and 0<=arm['joint_close']<=3 and
                set(arm['direction'])==set(score.forecast.MARKET) and
                all(arm['joint_sign']<=v<=3 for v in arm['direction'].values()),
                'Feasible direction counts')
    gates = m['gates']
    combined = all(gates[k] for k in ('failed_start_improved','no_joint_direction_lost',
                                      'no_energy_deterioration'))
    require(gates['score_go_forward']==combined,'Strict intersection')
    return bool(summary['positive_trigger'] and combined)


def verify(data):
    require(data['id']==773 and data['source']==canonical(fingerprints(FILES)) and
            set(data['private'])=={'addresses','details'} and
            all(len(bytes.fromhex(k))==32 for k in data['private'].values()),'Signed pilot')
    require(data['eligible']==eligibility(data),'Exact screening decision')
    return dict(coverage=data['coverage'],peak=data['limit'],eligible=data['eligible'])


def records(folder,stamp):
    result = {}
    for day in DAYS:
        for k in range(8):
            path = folder/day/f'pair{k}'
            item = read(path/'verify.json')
            a = read(path/'solve.json')
            info = item['input']
            require(a['input']==info and all(info[s]==v for s,v in stamp.items()) and
                    (day,k)==(info['date'],info['pair']) and
                    digest(path/'policy.npz')==item['policy']==a['policy'] and
                    digest(path/'solve.json')==item['solve'] and
                    len(item['checks'])==2 and item['passed'] and
                    all(b['passed'] and b['branches']==9360 and b['limit']<=EPS
                        for b in item['checks']),'Original completed A/B control')
            require((a['reason']=='zero')==(len(a['trace'])==1 and a['trace'][0]['limit']<=EPS)
                    and a['trace'][-1]['limit']<=EPS,'Registered attempt and all trials')
            result[day,k] = item,a,digest(path/'verify.json')
    return result


def run(lab,edition,publish):
    require(edition in ('A','B') and (not publish or edition=='B'),'Two final readings')
    source = canonical(fingerprints(FILES))
    folder,panel,stamp = fit.ready(lab,edition)
    receipts = records(folder,stamp)
    study = lab.parent.parent
    book,rows,flags = {},{},[]
    signed,edges,reused,peak = 0,0,0,0.
    for d,k,j,core,(x,v),seal,_,key in fit.pre.legacy.inputs.stream(
            study/'交付与存量_20261226',study/'交付与货权_20261227',edition,0,1):
        if d not in DAYS:
            continue
        require((d,k) not in rows,'Distinct original addresses')
        item,a,proof = receipts[d,k]
        info = item['input']
        idx, = np.flatnonzero((panel['day']==d)&(panel['pair']==k))
        require(panel['input_seals'][idx]==canonical(seal)==info['control'] and
                j==info['layer']==key['layer'] and [r['sign'] for r in item['checks']]==
                [key['sign'],key['sign']-1],'Same inherited addresses and collateral pair')
        _,X,V = fit.load(folder/d/f'pair{k}',info,True)
        zero = a['reason']=='zero'
        if zero:
            for q,u in ((x,X),(v,V)):
                require(all(np.array_equal(old,b[:,:-1]) and np.all(b[:,-1]==0.)
                            for old,b in zip(q,u,strict=True)),'No changes to reused solutions')
        stock = [float(np.max(z[:,32])) for z in V]
        require(stock==item['peak_to_qref'] and np.all(X[0][:,27]==0.),'Inherited and chosen stock')
        original = core.s
        try:
            core.s = x[0][0].copy()
            with fit.pre.legacy.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
                t = fit.model.Buffer(core)
                rows[d,k] = score.fields(core,x,v,j),score.fields(t,X,V,j)
                positive = (stock[j-1]>EPS,stock[j]>EPS)
                active = [int(np.sum(z[:,32]>EPS)) for z in V]
        finally:
            core.s = original
        signed += len(item['checks'])
        edges += sum(r['branches'] for r in item['checks'])
        reused += int(zero)
        peak = max(peak,*(r['limit'] for r in item['checks']))
        flags.append((d,k,*positive))
        book[f'{d}.{k}'] = dict(verification=proof,control=info['control'],policy=a['policy'],
                                status=a['reason'],iterations=len(a['trace'])-1,active=active,
                                stock=stock,positive=positive,layer=j)
    require(set(receipts)==set(rows),'No missing reference trees')
    arms = [[np.concatenate([rows[d,k][s] for k in range(8)]) for d in DAYS] for s in range(2)]
    public,private = score.evaluate(study,edition,*arms)
    addresses = {f'{label}{j}':a for label,arm in zip(('old','new'),arms,strict=True)
                 for j,a in enumerate(arm)}
    file = folder/f'addresses{edition}.npz'
    if not file.exists():
        with file.open('xb') as f:
            np.savez(f,**addresses)
    with np.load(file,allow_pickle=False) as f:
        require(set(f.files)==set(addresses) and all(np.array_equal(f[k],v)
                for k,v in addresses.items()),'Every market and stock field matches')
    details = folder/f'details{edition}.json'
    save(details,fit.plain(dict(receipts=book,**private)))
    require(source==canonical(fingerprints(FILES)),'Stable measurement rules')
    counts = dict(pairs=len(rows),accepted=len(rows),signed=signed,edges=edges,reused=reused,
                  corrected=len(rows)-reused,retained=sum(map(len,arms[0])))
    result = fit.plain(dict(id=773,source=source,coverage=counts,limit=peak,score=public,
                            positive_trigger=any((d,k)==fit.FIRST and (p or q) for d,k,p,q in flags),
                            positive_predecessors=sum(int(p) for d,k,p,q in flags),
                            positive_target_ends=sum(int(q) for d,k,p,q in flags),
                            private=dict(addresses=digest(file),details=digest(details))))
    result['eligible'] = eligibility(result)
    verify(result)
    if edition=='B':
        require(result==read(folder/'summaryA.json') and digest(folder/'addressesA.npz')==digest(file)
                and digest(folder/'detailsA.json')==digest(details),'Both frozen input archives agree')
    save(folder/f'summary{edition}.json',result)
    if publish:
        save(PUBLIC,result)
    print(verify(result),public)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda path:Path(path).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    if args.lab is None:
        require(not args.edition and not args.publish,'No private audit arguments')
        print(verify(read(PUBLIC)))
    else:
        run(**vars(args))
