"""Factorial comparison of activation decisions and the calendar of one signed demand draw."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import plant_queue_audit as joint, policy_calendar as pc
from .record import VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,require,write_json

pq = joint.pq
FILES = list(dict.fromkeys([*pc.FILES,*joint.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_plant_queue_20261223.json'
FAMILIES = ['single','plants','stages','joint']
PAIRS = dict(pq=('p','q'),ps=('p','s'),qs=('q','s'),now=('p','b'),
             future=('f','b'),relative=('p','mix'),relative_q=('q','mix'),lag=('lag','q'))
PLAN = dict(linear=pq.KEYS,solved=pq.SOLVE,periods=pc.PLAN['dates'],settings=FAMILIES,
            innovations=['demand','input','project','margin'],ages=['current','one','two','older'],
            samples=['impact','matched','second'],seeds=pc.PLAN['groups']['t'],
            note='Four-configuration interaction at fixed cost and technology in first-order moments. '
            'Nonlinear comparison restricted to separate versus shared activation with 1:2:1 and cost 4.')


def contrast(g,dates):
    """Cross-products centered within the specified dates before averaging over iid signs."""
    t = np.arange(*dates)[:,None]
    age = t-np.arange(g.shape[0])
    def at(k,offset=0):
        j = age+offset
        return np.where((j>=0)[:,:,None],g[j,k],0.)
    def change(i,offset=0):
        return at(i,offset)-at(i,offset-1)
    c = dict(p=change(0),q=change(1),s=change(2),b=at(4)-at(0),f=change(0,1),
             lag=change(0,-1),mix=change(11)-change(10))
    centered = {k:v-v.mean(0) for k,v in c.items()}
    std = {k:float(np.linalg.norm(v)/np.sqrt(len(t)-1)) for k,v in centered.items()}
    require(min(std.values())>0.,'Variance')
    pieces,totals = {},{}
    for k,(a,b) in PAIRS.items():
        scale = std[a]*std[b]*(len(t)-1)
        # The second series keeps the date of its innovation. Only the first leg
        # needs demeaning since its columns sum to zero over dates.
        terms = centered[a]*c[b]/scale
        v = [terms[age==j].sum(axis=0) for j in range(3)]
        v.append(terms[age>=3].sum(axis=0))
        pieces[k] = np.asarray(v).tolist()
        totals[k] = float(np.sum(centered[a]*centered[b])/scale)
        close(float(np.sum(v)),totals[k],1.e-11)
    totals['gap'] = totals['now']-totals['future']
    a = pc.ts.ratios(pc.ts.gram(g,np.arange(*dates)).trace(axis1=1,axis2=2))
    close(float(np.max(abs(np.subtract(a,[totals['pq'],-totals['ps'],totals['now'],totals['gap']])))),
          0.,1.e-11)
    return dict(cor=totals,sd=std,by_age=pieces)


def model(key,family):
    name = pq.CASES[key]['name']
    if family=='joint':
        return pq.PlantQueue(pq.CASES[key])
    if family=='stages':
        return pc.instance('t',key)
    m = pc.instance(dict(single='m',plants='p')[family],name)
    # Set the design before solving its own policy. Adjustment is zero at steady state.
    m.kI = pq.CASES[key]['inventory']*m.c0.spot/m.c0.q
    return m


def states(m,x,signs,values):
    """Regenerate exogenous history by convolution, no queue states fed back."""
    require(np.isfinite(x).all() and x.shape[:2]==signs.shape[:2],'Coordinates')
    raw = signs*m.primitive
    arrival = raw.copy()
    arrival[:,:,0] = np.array([np.convolve(v,[.25,.50,.25])[:len(v)] for v in raw[:,:,0]])
    exo = np.zeros_like(arrival)
    for i in range(x.shape[1]):
        exo[:,i] = arrival[:,i]+(m.p.shock_persistence*exo[:,i-1] if i else 0.)
    third = np.zeros_like(exo[:,:,0])
    third[:,1:] = .25*raw[:,:-1,0]
    k = m.ns-2
    gap = [np.max(abs(x[:,:,:4]-exo)),np.max(abs(x[:,:,k]-(exo[:,:,0]-.25*raw[:,:,0]))),
           np.max(abs(x[:,:,k+1]-third))]
    a = np.stack([values[j] for j in ('a_sc','a_mica','a_salt')] if k==23 else [values['active']],axis=-1)
    gap.append(abs(x[:,0,20:k]-m.A).max())
    if x.shape[1]>1:
        gap.append(abs(x[:,1:,20:k]-a[:,:-1]).max())
    require(max(gap)<1.e-12,'Date or plant state')
    return float(max(gap))


def frozen(key,family,root,g):
    if family=='joint':
        mod,files,paths = joint.driver(),pq.FILES,('联合样机','联合冻结')
    else:
        mod,files,paths = pc.ta.driver(),pc.ta.qp.FILES,pc.FOLDER['t']
    s,f = [root/d/key for d in paths]
    info,series = mod.archive(f)
    md = read(s/'order6.json')
    check_hashes(md,files)
    require(md['order']==6 and md['policy_sha256']==digest(s/'order6.npz')==info['policy']
            and md['case']==mod.PLAN['designs'][key] and info['name']==key,'Policy')
    result = dict(policy=info['policy'],accepted=info['accepted'],archive=digest(f/'audit.json'),
                  metadata=digest(s/'order6.json'),local=info['local_sha256'],direct=info['direct'],batches={})
    m = model(key,family)
    logs = []
    common = dict(pc.ta.driver().tapes())
    for tag,tape in mod.tapes():
        require(np.array_equal(tape,common[tag]),'Only common innovations')
        stats = info['groups'][tag]
        b = result['batches'][tag] = {k:v for k,v in stats.items() if k not in ('descriptive','first')}
        if not info['accepted']:
            continue
        data = sorted(series[tag],key=lambda r:(r['path'],r['t']))
        require([(r['path'],r['t']) for r in data]==list(np.ndindex(tape.shape)),'Paths')
        fields = list(pc.KEYS)+['earmarked','client','toll','committed_own','unassigned']
        if family=='joint':
            fields += ['a_sc','a_mica','a_salt']
        z = {k:np.array([r[k] for r in data]).reshape(tape.shape) for k in fields}
        x = np.array([json.loads(r['state']) for r in data]).reshape(*tape.shape,m.ns)
        b['coordinates'] = states(m,x,m.eps[tape],z)
        for k,bins in [('physical',['inv','earmarked','client']),('q',['q_mica','q_sc','q_salt']),
                       ('q',['toll','committed_own','unassigned'])]:
            close(abs(z[k]-sum(z[i] for i in bins)).max(),0.,1.e-12)
        if tag=='impact':
            b['impact'] = pc.dj.impact(data,m)
            continue
        vals = np.log(np.stack([z[k] for k in pc.KEYS],axis=-1))
        pred = pc.convolve(g,m.eps[tape])
        b['periods'] = {}
        for label,dates in PLAN['periods'].items():
            actual,items = pc.table(vals,dates)
            approx,_ = pc.table(pred,dates)
            b['periods'][label] = dict(sixth=actual,first=approx)
            for i in range(len(tape)):
                logs.append(dict(key=key,policy=family,batch=tag,window=label,path=i,
                                 **{k:a[i] for k,a in items.items()}))
    return result,logs


def interaction(metrics):
    return {k:float(metrics['joint'][k]-metrics['stages'][k]-metrics['plants'][k]+metrics['single'][k])
            for k in pc.STAT}


def run(root,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),linear={},solved={},interaction={})
    rows = []
    for key in PLAN['linear']:
        a = v['linear'][key] = {}
        for family in FAMILIES:
            g,q = pc.ms.response(model(key,family))
            if family in ('joint','plants'):
                q.pop('share_error')
            a[family] = dict(quality=q,windows={k:contrast(g,t) for k,t in PLAN['periods'].items()})
            if key in pq.SOLVE and family in ('stages','joint'):
                data,detail = frozen(key,family,root,g)
                v['solved'].setdefault(key,{})[family] = data
                rows.extend(detail)
            print(key,family,flush=True)
        v['interaction'][key] = {k:interaction({n:u['windows'][k]['cor'] for n,u in a.items()})
                                 for k in PLAN['periods']}
    return finish(out,validate(v),{'paired.csv':rows} if rows else {})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['linear'])==list(v['interaction'])==pq.KEYS and
            list(v['solved'])==pq.SOLVE,'All designs')
    for name,table in v['linear'].items():
        require(list(table)==FAMILIES,'Factorial')
        for k in PLAN['periods']:
            measures = {}
            for family,d in table.items():
                q = d['quality']
                require(q['neutral']==3 and q['linear']<1.e-8 and q['hedge']<1.e-7 and q['slack']>0.,
                        'Tangent validity')
                item = d['windows'][k]
                r = measures[family] = item['cor']
                close(r['now']-r['future'],r['gap'],1.e-12)
                require(min(item['sd'].values())>0.,'Variability')
                for field in PAIRS:
                    a = np.asarray(item['by_age'][field])
                    require(a.shape==(4,4) and abs(r[field])<=1.+1.e-10,'Timing cells')
                    close(float(a.sum()),r[field],1.e-11)
            require(v['interaction'][name][k]==interaction(measures),'Interaction')
    for key,items in v['solved'].items():
        require(list(items)==['stages','joint'],'Both policies')
        for family,item in items.items():
            mod = joint.driver() if family=='joint' else pc.ta.driver()
            require(item['accepted']==mod.passed(dict(groups=item['batches'],direct=item['direct'])),
                    'Acceptance')
            require(list(item['batches'])==PLAN['samples'],'Batches')
            for tag,tape in mod.tapes():
                d = item['batches'][tag]
                require(d['requested']==tape.size==d['passed']+d['failed_rows']+d['after_stop'] and
                        ('coordinates' in d)==item['accepted'],'Complete sample')
                if not item['accepted']:
                    continue
                require(d['peak']<=mod.PLAN['limit'] and d['settlement']<=mod.PLAN['settlement']
                        and d['minimum_slack']>0 and d['coordinates']<1.e-12,'Accuracy')
                if tag=='impact':
                    for y in d['impact'].values():
                        close(y['due'],0.,1.e-12)
                        close(y['q'],sum(y['q_'+j] for j in pq.pd.LABELS),1.e-12)
                        close(y['inv']+y['earmarked']+y['client'],y['physical'],1.e-12)
                    continue
                require(list(d['periods'])==list(PLAN['periods']),'Both windows')
                for rec in d['periods'].values():
                    for order in ['sixth','first']:
                        u = rec[order]
                        require(u['n']==len(tape) and 0<=u['count']<=len(tape) and min(u['sd'])>0.,'Count')
                        r = u['cor']
                        close(r['gap'],r['now']-r['future'],1.e-12)
                        require(all(abs(r[k])<=1.+1.e-10 for k in PAIRS),'Values')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.root is None:
        require(a.out is None and not a.publish,'Source')
        validate(read(OUT))
    else:
        data = run(a.root,a.out)
        if a.publish:
            write_json(OUT,data)
