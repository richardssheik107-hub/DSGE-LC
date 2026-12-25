"""#465 independent loss checks from signed reports, dates and model responses."""
import argparse
from copy import deepcopy
from datetime import date, timedelta
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_joint_inventory as m
from scripts.lc_evidence.record import VERIFY,months,read,rows,require

TOL = 1.e-10


def same(u,v):
    np.testing.assert_allclose(u,v,rtol=0.,atol=TOL)


def archive(study,version):
    def signed(folder,file,key,area='实据校核_20261225'):
        source = read(VERIFY/f'lc_evidence_{key}_20261225.json')
        return rows(study/area/(folder+version)/file,source['local_sha256'][file])

    levels = months('2024-07','2025-08')
    dates = [t for t in levels[1:] if t!='2025-04']
    idx = np.array([levels.index(t) for t in dates])
    market = {r['month']:r for r in signed('市场','monthly.csv','emp_market','真实校准_20261225')}
    news = {r['target']:r for r in signed('排产','issues.csv','live_plan')}
    labels = {r['month']:r for r in signed('厂库月界','labels.csv','live_inventory_clock')
              if r['archive']=='intake'}
    a,b,c = [],[],[]
    for t in levels:
        r = labels[t]
        last,right = date.fromisoformat(r['last_label']),date.fromisoformat(r['right_label'])
        end = (last.replace(day=28)+timedelta(days=4)).replace(day=1)-timedelta(days=1)
        require(last<=end<=right and last.isoformat()[:7]==t,'Actual calendar enclosure')
        x,y = float(r['last']),float(r['right'])
        f = (end-last).days/(right-last).days if right!=last else 0.
        a.append(x)
        b.append(y)
        c.append((1.-f)*x+f*y)
        same(x,float(market[t]['smm']))
        same(float(r['steel']),float(market[t]['mysteel']))
    corners = list(product(*[(x,) if x==y else (x,y) for x,y in zip(a,b,strict=True)]))
    require(len(corners)==2048,'Shared monthly levels')
    def diff(raw):
        x = np.asarray(raw)
        return np.log(x[...,idx]/x[...,idx-1])
    def col(k):
        return np.array([float(market[t][k]) for t in levels])
    g = np.array([np.log(float(news[t]['planned'])/float(news[t]['prior'])) for t in dates])
    for t,i in zip(dates,idx,strict=True):
        same(float(news[t]['prior']),float(news[levels[i-1]]['reported']))
        require(news[t]['forecast'][:10]<market[t]['day']<news[t]['release'][:10],'Release clock')
    steel = diff(col('mysteel'))
    sq = diff([float(news[t]['reported']) for t in levels])
    primary = diff(col('sc')+col('mica')+col('salt'))
    same(primary,diff(col('q')))
    total = diff(col('q')+col('recycle'))
    basis = np.log((col('close')/col('spot'))[idx])
    series = dict(last=diff([a]),calendar=diff([c]),movable=diff(corners))
    den = np.square(np.array([steel,diff(a),steel-sq+g,diff(a)-total+g,sq-g,primary-g,basis])).sum(1)
    observations = dict(steel=steel,sq=sq,primary=primary,total=total,basis=basis,g=g,den=den)
    cases = read(VERIFY/'lc_evidence_live_dated_children_20261225.json')['cases']
    names = [z['name'] for z in cases]
    raw = signed('两约联合','response.csv','live_joint_quotes')
    earlier = signed('消息更新','response.csv','live_dated_children')
    def extract(rows,kind):
        table = {(r['name'],r['month']):r for r in rows if r['method']==kind and r['leg']=='same'
                 and r['quote']=='spot_close' and r['month'] in dates}
        chosen = [table[n,t] for n in names for t in dates]
        value = np.array([[float(r[k]) for k in ('quantity','stock','basis')] for r in chosen])
        return value.reshape(14,12,3),chosen
    forecasts,support = {},{}
    for method in ('kernel','joint','diagonal'):
        forecasts[method],items = extract(raw,method)
        support[method] = dict(outside=sum(1 for z in items if float(z['nearest_squared'])>9.),
                              small=sum(1 for z in items if float(z['fraction'])<.01),
                              underflow=sum(int(z['underflow']) for z in items))
    same(forecasts['kernel'],extract(earlier,'kernel')[0])
    forecasts['pooled'] = np.vstack(list(forecasts.values()))
    return observations,names,forecasts,series,support


def sse(obs,forecasts,smm,alpha,den):
    """Direct paired loss for a block of observed stock paths. No quadratic expansion here."""
    g,s,q,t,y,b = [obs[k] for k in ['g','steel','sq','total','primary','basis']]
    h = g+alpha*forecasts[:,:,0]
    u = alpha*forecasts[:,:,1]
    f = alpha*forecasts[:,:,2]
    for k,(a,baseline,new) in enumerate([(s,0.,u),(smm,0.,u),(s-q,-h,u-h),
                       (smm-t,-h,u-h),(q,g,h),(y,g,h),(b,0.,f)]):
        v = np.atleast_2d(a)[:,None,:]
        gap = np.square(v-new).sum(2)-np.square(v-baseline).sum(2)
        yield gap/(alpha*den[k])


def inspect_individual(obs,names,forecasts,series,ledger):
    items = {(r['method'],r['clock'],r['name']):r for r in ledger}
    require(len(items)==len(ledger)==126,'All individual comparisons')
    result = {}
    for method in ('kernel','joint','diagonal'):
        predicted = forecasts[method]
        for clock,smm in series.items():
            data = list(sse(obs,predicted,smm,1.,obs['den']))
            wins = []
            for k,name in enumerate(names):
                row = items.pop((method,clock,name))
                i = 0 if clock!='movable' else int(np.argmin(data[1][:,k]))
                idx = json.loads(row['choice'])
                if clock=='movable':
                    require(len(idx)==11 and set(idx)<={0.,1.},'Each shared endpoint is an actual vertex')
                    i = int(''.join(str(int(x)) for x in idx),2)
                    for q in [1,3]:
                        same(data[q][i,k],data[q][:,k].min())
                values = np.array([x[0 if len(x)==1 else i,k] for x in data])
                den = obs['den'].copy()
                den[1] = np.square(smm[i]).sum()
                den[3] = np.square(smm[i]-obs['total']+obs['g']).sum()
                own = values*obs['den']/den
                same(json.loads(row['fixed']),values)
                same(json.loads(row['own']),own)
                wins.append((values<-1.e-8)&(own<-1.e-8))
            for scope in ('all','dynamic'):
                which = [scope=='all' or n.split('_')[-2:]==['6','3'] for n in names]
                group = np.asarray(wins)[which]
                extra = [int((group[:,1]&group[:,6]).sum()),int(group.all(1).sum())]
                result[f'{method}_{clock}_{scope}'] = group.sum(0).tolist()+extra
    require(not items,'Unaccounted model')
    return result


def verify_block(obs,forecasts,smm,records):
    # Evaluate squared errors at pure forecasts and their pairwise midpoints.
    i,j = np.triu_indices(len(forecasts))
    mid = .5*(forecasts[i]+forecasts[j])
    pure = np.flatnonzero(i==j)
    margins = {k:np.inf for k in records}
    for start in range(0,len(smm),32):
        chunk = smm[start:start+32]
        full = list(sse(obs,mid,chunk,1.,obs['den']))
        half = list(sse(obs,mid,chunk,.5,obs['den']))
        # Interpolate after dividing by positive scale. The extrapolated zero
        # coefficient is a limit only and never counted as an improvement.
        ends = [full,[2.*a-b for a,b in zip(half,full,strict=True)]]
        for index,terms in enumerate(ends):
            for key,record in records.items():
                if key[0]=='fixed' and index:
                    continue
                dual = json.loads(record['weights'])
                require(len(dual)==7 and min(dual)>=0. and abs(sum(dual)-1.)<1.e-11 and
                        (key[1]=='seven' or all(x==0. for k,x in enumerate(dual) if k not in (1,6))),
                        'Nonnegative weights on registered criteria')
                loss = sum(float(w)*z for w,z in zip(dual,terms,strict=True))
                coeff = 2.*loss-.5*(loss[:,pure[i]]+loss[:,pure[j]])
                margins[key] = min(margins[key],float(coeff.min()))
    n = 0
    for (scale,goal),bound in margins.items():
        row = records[scale,goal]
        same(bound,float(row['min_bound']))
        require(row['state']==('excluded' if bound>1.e-8 else 'undetermined'),'Decision')
        count = len(i)*(1 if scale=='fixed' else 2)
        require(int(row['pairs'])==count,'All unordered pairs')
        n += count
    return n


def independent(study,version,report,tables):
    obs,names,forecast,series,support = archive(study,version)
    require(support==report['support'],'All support warnings')
    wins = inspect_individual(obs,names,forecast,series,tables['individual.csv'])
    require(wins==report['individual'],'Pure forecast counts from actual observations')
    items = tables['proof.csv']
    proofs = {(r['pool'],r['scope'],r['clock'],r['scale'],r['targets']):r for r in items}
    require(len(proofs)==len(items)==96,'Every pooling and sample rule')
    count = checks = 0
    for pool,panel in forecast.items():
        for scope in ['all','dynamic']:
            selected = [scope=='all' or name.split('_')[-2:]==['6','3'] for name in names*(len(panel)//14)]
            for clock,paths in series.items():
                data = {}
                for kind in ['pair','seven']:
                    for scale in ['fixed','flexible']:
                        row = proofs.pop((pool,scope,clock,scale,kind))
                        panel_id = f'{pool}_{scope}_{clock}_{scale}'
                        require(row['state']==report['decisions'][panel_id][kind],'Published state')
                        data[scale,kind] = row
                n = verify_block(obs,panel[selected],paths,data)
                count += n
                checks += n*len(paths)
    require(not proofs and count==report['coefficients']==23868,'Complete enumeration')
    return checks


def local(study,version,dest):
    cert = m.validate(read(dest/'audit.json'))
    require(cert==read(m.OUT),'Matches published certificate')
    tables = {k:rows(dest/k,h) for k,h in cert['local_sha256'].items()}
    print(version,'direct coefficient and endpoint checks',independent(study,version,cert,tables))


class JointInventory(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(465)
        f = self.forecast = rng.normal(size=(5,8,3))
        self.r = rng.normal(size=(7,8))
        self.jumps = np.diff(np.eye(9),axis=0)[:,1:-1]*rng.normal(size=7)
        self.calendar = rng.uniform(size=7)
        self.weights = rng.dirichlet(np.ones(len(f)))

    def test_movable_months(self):
        data = m.problem(self.r,self.jumps,self.calendar,self.forecast,'movable')
        w = self.weights
        x = m.optimum(data,w)
        trials = list(product((0.,1.),repeat=7))
        moves = np.asarray(trials)@self.jumps.T
        for alpha in [1.,.11]:
            got,_ = m.losses(data,w,alpha,x)
            y,u,_ = alpha*(w@self.forecast.transpose(2,0,1))
            for k,h in [(1,0.),(3,y)]:
                r = self.r[k]+moves+h
                exact = (np.square(r-u)-np.square(r)).sum(1)/np.square(self.r[k]).sum()
                same(exact.min(),got[k])

    def test_calendar_and_zero_limit(self):
        for tag in ['last','calendar','movable']:
            data = m.problem(self.r,self.jumps,self.calendar,self.forecast,tag)
            w = self.weights
            x = m.optimum(data,w)
            exact,_ = m.losses(data,w,.8,x)
            linear = (data['l']+data['e']@x)@w
            a,_ = m.losses(data,w,.4,x)
            same(2.*a/.4-exact/.8,linear)
            with self.assertRaises(ValueError):
                m.losses(data,w,0.,x)
            if tag!='movable':
                with self.assertRaises(AssertionError):
                    m.losses(data,w,.2,1.-x)

    def test_full_separation_and_no_false_exclusion(self):
        f = np.ones((2,8,3))
        for sign,result in [(1.,'undetermined'),(-1.,'excluded')]:
            d = m.problem(np.full((7,8),sign),self.jumps,self.calendar,f,'last')
            for free in [True,False]:
                flag,p,b,k = m.certify(d,[1,6],free)
                self.assertEqual(flag,result)
                self.assertEqual(k,6 if free else 3)
                self.assertAlmostEqual(sum(p),1.)
                self.assertEqual(b>1.e-8,result=='excluded')

    def test_published_contract(self):
        c = m.validate(read(m.OUT))
        altered = deepcopy(c)
        altered['weights'] = [1.]
        with self.assertRaises(ValueError):
            m.validate(altered)
        altered = deepcopy(c)
        altered['individual']['joint_last_all'][-1] = 15
        with self.assertRaises(ValueError):
            m.validate(altered)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    args = cli.parse_args()
    local(args.study,args.version,args.dest)
