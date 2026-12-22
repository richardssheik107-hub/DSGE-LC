"""Physical-delivery target audit. No quote replacement, trading positions or policy changes."""
import argparse
import hashlib
import mmap
from pathlib import Path

import numpy as np

from . import expiry_clock as ec, grade_match as gm, quote_alignment as qa
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     months, private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_contract_target_20261223.json'
REGISTER = VERIFY/'lc_evidence_contract_target_sources_20261223.json'
FILES = list(dict.fromkeys([*qa.FILES,qa.OUT,Path(gm.__file__),Path(gm.pv.__file__),
                            ROOT/'docs/06_equation_chain.md',REGISTER,Path(__file__).resolve()]))
SOURCES = read(REGISTER)
TARGETS = ['expiry_spot','delivery_spot','weighted_spot','vwap','grid','vwap_with_end','last_close','last_day_vwap','raw_end']
FIELDS = ['close','settle']
PLAN = dict(months=['2024-02','2025-09'],targets=TARGETS,quote=FIELDS,days=[10,15],discount=25000,
            note='Fixed 20 contracts from 79. D is full delivery-month turnover divided by volume. '
                 'The floor-to-tick series is only a diagnostic and is never substituted into other archives. '
                 'No exchange-issued settlement series. Third subsequent session is the scheduled last '
                 'delivery date. No warrant-level product eligibility or price is observed. '
                 'All absolute errors in RMB/t. Log comparisons nominal unless labelled real. '
                 'Actual VWAP, volume weights and CPI observations are retrospective.')


def rules(base):
    from bs4 import BeautifulSoup
    from pypdf import PdfReader

    docs = {}
    for tag,h in SOURCES['documents'].items():
        p = base/h['relative']
        require(digest(p)==h['sha256'],tag+' archive')
        if h['pdf']:
            body = ''.join(z.extract_text() for z in PdfReader(p).pages)
        else:
            body = BeautifulSoup(p.read_bytes(),'lxml').get_text(strip=True)
        docs[tag] = ''.join(body.split())
    for tag in ['rules22','rules25']:
        require(all(k in docs[tag] for k in [
            '第七十五条','滚动交割配对日的当日结算价','交割月第一个交易日起至最后交易日所有成交价格的加权平均价',
            '第七十六条','非基准交割仓库与基准交割仓库的升贴水','第七十九条','按交割结算价进行结算处理']),
            'Delivery settlement')
    for tag in ['old','new']:
        require(all(s in docs[tag] for s in ['1吨/手','第10个交易日','最后交易日后的第3个交易日',
                '60天以内','240天以内','免检交割品牌','标准仓单','3月、7月、11月','成交价格按照成交量的加权平均价']),
                'Contract and warehouse')
    require(all(s in docs['old'] for s in ['99.5%','99.2%','贴水25000元/吨','50元/吨','磁性物质含量']),
            'Historical grade')
    require(all(s in docs['new'] for s in ['LC2512','贴水15000元/吨','20元/吨'])
            and '2512合约及以后合约' in docs['notice'] and '2024年12月17日结算时' in docs['notice']
            and '青海省-1000元/吨' in docs['region'],'Rule transition')
    return {k:h['sha256'] for k,h in SOURCES['documents'].items()}


def snapshots(path,meta,code,days):
    """Map one file at a time. Source hash covers the whole file. Only parse delivery month."""
    require(path.name==meta['filename']==code+'.csv' and path.stat().st_size==int(meta['bytes']),'Tape')
    result = {day:[0,0.,0.,0.] for day in days}
    with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as tape:
        require(hashlib.sha256(tape).hexdigest()==meta['sha256'],'Raw tick digest')
        header = tape.readline().decode('utf-8-sig').strip().split(',')
        require(header[:5]==['StockID','date','price','vol','amount'],'Tape fields')
        marker = code.lower().encode()+b','+days[0][:7].encode()+b'-'
        at = tape.find(marker)
        require(at>0 and tape[at-1:at]==b'\n','Calendar prefix')
        tape.seek(at)
        previous = ''
        while True:
            line = tape.readline()
            if not line:
                break
            require(line.startswith(marker),'Delivery-month tape')
            s = line.split(b',',5)
            day = s[1][:10].decode()
            require(previous<=day and day in result,'Tape session')
            previous = day
            price,vol,amount = map(float,s[2:5])
            require(vol>=0 and amount>=0 and (not vol or price>0)
                    and (vol or amount==0),'Invalid snapshot')
            q = result[day]
            q[0] += 1
            q[1] += vol
            q[2] += amount
            q[3] += vol*price
    require(min(q[0] for q in result.values())>0,'No observations for a scheduled day')
    return result


def bars_by_day(folder,meta,code,days):
    """No active 5-minute bars can be called zero only after comparing with the native tape."""
    tape = rows(folder/(code+'.csv'),meta['sha256'])
    output = {d:[] for d in days}
    for r in tape:
        day = r['date'][:10]
        if day in output:
            require(r['StockID'].upper()==code and float(r['vol'])>=0 and float(r['amount'])>=0,'Bar')
            output[day].append(r)
    return output


def terminal(q,v):
    q,v = np.asarray(q,float),np.asarray(v,float)
    require(q.shape==v.shape==(10,) and (q>=0).all() and (v>=0).all() and np.isfinite(q).all() and
            np.isfinite(v).all() and v.sum()>0 and
            np.array_equal(v==0,q==0),'Ten session totals')
    return float(q.sum()/v.sum())


def diagnostics(total,volume,tick):
    """Integer arithmetic. Both conventions are diagnostics, neither asserts a venue rule."""
    require(float(total).is_integer() and float(volume).is_integer() and
            total>0 and volume>0 and tick in (20,50),'Turnover grid')
    x,d = int(total),int(volume)*tick
    return (x//d)*tick,((2*x+d)//(2*d))*tick


def archive(home):
    folder = home/'缺口补采_20261217/期货与报价'
    ref = read(ec.st.SUP)['tables_read_or_catalogued']
    def lab(name):
        return rows(folder/name,ref['期货与报价/'+name])
    return (ec.st.ca.keymap(lab('source_hashes.csv'),'contract','frequency'),
            ec.st.ca.keymap(lab('tick_replay.csv'),'contract','trade_date'))


def collect(base,book,folder,src):
    main,spot,bars,sessions,cpi,counts = src
    require(counts==ec.validate(read(ec.OUT))['counts'],'Verified maturity dates')
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    meta,prior = archive(home)
    grades = gm.quotes(book)
    ticks = folder.parent.parent/'data_tick/futures'
    daily,contracts = [],[]
    for i,a in enumerate(main[1:]):
        c,e = a['contract'],a['end']
        issue = sessions[a['day'][:7]]
        start,update = issue[9],issue[14]
        sequence = sessions[e[:7]]
        d = sequence[:10]
        physical = sequence[12]
        require(start==a['day'] and update<d[0] and e==d[-1] and e<physical and
                c<='LC2509' and c=='LC'+e[2:4]+e[5:7],'Maturity dates')
        tick = 50 if e<'2024-12-17' else 20
        tape = snapshots(ticks/(c+'.csv'),meta[c,'tick'],c,d)
        bins = bars_by_day(folder,meta[c,'5min'],c,d)
        for day in [start,update,physical,*d]:
            close(spot[day],grades[day][0])
        period = []
        for day in d:
            n,v,m,q = tape[day]
            h = prior[c,day]
            for value,name in zip([n,v,m,q,tick],[ 'tick_count','vol','amount','matched','tick_size'],strict=True):
                close(value,float(h[name]))
            sums = [sum(float(z[t]) for z in bins[day]) for t in ['vol','amount']]
            close(sums[0],v)
            close(sums[1],m)
            daily_price,settle,close0,flag,grid = None,None,None,'no_trade',None
            if v:
                observed = bars[c,day]
                close(v,float(observed['volume']))
                close0 = float(observed['close_price'])
                close(close0,ec.st.ca.aggregate(bins[day])['close_price'])
                daily_price = m/v
                grid,_ = diagnostics(m,v,tick)
                settle = float(observed['settlement_raw'])
                flag = observed['settlement_flag']
                require(settle>0 and observed['expiry_rule_proxy']==e and
                        flag in ('in_range','outside_range'),'Observed daily series')
            else:
                require((c,day) not in bars and not m and not q,'Unexpected zero-volume observation')
            period.append(dict(contract=c,date=day,expiry=day==e,observations=n,volume=v,turnover=m,
                               price_volume=q,volume_bars=sums[0],turnover_bars=sums[1],
                               spot=spot[day],industrial=grades[day][1],close=close0,raw=settle,
                               flag=flag,tick=tick,day_vwap=daily_price,day_grid=grid))
        daily.extend(period)
        def col(key):
            return np.array([r[key] for r in period])
        v,m = col('volume'),col('turnover')
        avg = terminal(m,v)
        grid,near = diagnostics(m.sum(),v.sum(),tick)
        proxy = np.average(col('spot'),weights=v)
        close(avg,terminal(col('turnover_bars'),col('volume_bars')),1.e-10)
        model = terminal(col('price_volume'),v)
        result = dict(index=i,contract=c,start=start,update=update,expiry=e,delivery=physical,
                      expiry_spot=spot[e],delivery_spot=spot[physical],expiry_ind=grades[e][1],
                      delivery_ind=grades[physical][1],weighted_spot=proxy,
                      unweighted_spot=np.mean(col('spot')),weighted_ind=np.average(col('industrial'),weights=v),
                      vwap=avg,vwap_with_end=avg if v[-1]>0 else None,grid=grid,nearest=near,tick=tick,volume=v.sum(),turnover=m.sum(),proxy=model,
                      last_day_vwap=period[-1]['day_vwap'],last_close=period[-1]['close'],raw_end=period[-1]['raw'],
                      last_flag=period[-1]['flag'],first5=v[:5].sum()/v.sum(),last_weight=v[-1]/v.sum(),
                      before_cpi=cpi[start[:7]][0],end_cpi=cpi[e[:7]][0],
                      tape_sha=meta[c,'tick']['sha256'],bars_sha=meta[c,'5min']['sha256'])
        for j,date in [(10,start),(15,update)]:
            h = bars[c,date]
            require(h['settlement_flag']=='in_range' and h['expiry_rule_proxy']==e and
                    float(h['volume'])>0,'Observation window')
            for key,name in zip(FIELDS,['close_price','settlement_raw'],strict=True):
                result[key+str(j)] = float(h[name])
            result['spot'+str(j)] = spot[date]
        contracts.append(result)
    require([r['expiry'][:7] for r in contracts]==months(*PLAN['months']),'All targets')
    return daily,contracts


def average(u):
    return float(np.mean(u))


def signed(x):
    return dict(mean=average(x),mae=average(abs(x)),median=float(np.median(x)),minimum=float(x.min()),
                maximum=float(x.max()),positive=int(sum(x>0)),negative=int(sum(x<0)))


def score(target,p,f,relative):
    """Same origins for all endpoints. Errors are in yuan, signed changes in log units."""
    n = len(target)
    require(n==len(p)==len(f)==len(relative)>=5 and min(target.min(),p.min(),f.min())>0,'Matched data')
    x = np.log(f/p)
    y = np.log(target/p)
    gain = qa.loss(target-p,f-p)
    return dict(premium=qa.paired(x,y),real=qa.paired(x,y-np.log(relative)),
                direction=int(sum((target-p)*(f-p)>0)),zero=int(sum((target-p)*(f-p)==0)),
                spot=average(abs(target-p)),future=average(abs(target-f)),
                rmse=float(np.sqrt(average((target-f)**2))),gain=gain)


def interval_gain(f0,f1,low,high):
    """Exact support for mean absolute loss gains allowing any point in each closed interval."""
    require(np.all(high>=low),'Terminal range')
    values = [np.abs(t-f0)-np.abs(t-f1) for t in (low,high)]
    return [average(np.minimum(*values)),average(np.maximum(*values))]


def compare(rows0,target,price):
    z = [r for r in rows0 if r[target] is not None]
    def col(k):
        return np.array([r[k] for r in z],float)
    s,t = col('spot10'),col('spot15')
    f,u = col(price+'10'),col(price+'15')
    r = col('end_cpi')/col('before_cpi')
    y = col(target)
    fg = qa.loss(y-f,u-f)
    return dict(n=len(z),before=score(y,s,f,r),after=score(y,t,u,r),
                updates=fg,spot_updates=qa.loss(y-s,t-s),
                forecast_change=qa.paired(np.log(u/f),np.log(y/t)),
                same_direction=int(sum((y-f)*(u-f)>0)),flat=int(sum((y-f)*(u-f)==0)),
                first_year=average((abs(y-f)-abs(y-u))[[q['expiry'][:4]=='2024' for q in z]]),
                last_year=average((abs(y-f)-abs(y-u))[[q['expiry'][:4]=='2025' for q in z]]),
                alternate=[average((abs(y-f)-abs(y-u))[j::2]) for j in [0,1]])


def data_audit(daily,contracts):
    n = len(daily)
    active = [r for r in daily if r['volume']]
    mature = [r for r in contracts if r['raw_end'] is not None]
    prior = [r for r in active if not r['expiry']]
    return dict(sessions=n,rows=sum(r['observations'] for r in daily),active=len(active),
                spot_labels=len(contracts),empty=n-len(active),prior=len(prior),
                final_traded=len(mature),official=0,
                no_end=[r['contract'] for r in contracts if r['raw_end'] is None],
                zero=[[r['contract'],r['date']] for r in daily if not r['volume']],
                stale=[[r['contract'],r['date']] for r in prior if r['raw']!=r['day_grid']],
                unusual_prior=sum(r['flag']=='outside_range' for r in prior),
                final_outside=sum(r['last_flag']=='outside_range' for r in mature),
                daily_match=sum(r['raw']==r['day_grid'] for r in active if r['expiry']),
                exact=sum(r['raw_end']==r['vwap'] for r in mature),
                rounded=sum(r['raw_end']==r['nearest'] for r in mature),
                floor=sum(r['raw_end']==r['grid'] for r in mature),
                changed=sum(r['turnover']!=r['price_volume'] for r in active),
                max_grid=max(abs(r['grid']-r['vwap']) for r in contracts),
                by_grid={str(k):[sum(r['tick']==k for r in contracts),
                                 sum(r['tick']==k and r['grid']==r['raw_end'] for r in mature)]
                         for k in (20,50)})


def partition(basis,end,weighted,delivery):
    """Project common-clock changes and two wedges on the original basis."""
    require(len(basis)>=5 and basis.shape==end.shape==weighted.shape==delivery.shape,'Partition')
    parts = np.stack([end,weighted,delivery])
    def split(take):
        a = basis[take]
        w = parts[:,take]
        y = w.sum(0)
        jac = np.sqrt(qa.cc(a,a)*qa.cc(y,y))
        require(jac>1.e-14,'Nontrivial price movements')
        out = [float(qa.cc(a,v)/jac) for v in w]
        close(sum(out),qa.rho(a,y))
        return out
    omit = np.array([split(np.arange(len(basis))!=i) for i in range(len(basis))])
    return dict(values=split(slice(None)),low=omit.min(0).tolist(),high=omit.max(0).tolist())


def alignment(daily,contracts):
    def col(key,data=contracts):
        return np.array([r[key] for r in data],float)
    d,w,e,l = [col(k) for k in ['vwap','weighted_spot','expiry_spot','delivery_spot']]
    f,u = col('close10'),col('close15')
    h = d-e
    amount = float(h@h)
    # Decompose the squared wedge without assuming independent errors.
    components = [float(h@v/amount) for v in (d-w,w-e)]
    grade = col('spot',daily)-col('industrial',daily)
    # z is an illustrative buyer marked value, assuming the product qualifies and ignoring costs.
    def difference(ms):
        return signed(np.array(ms))
    physical = {}
    for key,cash,ordinary in [('end',e,col('expiry_ind')),('delivery',l,col('delivery_ind'))]:
        g = ordinary+PLAN['discount']
        for delta,market in [(0.,cash),(-PLAN['discount'],ordinary)]:
            # Prices before tax/fees/financing adjustments. Futures P/L plus receipt less invoice.
            close(max(abs((d-f)+(market-(d+delta))-(market-delta-f))),0.,1e-8)
        physical[key] = dict(cash=signed(d-cash),grade=signed(cash-ordinary),
                             alternative=signed(g-cash),conditional_gap=signed(d-g),
                             regional_gap=signed(d-1000-cash))
    dates = [r for r in contracts if r['raw_end'] is not None]
    spread = dict(weighted=signed(d-w),calendar=signed(w-e),delivery=signed(l-e),
                  terminal=signed(h),simple=signed(d-col('unweighted_spot')),
                  vs_daily=signed(col('vwap',dates)-col('last_day_vwap',dates)),
                  vs_close=signed(col('vwap',dates)-col('last_close',dates)),
                  vs_proxy=signed(d-col('proxy')))
    split = {}
    for k in ['10','15']:
        p = col('spot'+k)
        b = np.log(col('close'+k)/p)
        split[k] = partition(b,np.log(e/p),np.log(w/e),np.log(d/w))
    return dict(spread=spread,components=components,split=split,daily_grade=difference(grade),
                before5=signed(col('first5')),end_share=signed(col('last_weight')),physical=physical,
                bracket=interval_gain(f,u,col('grid'),col('grid')+col('tick')),
                changes=dict(close10=signed(f-e),close15=signed(u-e)))


def verify_loss(x,n):
    qa.check_loss(x,n)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['rules']=={k:q['sha256'] for k,q in SOURCES['documents'].items()},
            'Rule sources')
    a = v['coverage']
    require(a['sessions']==200 and a['rows']==481973 and a['active']==193 and a['empty']==7 and
            a['official']==0 and a['spot_labels']==20 and a['prior']==176 and a['final_traded']==17
            and a['final_outside']==15 and a['floor']==17 and a['daily_match']==1 and
            a['changed']==143 and a['unusual_prior']==16 and len(a['stale'])==3 and
            a['by_grid']=={'20':[9,8],'50':[11,9]} and a['no_end']==['LC2402','LC2409','LC2505']
            and len(a['zero'])==7 and 0<=a['max_grid']<50,'Audit support')
    require(list(v['results'])==TARGETS,'Endpoints')
    for target,group in v['results'].items():
        n = 17 if target in ('vwap_with_end','last_close','last_day_vwap','raw_end') else 20
        require(list(group)==FIELDS,'Quotation fields')
        for key,r in group.items():
            require(r['n']==n and 0<=r['same_direction']<=n-r['flat'],'Repricing')
            for label in ['before','after']:
                item = r[label]
                verify_loss(item['gain'],n)
                qa.check_pair(item['premium'])
                qa.check_pair(item['real'])
                require(0<=item['direction']<=n-item['zero'] and
                        0<=item['future']<=item['rmse']+1e-10,'Endpoint forecast errors')
                close(item['gain']['gain'],item['spot']-item['future'])
            for field in ['updates','spot_updates']:
                verify_loss(r[field],n)
            for name,metric in [('updates','future'),('spot_updates','spot')]:
                close(r[name]['gain'],r['before'][metric]-r['after'][metric])
            qa.check_pair(r['forecast_change'])
            count = 11 if n==20 else 9
            close((count*r['first_year']+(n-count)*r['last_year'])/n,r['updates']['gain'])
            close(sum(((n+1-i)//2)*g for i,g in enumerate(r['alternate']))/n,r['updates']['gain'])
            if target=='expiry_spot':
                ref = qa.validate(read(qa.OUT))['prices'][key]
                for z,expected in [('before',ref['current']['expiry']),('after',ref['panels']['5']['revised_r'])]:
                    for x,y in zip(r[z]['real'],expected,strict=True):
                        close(x,y,1.e-10)
    g = v['alignment']
    close(sum(g['components']),1.,1.e-10)
    for j,label in [('10','before'),('15','after')]:
        split = g['split'][j]
        close(sum(split['values']),v['results']['vwap']['close'][label]['premium'][0])
        require(all(l<=u for l,u in zip(split['low'],split['high'],strict=True)), 'Leave-one support')
    for k in ['end','delivery']:
        ph = g['physical'][k]
        close(ph['grade']['mean']+ph['alternative']['mean'],PLAN['discount'])
        close(ph['cash']['mean']-ph['alternative']['mean'],ph['conditional_gap']['mean'])
        close(ph['cash']['mean']-ph['regional_gap']['mean'],1000.)
    for s in [*g['spread'].values(),*g['changes'].values(),g['daily_grade'],g['before5'],g['end_share'],
              *[s for t in g['physical'].values() for s in t.values()]]:
        require(np.isfinite(list(s.values())).all() and s['minimum']-1.e-10<=s['mean']<=s['maximum']+1e-10
                and s['mae']>=abs(s['mean'])-1.e-10,'Finite deviations')
    close(g['spread']['terminal']['mean'],g['spread']['weighted']['mean']+g['spread']['calendar']['mean'])
    for t in ['grid','vwap']:
        require(g['bracket'][0]-1.e-10<=v['results'][t]['close']['updates']['gain']<=g['bracket'][1]+1.e-10,
                'Rounding support')
    return v


def run(base,book,folder,out):
    private_directory(out)
    documents = rules(base)
    daily,contracts = collect(base,book,folder,ec.source(base,book))
    z = dict(plan=PLAN,rules=documents,sha256_lf=fingerprints(FILES),coverage=data_audit(daily,contracts),
             alignment=alignment(daily,contracts),
             results={t:{k:compare(contracts,t,k) for k in FIELDS} for t in TARGETS})
    return finish(out,validate(z),{'delivery_days.csv':daily,'contracts.csv':contracts})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','book','bars','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.book,args.bars,args.out)
    if args.publish:
        write_json(OUT,result)
