"""Sections 217 / 241: separate a contract's last available bar from its last trading day."""
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
from unicodedata import normalize

import numpy as np

from . import quote_clock_check as cc, realized_gap as rg
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     mapped, measurement, months, private_directory, read, require,
                     rows, write_json)

REG = ROOT/'references/lc_evidence_expiry_verify_20261225.json'
PLAN = read(REG)
OUT = VERIFY/REG.name
RULES = VERIFY/'lc_evidence_contract_target_sources_20261223.json'
FILES = [*cc.FILES, cc.OUT, rg.OUT, RULES, REG, Path(rg.__file__).resolve(), Path(__file__).resolve()]
CASES = PLAN['candidates']
PATTERNS = {
    'xf2409': r'广期所:2024年9月13日:lc2409、si2409合约的最后交易日',
    'cy2409': r'2024年9月13日.{0,36}广期所2409合约最后交易日',
    'hc2409': r'广期所期货品种2409合约的最后交易日为2024年9月13日',
    'hc2505': r'广期所期货品种2505合约的最后交易日为2025年5月19日',
    'bh2505': r'广期所.{0,32}5月19日所有2505合约最后交易日',
    'gs2505': r'05月19日广期所2505合约最后交易日',
    'sh2602': r'2026/2/13星期五广期所合约最后交易日lc2602',
    'jx2602': r'2026年2月13日到期.{0,12}si、lc、ps\(2602\).{0,28}广期所',
    'xd2602': r'2026-02-13星期五.{0,88}广期所2602期货合约最后交易日',
}
RANGES = ('reference','late')
REPORTS = ('rule','bar','exclude_impacted_pairs')


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def extract(path, page):
    if path.suffix == '.pdf':
        raw = subprocess.check_output(['pdftotext','-layout','-f',str(page),'-l',str(page),
                                       '-enc','UTF-8',str(path),'-']).decode('utf8')
    else:
        require(page == 1 and path.suffix == '.html', 'Notice format')
        parser = Text()
        parser.feed(path.read_text(encoding='gb18030' if path.stem=='xf2409' else 'utf8'))
        parser.close()
        raw = ''.join(parser.parts)
    return re.sub(r'\s+', '', normalize('NFKC',raw))


def evidence(src):
    """Read original public bytes and retrieval receipts. Never infer an event from denied pages."""
    rules = read(RULES)['documents']
    for key,meta in PLAN['sources'].items():
        receipt = src/(key+'.json')
        require(digest(receipt)==meta['receipt_sha256'], 'Source receipt '+key)
        r = read(receipt)
        require(r['key']==key and all(r.get(k)==meta.get(k) for k in
                ('url','time','status','file','sha256','size','error')), 'Retrieval ledger '+key)
        if 'file' in meta:
            path = src/meta['file']
            require(path.stem==key and digest(path)==meta['sha256'] and
                    path.stat().st_size==meta['size'], 'Raw source '+key)
        if meta['role']=='exchange_blocked':
            require('Hostname mismatch' in r['why'] and 'file' not in meta,'Official access status')
        if meta['role'] not in ('exchange_rule_reprint','broker_notice'):
            continue
        require(meta['status']==200 and r['redirect']==meta['url'],'Response '+key)
        page = extract(path,meta['page'])
        if key in PATTERNS:
            require(re.search(PATTERNS[key],page),'No dated futures notice '+key)
        else:
            old = rules[{'mirror23':'old','mirror24':'new'}[key]]
            require(old['sha256']==meta['sha256'] and
                    '第十六条碳酸锂期货合约的最后交易日为合约月份的第10个交易日' in page and
                    '最后交割日为最后交易日后的第3个交易日' in page, 'Rule article '+key)


def trading(base):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    raw,days,last = cc.q.lo.sources(home)
    previous = read(cc.q.lo.TARGET)['local_sha256']['delivery_days.csv']
    tick = {(r['contract'],r['date']):r for r in rows(base/PLAN['prior']['tick'],previous)}
    records,rule = {},{}
    for month in months('2024-06','2026-07'):
        contract = 'LC'+month[2:].replace('-','')
        cal = [d for d in days if d[:7]==month]
        end = rule[contract] = cal[PLAN['rule_rank']-1]
        bar = last[contract]
        if bar==end:
            continue
        require(bar<end==CASES.get(contract) and bar in cal,'Unreviewed expiry '+contract)
        gap = cal[cal.index(bar)+1:cal.index(end)+1]
        require(all((contract,d) not in raw for d in gap) and (contract,bar) in raw,
                'Unexpected Sina observations')
        cc.q.lo.quote(raw[contract,bar])
        status = 'unresolved'
        if contract in ('LC2409','LC2505'):
            require(all(tick[contract,d]['flag']=='no_trade' and int(tick[contract,d]['observations'])>0
                        and float(tick[contract,d]['volume'])==0 and tick[contract,d]['expiry']=='True'
                        for d in gap),'Prior tick cross-check')
            status = '116_zero_volume'
        records[contract] = dict(last_bar=bar,rank=cal.index(bar)+1,rule=end,
                                 gap_sessions=len(gap),absent=gap,prior_check=status,
                                 notices=[k for k in PATTERNS if k.endswith(contract[2:])])
    require(set(records)==set(CASES), 'Terminal differences')
    return records,days,last,rule


def gap217(base,rule,last):
    """Only the terminal survey spot changes. Inflation and prior regressors are not shifted."""
    ref = read(rg.OUT)
    meta = ref['plan']
    source = rows(base/PLAN['prior']['gap'], ref['local_sha256']['calendar.csv'])
    by = {(r['label'],r['month']):r for r in source}
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    daily = mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    require(len(by)==len(source)==720 and len(meta['obs'])==48 and
            meta['dates']==months(*PLAN['windows']['reference']),'Calendar 217')
    links = []
    for label in meta['obs']:
        for t in meta['dates']:
            r = by[label,t]
            code = r['contract']
            bar,end = last[code],rule[code]
            require(r['quote']<bar<=end==r['expiry'] and
                    str(np.datetime64(t,'M')+1)==end[:7], 'Expiry 217')
            close(float(daily[end]['P']),float(r['realized']))
            links.append(dict(**r,archive=bar,archive_spot=daily[bar]['P']))
    affected = {r['month']:r['contract'] for r in links if r['archive']!=r['expiry']}
    keep = [j for j,t in enumerate(meta['dates']) if t not in affected]
    result = dict(affected=affected,metrics={})
    table = []
    levels = np.array([[float(r[k]) for k in
                        ('p','q','i','b','current','future','realized','archive_spot','inflation')]
                       for r in links]).reshape(48,15,9)
    for unit in ('nominal','real'):
        a = levels[:,:,8] if unit=='real' else 0.
        trials = {}
        for mode in REPORTS:
            price = levels[:,:,7 if mode=='bar' else 6]
            data = np.dstack((levels[:,:,:4],np.log(price/levels[:,:,4])-a,
                              np.log(price/levels[:,:,5])-a))
            if mode=='exclude_impacted_pairs':
                data = data[:,keep,:]
            values = rg.stats(data)
            if mode=='rule':
                anchor = 'real_clocks' if unit=='real' else 'clocks'
                for field,bounds in rg.span(values,rg.FIELDS).items():
                    np.testing.assert_allclose(bounds,ref['observed'][anchor][field],atol=1e-11,rtol=0)
            trials[mode] = values
            for label,row in zip(meta['obs'],values,strict=True):
                table.append(dict(unit=unit,mode=mode,label=label,n=data.shape[1],
                                  **dict(zip(rg.FIELDS,row.tolist(),strict=True))))
        report = {}
        for mode,matrix in trials.items():
            main = {}
            for j in meta['primary']:
                main[meta['obs'][j]] = dict(zip(rg.FIELDS,matrix[j].tolist(),strict=True))
            report[mode] = dict(primary=main,n=13 if mode==REPORTS[-1] else 15,
                                ranges=rg.span(matrix,rg.FIELDS),
                                flipped={field:int((v*w<0).sum()) for field,v,w in
                                         zip(rg.FIELDS[:3],matrix.T[:3],trials['rule'].T[:3],strict=True)})
        result['metrics'][unit] = report
    return result,links,table


def windows241(base,book,days,last,rule):
    """Two timings for each of the same adjacent monthly contracts and five event offsets."""
    info = cc.q.inputs(base,book)
    cal,spot,cpi,codes,raw = info
    ref = read(cc.OUT)['supplement']
    outputs,events,tape = {},[],[]
    extra = 'LC2607'
    path = base/'第一阶段_产业依据与方程检验/研究复核/补采_期货/sina_lc2607.txt'
    packet = re.search(r'=\((\[.*\])\);',path.read_text(encoding='utf8'),re.S)
    for r in json.loads(packet.group(1)):
        if r['d'] in ('2026-06-15','2026-06-16'):
            raw[extra,r['d']] = r
    for j,quote in enumerate(cc.PLAN['futures']):
        outputs[quote] = {}
        for mode,endpoints in [('bar',last),('rule',rule)]:
            fixed,all_fixed = {},{}
            for h in PLAN['sessions']:
                chosen = {}
                for t in cc.q.M:
                    d = days[days.index(endpoints[codes[t]])-h]
                    if d[:7]==t and d<=PLAN['day_cutoff']:
                        chosen[t] = d
                valid = {}
                for p,t in zip(cc.q.M,cc.q.M[1:]):
                    if t not in chosen or p not in chosen:
                        continue
                    row = cc.repricing(info,chosen[t],chosen[p],quote)
                    if row is not None:
                        valid[t] = row
                        tape.append(dict(quote=quote,mode=mode,h=h,**row))
                all_fixed[h] = valid
            for w in RANGES:
                dates = months(*PLAN['windows'][w])
                x,changes = [],[]
                for t in dates:
                    prev = str(np.datetime64(t,'M')-1)
                    d = endpoints[codes[prev]]
                    rank = cal[t].index(d)
                    xt = np.log(spot[cal[t][9]]/spot[cal[prev][9]])-np.log(cpi[t]/cpi[prev])
                    x.append(xt)
                    diffs = []
                    for o in PLAN['offsets']:
                        a,b = cal[t][rank+o-1:rank+o+1]
                        code = codes[t]  # NEXT contract on both days
                        old,new = [cc.q.lo.quote(raw[code,day]) for day in (a,b)]
                        value = np.log(new[j]/old[j])
                        diffs.append(value)
                        events.append(dict(quote=quote,mode=mode,window=w,month=t,near=codes[prev],
                                           centre=d,offset=o,contract=code,start=a,end=b,
                                           x=xt,change=value,range_ok=old[2] and new[2]))
                    changes.append(diffs)
                event = np.corrcoef(np.column_stack([x,changes]),rowvar=False)[0,1:].tolist()
                target = 'event' if mode=='bar' else 'calendar'
                np.testing.assert_allclose(event,ref[quote]['events'][w][target],atol=1e-11,rtol=0)
                common = cc.usable(dates,list(all_fixed.values()))
                term = {}
                for h,links in all_fixed.items():
                    valid = cc.usable(dates,[links])
                    term[str(h)] = dict(available=cc.summary(cc.arrays(links,valid)),
                                        common=cc.summary(cc.arrays(links,common)),
                                        flagged=[t for t in valid if not links[t]['range_ok']])
                    if mode=='bar':
                        for k in ('available','common'):
                            for key,val in term[str(h)][k].items():
                                close(val,ref[quote]['fixed'][w][str(h)][k][key],1e-11)
                fixed[w] = dict(event=event,n=len(x),common=common,tenor=term)
            outputs[quote][mode] = fixed
    return outputs,events,tape


def validate(v):
    check_hashes(v,FILES)
    require(list(PLAN['windows'])==list(RANGES) and PLAN['rule_rank']==10 and
            CASES==dict(LC2409='2024-09-13',LC2505='2025-05-19',LC2602='2026-02-13') and
            PLAN['offsets']==cc.PLAN['offsets'] and PLAN['sessions']==cc.PLAN['sessions'] and
            PLAN['day_cutoff']==cc.PLAN['end'] and PLAN['comparisons']==list(REPORTS),'Design')
    require(v['sources']==dict(Counter(z['role'] for z in PLAN['sources'].values())) and
            v['sources']['broker_notice']==9 and v['sources']['exchange_rule_reprint']==2 and
            v['sources']['exchange_blocked']==3, 'Evidence counts')
    require(set(v['dates'])==set(CASES) and v['checked_contracts']==26,'Dates')
    ledger = PLAN['sources']
    for code,day in CASES.items():
        z = v['dates'][code]
        n = 4 if code=='LC2602' else 1
        require(z['rule']==day and z['rank']==10-n and len(z['absent'])==z['gap_sessions']==n and
                z['absent']==sorted(set(z['absent'])) and z['last_bar']<z['absent'][0] and
                z['absent'][-1]==day and (z['prior_check']=='unresolved')==(n==4),'Bar discrepancy')
        names = z['notices']
        require(len({ledger[k]['owner'] for k in names})==len(names)==3 and
                all(k in PATTERNS and k.endswith(code[2:]) and ledger[k]['role']=='broker_notice'
                    and ledger[k]['status']==200 for k in names), 'Independent broker notices')
    prior = read(rg.OUT)['observed']
    require(v['gap217']['affected']=={'2024-08':'LC2409','2025-04':'LC2505'}, 'Affected quotes')
    for unit in ('nominal','real'):
        a = v['gap217']['metrics'][unit]
        for mode in REPORTS:
            z = a[mode]
            require(z['n']==(13 if mode==REPORTS[-1] else 15) and
                    all(0<=n<=48 for n in z['flipped'].values()),'Gap support')
            for label,row in z['primary'].items():
                close(row['ib'],row['g_part']-row['e_part'],1e-10)
                close(row['relative_rmse'],row['rmse_e']/row['rmse_g'],1e-11)
                if mode=='rule':
                    for k,val in row.items():
                        close(val,prior['primary'][label][unit][k],1e-11)
                if mode=='bar':
                    close(row['ib'],a['rule']['primary'][label]['ib'],1e-11)
    prev = read(cc.OUT)['supplement']
    for quote in cc.PLAN['futures']:
        for mode,key in [('bar','event'),('rule','calendar')]:
            for w in RANGES:
                z = v['windows241'][quote][mode][w]
                np.testing.assert_allclose(z['event'],prev[quote]['events'][w][key],atol=1e-11,rtol=0)
                require(z['n']==prev[quote]['events'][w]['n'] and
                        len(z['common'])==len(set(z['common'])) and
                        set(z['common']).issubset(months(*PLAN['windows'][w])),'Event support')
                for h in PLAN['sessions']:
                    r = z['tenor'][str(h)]
                    require(len(z['common'])==r['common']['n']<=r['available']['n']<=z['n'],
                            'Tenor support')
                    if mode=='bar':
                        for k in ('common','available'):
                            close(r[k]['rho'],prev[quote]['fixed'][w][str(h)][k]['rho'],1e-11)
    require(set(v['local_sha256'])=={'gap_links.csv','gap_stats.csv','events.csv','tenors.csv'} and
            all(len(s)==64 for s in v['local_sha256'].values()),'Private hashes')
    return v


def run(base,book,src,out,publish=False):
    evidence(src)
    dates,days,last,rule = trading(base)
    gap,links,stats = gap217(base,rule,last)
    clocks,events,tenors = windows241(base,book,days,last,rule)
    private_directory(out)
    v = dict(sha256_lf=fingerprints(FILES),checked_contracts=len(rule),dates=dates,
             sources=dict(Counter(z['role'] for z in PLAN['sources'].values())),
             gap217=gap,windows241=clocks)
    report = finish(out,v,{'gap_links.csv':links,'gap_stats.csv':stats,'events.csv':events,
                           'tenors.csv':tenors})
    validate(report)
    if publish:
        write_json(OUT,report)
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','book','src','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
