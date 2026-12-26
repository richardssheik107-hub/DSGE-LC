"""Public financial-report index. Read original PDFs offline and separate firm scopes."""
import argparse
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
import re
import subprocess

from .record import ROOT, VERIFY, digest, read, rows, mapped, require, write_csv, write_json, fingerprints, check_hashes

DOC = ROOT/'references/lc_evidence_delivery_firms_20261226.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = [DOC,Path(__file__).resolve()]
SCOPE = {'kd':'Lanke_only','zg':'Zangge_ex_associate','yh':'SaltLake_group_control','yx':'Yongxing_excluded'}
ZERO = D('0')
NUMBER = r'(\d[\d,]*(?:\.\d+)?)'
CHRONO = ['2023Q4']+[f'{y}Q{q}' for y in range(2024,2027) for q in range(1,5) if (y,q)<(2026,4)]


def quantity(token,unit):
    require(unit in ('吨','万吨'),'Product units')
    v = D(token.replace(',',''))
    scale = D(10000) if unit=='万吨' else D(1)
    require(v.is_finite() and v>=0,'Physical quantity')
    return v*scale, D(10)**v.as_tuple().exponent*scale/2


def one(rx,s,label):
    hits = set(re.findall(rx,s))
    require(len(hits)==1,'Missing or ambiguous '+label)
    return hits.pop()


def extract(r,p):
    k = r['id']
    company = k[:2]
    s = re.sub(r'\s+','',p)
    require('碳酸锂' in s,'No commodity label')
    if company=='yx':
        return ()
    if company=='kd':
        require('蓝科锂业' in s,'Lanke perimeter')
        x = one(r'碳酸锂(?:产量|产品)约?'+NUMBER+r'万吨[，、](?:销售碳酸锂产品|销量)约?'+
                NUMBER+r'万吨(?:，(?:期末库存|库存量)约?'+NUMBER+'万吨)?',s,k)
        require(bool(x[2])==(k not in ('kd25','kd26H1','kd26Q3')),'Actual inventory endpoint')
        return x
    if r['period'].endswith('Q4'):
        printed = r'([0-9,]+\.\d{2})'
        gaps = r'[\d,.\-+%]+'
        sales,q,i = one('销售量吨'+printed+gaps+'碳酸锂制造业生产量吨'+printed+gaps+'库存量吨'+printed,s,k)
        return q,sales,i
    if k in ('zg24q3','zg25q3','zg26Q1'):
        require('产量（吨）' in s and '销量（吨）' in s,'Paired tonne columns')
        return (*one(r'碳酸锂\s+'+NUMBER+r'\s+'+NUMBER+r'\s+',p,k),'')
    if k=='yh24Q3':
        rx = r'碳酸锂的产量和销量均实现了显著增长，产量达到约'+NUMBER+'吨，销售量约为'+NUMBER+'吨'
    elif k=='yh25H1':
        rx = '碳酸锂'+NUMBER+r'万吨，销售氯化钾[\d.]+万吨、碳酸锂'+NUMBER+'万吨'
    elif k=='yh26Q3':
        require('五矿盐湖' in s and '追溯调整' in s,'Group break')
        return one('碳酸锂产量'+NUMBER+'万吨',s,k),'',''
    else:
        rx = '碳酸锂产量约?'+NUMBER+r['unit']+r'.{0,48}?销量(?:则达到)?约?'+NUMBER+r['unit']
    return (*one(rx,s,k),'')


def page(pdf,j):
    cmd = ['pdftotext','-f',str(j),'-l',str(j),'-layout','-enc','UTF-8',str(pdf),'-']
    return subprocess.run(cmd,check=True,capture_output=True).stdout.decode('utf8')


def sources(folder):
    indexes = {}
    for name,info in P['index'].items():
        probe = folder/(name+'.json')
        require(digest(probe)==info['sha256'],'Local CNInfo query receipt '+name)
        raw = read(probe)
        require(len(raw.get('announcements') or [])==raw['totalAnnouncement']==info['count'],'Index length')
        if info['query']=='periodic':
            indexes[name[:2]] = mapped(raw['announcements'],'adjunctUrl')
    output = []
    for r in P['sources']:
        k = r['id']
        code = k[:2]
        url = r['url']
        suffix = url.removeprefix('https://static.cninfo.com.cn/')
        require(suffix.startswith('finalpage/'+r['disclosed']+'/'),'Official disclosure date')
        x = indexes[code][suffix]
        require((x['secCode'],x['secName'],x['announcementTitle'])==
                (r['code'],r['company'],r['title']) and '摘要' not in r['title'],'Issuer and report')
        pdf = folder/(k+'.pdf')
        require(pdf.stat().st_size==r['size'] and digest(pdf)==r['sha256'],'Original PDF '+k)
        raw = page(pdf,r['page'])
        scope = SCOPE[code]+('_new_group' if code=='yh' and r['period'][:4]=='2026' else '')
        vals = extract(r,raw)
        parts = {j:re.sub(r'\s+','',page(pdf,j)) for j in r['check_pages']}
        compact = re.sub(r'\s+','',raw)
        if k=='zg25':
            require('停产' in parts[16] and '尽产尽销' in compact and '发运报表' in parts[90] and
                    '《结算函》或《收货确认函》' in parts[120],'Transfer and stoppage')
        if k=='zg26H1':
            require('《结算函》或《收货确认函》' in parts[81],'Revenue timing')
        if k=='yh25':
            require('自提' in parts[28] and '发运' in parts[28] and '销售结算单' in parts[79],'Group modes')
        if k=='yh26H1':
            require('五矿盐湖' in compact and '2026年1月31日' in compact and '合并报表' in compact,'Scope')
        if k=='yx26H1':
            require('原材料供应、产能及订单' in compact,'Qualitative constraints')
        if k=='zg26Q3':
            require('重要参股公司经营情况' in compact and '麻米错' in compact,'Separate associate')
            direct = one('本报告期内，公司碳酸锂产量'+NUMBER+'吨.{0,20}销量'+NUMBER+'吨',parts[6],k)
            matrix = r'\s*吨\s+'+r'\s+'.join([NUMBER]*4)
            cross = one(r'产量'+matrix+r'\s*销量'+matrix,raw,k)
            require((cross[0],cross[4])==direct,'Q3 table and paragraph')
        role = 'primary' if code in ('kd','zg') else ('group_only' if code=='yh' else 'no_pair')
        record = dict(id=k,scope=scope,period=r['period'],role=role,disclosed=r['disclosed'],
                      link=url,page=r['page'],unit=r['unit'])
        for col,token in zip(('q','s','i'),vals or ('','',''),strict=True):
            record[col+'_raw'] = token
            record[col],record[col+'_half'] = quantity(token,r['unit']) if token else ('','')
        output.append(record)
    actual = mapped(output,'id')
    for col,start in [('q',0),('s',4)]:
        ytd = [actual[x][col] for x in ('zg26Q1','zg26H1','zg26Q3','zg25q3')]
        require([quantity(v,'吨')[0] for v in cross[start:start+4]]==
                [ytd[2]-ytd[1],ytd[1]-ytd[0],ytd[2],ytd[3]],'Quarter and cumulative cross-check')
    return output


def movement(value,width):
    return 'retained' if value>width else 'released' if value < -width else 'undetermined'


def gap(x):
    return x['q']-x['s'],x['q_half']+x['s_half']


def quarterly(series):
    """Only primary firms have matched one-product time series."""
    require([x['period'] for x in series]==CHRONO and len({x['scope'] for x in series})==1
            and all(x['role']=='primary' for x in series),'One primary series, no gaps')
    out = []
    anchor = series[0]
    for prior,x in zip(series,series[1:]):
        values = {}
        for field in ('q','s'):
            carry = x['period'].endswith('Q1')
            values[field] = x[field]-(ZERO if carry else prior[field])
            h = field+'_half'
            values[h] = x[h]+(ZERO if carry else prior[h])
            require(values[field]>values[h],'Positive quarterly output and sales')
        change,half = gap(values)
        # Sum cumulative gaps algebraically. Interior cumulative endpoints cancel.
        total,width = gap(x)
        start,h = gap(anchor)
        total -= start
        width += h
        for year in range(int(anchor['period'][:4]),int(x['period'][:4])):
            end = next(y for y in series if y['period']==str(year)+'Q4')
            t,w = gap(end)
            total += t
            width += w
        if anchor['period'].endswith('Q4'):
            width -= 2*h
        known = x['i']!=''
        zero_flow = anchor['i']+total
        tolerance = anchor['i_half']+width
        adj = x['i']-zero_flow if known else ''
        band = tolerance+x['i_half'] if known else ''
        status = ('fits' if abs(adj)<=band else 'fails') if known else 'unobserved'
        out.append(dict(id=x['id'],quarter=x['period'],scope=x['scope'],as_of=x['disclosed'],
                        **values,gap=change,gap_half=half,direction=movement(change,half),
                        sign_4x=movement(change,4*half),
                        fraction=round(change/values['q'],8),
                        stock=x['i'],stock_half=x['i_half'],anchor=anchor['id'],span_gap=total,
                        span_half=width,no_adjustment_level=zero_flow,no_adjustment_half=tolerance,
                        adjustment=adj,adjustment_half=band,stock_check=status))
        if known:
            anchor = x
    return out


def annual(data):
    out = []
    for code in ('zg','yh'):
        series = [x for x in data if x['period'].endswith('Q4') and x['id'].startswith(code)]
        for a,b in zip(series,series[1:]):
            delta,h = gap(b)
            diff = b['i']-a['i']-delta
            width = a['i_half']+b['i_half']+h
            out.append(dict(scope=b['scope'],id=b['id'],as_of=b['disclosed'],gap=delta,
                            inventory_change=b['i']-a['i'],adjustment=diff,half=width))
    return out


def summary(records,quarters,annuals):
    firms = {}
    signs = ('retained','released','undetermined')
    for key in ('kd','zg'):
        series = [r for r in quarters if r['id'].startswith(key)]
        require(len(series)==11,'Eleven quarters')
        status = Counter(x['stock_check'] for x in series)
        firms[key] = dict(count=len(series),
                          signs=[sum(x['direction']==d for x in series) for d in signs],
                          signs_4x=[sum(x['sign_4x']==d for x in series) for d in signs],
                          observed_ends=status['fits']+status['fails'],unmatched_ends=status['fails'],
                          missing_ends=status['unobserved'])
    kd,zg = [[x for x in quarters if x['id'].startswith(k)] for k in ('kd','zg')]
    paired = [int({x[d],y[d]}=={'retained','released'}) for d in ('direction','sign_4x')
              for x,y in zip(kd,zg,strict=True)]
    return dict(sources=len(records),new_downloads=sum('fetched_utc' in r for r in P['sources']),
                roles=dict(Counter(r['role'] for r in records)),firms=firms,
                opposite=sum(paired[:11]),opposite_4x=sum(paired[11:]),
                annual_tests=len(annuals),annual_ok=sum(abs(r['adjustment'])<=r['half'] for r in annuals),
                primary_all_measured=False,order_dates_verified=False)


TABLES = ('reports.csv','quarters.csv','annual.csv')


def validate(result):
    check_hashes(result,FILES)
    require(result['version']==P['version'] and set(result['files'])==set(TABLES)
            and all(len(bytes.fromhex(h))==32 for h in result['files'].values()),'Receipt')
    r = result['counts']
    require(r['sources']==len(P['sources'])==39 and r['new_downloads']==23 and
            r['roles']==dict(primary=24,group_only=12,no_pair=3) and
            r['annual_tests']==r['annual_ok']==4,'Report universe')
    require(not r['primary_all_measured'] and not r['order_dates_verified'] and
            0<r['opposite_4x']<=r['opposite']<=11,'Scope')
    for k,x in r['firms'].items():
        require(x['count']==sum(x['signs'])==sum(x['signs_4x'])==11 and
                x['observed_ends']+x['missing_ends']==11 and
                x['observed_ends']=={'kd':8,'zg':2}[k],'Stock coverage')
    return result


def verify(folder=None):
    r = validate(read(OUT))
    if folder:
        require(read(folder/'audit.json')==r,'Local receipt')
        for k,n in zip(TABLES,(39,22,4),strict=True):
            require(len(rows(folder/k,r['files'][k]))==n,'Output coverage')
    return r


def build(folder,dest,public=False):
    require(not dest.exists() and not dest.resolve().is_relative_to(ROOT)
            and not dest.resolve().is_relative_to(folder.resolve()),'Fresh private destination')
    reports = sources(folder)
    periods = [y for k in ('kd','zg') for y in quarterly([x for x in reports if x['id'].startswith(k)])]
    years = annual(reports)
    for name,table in zip(TABLES,(reports,periods,years),strict=True):
        write_csv(dest/name,table)
    result = validate(dict(version=P['version'],sha256_lf=fingerprints(FILES),
                           files={k:digest(dest/k) for k in TABLES},counts=summary(reports,periods,years)))
    write_json(dest/'audit.json',result)
    if public:
        write_json(OUT,result)
    verify(dest)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    p.add_argument('--dest',type=Path)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.source:
        require(a.dest,'Provide destination')
        build(a.source,a.dest,a.public)
    else:
        require(not a.public,'Full inputs for rebuild')
        verify(a.dest)
    print(P['version'],'verified', 'full private' if a.dest else 'public only')
