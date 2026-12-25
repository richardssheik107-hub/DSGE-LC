"""Publication guard for overlapping observation windows. No change to any solution."""
from copy import deepcopy
from hashlib import sha256
import json
from .record import require


def seal(value):
    data = json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
    return sha256(data.encode('utf8')).hexdigest()


def blocked(panel):
    if 'private_panel' not in panel:
        return False
    require(set(panel)=={'n','private_panel'} and panel['n']==14 and
            len(bytes.fromhex(panel['private_panel']))==32,'Full-window private ledger')
    return True


def redact(name,raw):
    result = deepcopy(raw)
    if name in ('plant_scale','expansion_net','contract_effect'):
        if name=='contract_effect':
            cases = [c for r in result['cases'] for c in r['results']]
        else:
            cases = result['runs']
        for c in cases:
            panels = c['panels']
            if name=='plant_scale' and 'early' in panels:
                panels['early'].pop('simple',None)
            if 'full' in panels and not blocked(panels['full']):
                require('early' in panels,'Paired strict window')
                panels['full'] = dict(n=14,private_panel=seal(panels['full']))
    elif name in ('scale_decision','running_lines'):
        for c in result['cases']:
            w = c['scores' if name=='scale_decision' else 'panels']
            t = w['before_month']
            require(t['n']==3,'Short public calendar')
            w['before_month'] = dict(n=3,methods={k:dict(agree=v['agree'])
                                         for k,v in t['methods'].items()})
            if 'failed' in t:
                w['before_month']['failed'] = t['failed']
    elif name in ('dated_signals','arrival_market'):
        if name=='dated_signals':
            seq = [(case['scores']['none'],k,dict(initial=13,extension=9,clean=15)[k]) for case in result['cases'].values()
                   for k in ('initial','extension','clean')]
        else:
            seq = [(u['scores'],'none',u['n']) for case in result['cases']
                   for u in case['panels'].values() if u['n']!=22]
        for record,key,n in seq:
            s = record[key]
            record[key] = dict(n=n,coarse=round(s.get('joint',s.get('coarse')),2))
    elif name=='plan_clock':
        for row in result['comparisons']:
            if row['sample']!='all' and 'estimate' in row:
                row['rounded_total'] = round(row.pop('estimate')['total'],2)
                row.pop('leave_one')
    else:
        raise ValueError('Unknown disclosure rule')
    return result
