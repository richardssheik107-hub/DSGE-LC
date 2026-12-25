"""Separate East Asia supplementary check. No chart values enter an observed volume panel."""
from datetime import date

from .record import digest, months, require
from .production_followup import pages

COLORS = [(1.,0.,0.),(1.,.753,0.),(0.,.69,.941),(.749,.749,.749)]
KEYS = ('sc','mica','salt','recycle','total')


def geometry(file, info):
    import pdfplumber
    d = date.fromisoformat(info['issue'])
    require(digest(file)==info['sha256'] and d.strftime('%Y年%m月%d日') in
            ''.join(pages(file)[0].split()),'Dated East Asia file')
    with pdfplumber.open(file, pages=[10]) as pdf:
        page = pdf.pages[0]
        labels = [w['text'] for w in page.extract_words() if w['x0']>450 and 300<w['top']<430]
        require(labels==['数据源：SMM','中国碳酸锂月度产量-分来源（吨）','150,000','锂辉石',
                         '锂云母','盐湖','回收量','100,000','50,000','0'], 'Legend and units')
        marks = sorted((a['x0'],a['non_stroking_color']) for a in page.rects
                       if 520<a['x0']<690 and 330<a['top']<342 and 5<a['width']<7)
        require([item[1] for item in marks]==COLORS,'Stack order')
        dates = months('2024-01',info.get('end',info.get('month_end')))
        names = ''.join(c['text'] for c in page.chars if c['x0']>475 and 430<c['top']<465)
        require(names==''.join(dates[::2]), 'Visible alternating month labels')
        ticks = [a for a in page.rects if a['x0']>500 and a['top']>313 and 200<a['width']<215]
        axis = sorted((a['top']+a['bottom'])/2 for a in ticks)
        require(len(axis)==4,'Axis')
        span = axis[-1]-axis[0]
        require(all(abs(y-axis[0]-j*span/3)<.002 for j,y in enumerate(axis)), 'Even scale')
        left, width = ticks[0]['x0'], ticks[0]['width']
        # Ignore chart objects outside the visible frame and the legend.
        layers = []
        for color in COLORS:
            bars = sorted([a for a in page.rects if left<a['x0']<left+width and
                           a['top']>342 and 2<a['width']<3 and a['non_stroking_color']==color],
                          key=lambda a:a['x0'])
            require(len(bars)==len(dates) and all(abs((b['x0']+b['x1'])/2-left-
                    (j+.5)*width/len(dates))<.003 for j,b in enumerate(bars)), 'Centered bars')
            layers.append(bars)
        result = {}
        for j,t in enumerate(dates):
            bars = [layer[j] for layer in layers]
            require(abs(bars[0]['bottom']-axis[-1])<.003 and all(
                    abs(a['top']-b['bottom'])<.003 for a,b in zip(bars,bars[1:])), 'Stack adjacency')
            result[t] = ([x['height'] for x in bars]+[bars[0]['bottom']-bars[-1]['top']],span)
        return result


def intervals(row, delta):
    h, span = row
    e = 2*delta
    require(span>e and min(h)>e and max(h)<=span,'Plot intervals')
    return [(150000*(x-e)/(span+e), 150000*(x+e)/(span-e)) for x in h]


def shares(q):
    """Outer share bounds after coordinate uncertainty. Only primary routes enter."""
    low,high = zip(*q[:3])
    return [(x/(x+sum(high)-y), y/(y+sum(low)-x)) for x,y in zip(low,high)]


def score(share_bounds,w):
    # With three exhaustive shares, TV equals the largest absolute signed deviation.
    v = [(x-c,y-c) for (x,y),c in zip(share_bounds,w,strict=True)]
    return (max(max(0,x,-y) for x,y in v),max(max(-x,y) for x,y in v))


def check(data, targets, margins, historical, hc, weights):
    results, detail = {}, []
    for key,series in data.items():
        results[key] = {}
        for delta in margins:
            items = {}
            stats = dict(history_fields=0, history_misses=[], hc_fields=0, hc_misses_by_month={},
                         summed_hc_miss=[], score={}, share_floor=1., share_ceiling=0.)
            for t,row in series.items():
                q = intervals(row,delta)
                items[t] = q
                line = dict(report=key,month=t,pt=delta)
                for j,(name,(lo,hi)) in enumerate(zip(KEYS,q,strict=True)):
                    line[name+'_lo'],line[name+'_hi'] = lo,hi
                    if t in historical and name in historical[t]:
                        x = historical[t][name]
                        stats['history_fields'] += 1
                        if not lo-.5<=x<=hi+.5:
                            stats['history_misses'].append([t,name])
                if t in hc:
                    stats['hc_fields'] += 4
                    stats['hc_misses_by_month'][t] = sum(
                        not lo-.5<=x<=hi+.5 for x,(lo,hi) in zip(hc[t],q[:4],strict=True))
                    if not q[-1][0]-2<=sum(hc[t])<=q[-1][1]+2:
                        stats['summed_hc_miss'].append(t)
                detail.append(line)
            subset = [shares(items[t]) for t in targets if t in items]
            stats['share_floor'] = min(x[0][0] for x in subset)
            stats['share_ceiling'] = max(x[0][1] for x in subset)
            stats['target_months'] = len(subset)
            for label,w in weights.items():
                tv = [score(s,w) for s in subset]
                stats['score'][label] = [sum(a)/len(a) for a in zip(*tv)]
            results[key][str(delta)] = stats
    return detail, results
