"""Compare two published charts to the later same-publisher table. No splicing."""
from pathlib import Path
import hashlib
import re

import numpy as np

from .record import HERE, digest, months, read, require

SCOPE = HERE / 'early_check_scope.json'
CATALOG = HERE / 'early_check_sources.json'
PLAN, SOURCES = read(SCOPE), read(CATALOG)
FILES = [Path(__file__).resolve(), SCOPE, CATALOG]
COLUMNS = ['brine', 'mica', 'spodumene', 'remainder']


def compact(t):
    return re.sub(r'\s+', '', t)


def originals(raw):
    from bs4 import BeautifulSoup
    from pypdf import PdfReader
    require(SOURCES.keys() == PLAN['urls'].keys(), 'Source catalogue')
    html = {
        'smm21':['49%以锂辉石', '25%以锂云母', '26%以盐湖卤水', '部分回收提锂较去年有所增量'],
        'smm22':['中国碳酸锂产量约18,844吨，环比减少8%'],
        'smm23':['221845吨、350197吨和460095吨'],
        'smm23y':['2023年中国碳酸锂产量约46万吨'],
        'smm24':['占比约48%，同比增加116%', '同比增加17%', '同比增加37%', '同比下滑19%，仅占比10%']
    }
    pdf = {}
    for key, source in SOURCES.items():
        meta = read(raw / (key+'.json'))
        suffix = '.html' if key in html else '.pdf'
        f = raw / (key+suffix)
        require(meta['url'] == meta['final'] == PLAN['urls'][key] and meta['status'] == 200
                and meta['file'] == f.name and meta['sha256'] == digest(f) == source['sha256'],
                'Source changed, preserve the new snapshot separately: '+key)
        if key in html:
            parsed = BeautifulSoup(f.read_text(encoding='utf8'), 'html.parser')
            t = compact(parsed.get_text())
            require(source['title'] in parsed.title.get_text() and '来源：SMM'+source['date'] in t
                    and all(v in t for v in html[key]), 'Article text '+key)
        else:
            doc = PdfReader(f)
            front = compact(doc.pages[0].extract_text())
            require(compact(source['title']) in front, 'PDF title '+key)
            pdf[key] = doc
    filing = pdf['filing'].pages[8]
    require('SMM、宏源期货研究所，《碳酸锂专题三：锂盐供需格局》' in compact(filing.extract_text())
            and filing.images[0].image.size == (752,452), 'Pie source')
    # Percentages are a visual transcription of this fixed image, not inferred from the spreadsheet.
    p = pdf['macro'].pages[4]
    require('图表6：碳酸锂分原料产量（吨）' in compact(p.extract_text()), 'Raster chart')
    names = ['锂辉石', '锂云母', '盐湖', '回收量']
    t = compact(pdf['cf'].pages[10].extract_text())
    require(all('SMM碳酸锂月度分原料产量:'+k+'实物吨' in t for k in names) and
            all('2023年'+str(i)+'月' in t for i in range(2,9)), 'Vector chart')
    return p


def runs(locations):
    return np.split(locations, np.flatnonzero(np.diff(locations) != 1)+1)


def best_stack(patches, palette):
    """Find the least-squares fit of one nonempty band per color, in legend order."""
    n, k = len(patches), len(palette)
    require(n >= k > 1, 'More colors than rows')
    cost = np.sum((patches[:,None,:] - palette)**2, axis=2)
    prefix = np.vstack([np.zeros(k), cost.cumsum(axis=0)])
    prev = np.full((k,n+1),-1,dtype=int)
    value = np.full(n+1,np.inf)
    value[0] = 0.
    for j in range(k):
        trial = value - prefix[:,j]
        minimum = np.minimum.accumulate(trial)
        # Back pointers to the last minimizer through each possible row.
        start = np.maximum.accumulate(np.where(trial == minimum,np.arange(n+1),0))
        prev[j,1:] = start[:-1]
        value = np.r_[np.inf, prefix[1:,j]+minimum[:-1]]
    cuts = [n]
    for j in range(k-1,-1,-1):
        cuts.append(prev[j,cuts[-1]])
    require(cuts[-1] == 0 and min(np.diff(cuts[::-1])) > 0, 'Color fit')
    return np.array(cuts[-2:0:-1])


def raster(page, grades=False, offset=None):
    """Source JPEG. Cumulative borders at the midpoint between adjacent pixel rows."""
    name, expected, bottom, n, step, ntick = (
        ('IM154.jpg','9c3f058a28ca1b9c013aa7a5e949a70ad1d139d00cd5a58777c4254b9ced3383',
         140.5,30,13,6) if grades else
        ('IM155.jpg','7b54206f183c33a9c70975550377c72bf715610d9a1e13cd5096d2c7ff26ac9f',
         179.5,18,22,11))
    jpg = next(image for image in page.images if image.name == name)
    require(hashlib.sha256(jpg.data).hexdigest() == expected, 'Chart image digest')
    im = np.asarray(jpg.image.convert('RGB'), dtype=float)
    line = im[:int(bottom)+2,70]
    ticks = runs(np.flatnonzero((line[:,0]<150) & (line[:,1]<150) & (line[:,2]>90)))
    require(len(ticks) == ntick and ticks[0].mean() == 22.5 and ticks[-1].mean() == bottom,
            'Chart ticks')
    row = im[130 if grades else 173]
    bars = runs(np.flatnonzero((row[:,0] < 80) & (row[:,1] < 90) & (row[:,2] > 100)))
    centers = [round(k.mean()) for k in bars if len(k) > 5]
    require(len(centers) == n and np.max(abs(np.diff(centers)-step)) <= 2, 'Bar centers')
    palette = np.array([[255,255,255], [248,214,214], [100,215,250], [228,95,94], [6,49,148]])
    if grades:
        palette = palette[[0,3,4]]
        centers = centers[12:]  # Chart 5 starts Feb 2021, one year before chart 6.
    values = []
    for x in centers[:-1]:
        patches = (im[:int(bottom),x-2:x+3,:].mean(axis=1) if offset is None else
                   im[:int(bottom),x+offset,:])
        # JPEG blending may classify a transition pixel as a third color. Minimize
        # the squared RGB error over ordered adjacent color changes instead.
        borders = best_stack(patches,palette)
        require(np.min(np.diff(np.r_[0,borders,len(patches)])) >= 2, 'Color order')
        tops = (borders-0.5)[::-1]
        values.append(np.diff(bottom-np.r_[bottom,tops]))
    return months('2022-02','2023-06'), np.array(values), (bottom-22.5)/50000.


def image_check(page, national):
    """Two plots, same publication and units but different pixel scales."""
    checks = []
    for offset in (None,-2,0,2):
        dates, g, sg = raster(page, True, offset)
        days, v, sv = raster(page, False, offset)
        require(dates == days, 'Common chart calendar')
        gsum = g.sum(axis=1)/sg
        ref = np.array([national[d] for d in dates])
        def counts(diff):
            return [int((abs(diff) <= lim).sum()) for lim in (1,2,4)]
        checks.append(dict(offset=offset, mica_spodumene=counts(v[:,1]-v[:,2]),
                           grades_book=counts((gsum-ref)*sg),
                           same_page=counts((gsum-v.sum(axis=1)/sv)/(1/sg+1/sv))))
    return checks


def vector(raw):
    """Use original PDF rectangles on the 0--16000 axis, page 11 (printed 8)."""
    import pdfplumber
    with pdfplumber.open(raw/'cf.pdf') as pdf:
        p = pdf.pages[10]
        bars = sorted([r for r in p.rects if 320 < r['x0'] < 540 and 4 < r['width'] < 5
                       and 322 < r['bottom'] < 323], key=lambda r:r['x0'])
        grid = sorted(l['top'] for l in p.lines if 316 < l['x0'] < 317 and
                      225 < l['width'] < 227 and 232 < l['top'] < 323)
        require(len(bars) == 28 and len(grid) == 9 and
                all(abs(r['bottom'] - grid[-1]) < .01 for r in bars), 'Vector geometry')
        colors = [r['non_stroking_color'] for r in bars]
        require(len(set(colors)) == 4 and colors == 7*colors[:4], 'Series order')
        # Left-to-right gray spodumene, red mica, orange brine, dark red recovery.
        heights = np.array([r['height'] for r in bars]).reshape(7,4)
        return months('2023-02','2023-07'), heights[:6,[2,1,0,3]], (grid[-1]-grid[0])/16000.


def compare(dataset, totals, dates, bars, scale, cutoffs, tag):
    """Count discrepancies in graphical units. Never call a graphical match an exact observation."""
    require(bars.shape == (len(dates),4) and np.min(bars) > 0 and scale > 0, 'Chart shape')
    ref = np.array([dataset[t] for t in dates])
    delta = bars - ref*scale
    delta = np.column_stack([delta, bars.sum(axis=1) - scale*np.array([totals[t] for t in dates])])
    names = COLUMNS+['total']
    rows = [dict(source=tag,month=d,column=k,observed=ref[i,j] if j<4 else totals[d],
                 chart=(bars[i,j] if j<4 else bars[i].sum())/scale,display_difference=delta[i,j])
            for i,d in enumerate(dates) for j,k in enumerate(names)]
    counts = [[int(k) for k in (abs(delta)<=lim).sum(axis=0)] for lim in cutoffs]
    return dict(n=len(dates),columns=names,cutoffs=cutoffs,counts=counts,
                units_per_tonne=float(scale)), rows


def archive(raw, months_, x):
    chart = originals(raw)
    parts = np.column_stack([x[:,2:5], x[:,5]-x[:,2:5].sum(axis=1)])
    data = dict(zip(months_,parts,strict=True))
    national = dict(zip(months_,x[:,5],strict=True))
    years = {y:parts[[d.startswith(str(y)) for d in months_]].sum(axis=0) for y in range(2021,2025)}
    share = {k:v/v.sum()*100 for k,v in years.items()}
    growth = 100*(years[2024]/years[2023]-1)
    annual = dict(
        # Report the counts only. 2021 is a December preview, the 2022 pie is rounded.
        mix_2021=int(sum(abs(share[2021][:3]-[26,25,49])<=.5)),
        mix_2022=int(sum(abs(share[2022]-[20,29,37,14])<=.5)),
        total_2021_23=sum(int(years[y].sum()==v) for y,v in zip((2021,2022,2023),
                                                           (221845,350197,460095),strict=True)),
        total_2023_approx=bool(abs(years[2023].sum()-460000)<=5000),
        mix_2024=int(sum(abs(share[2024][[2,3]]-[48,10])<=.5)),
        growth_2024=int(sum(abs(growth-[37,17,116,-19])<=.5)),
        jan_2022_equal=bool(national['2022-01']==18844),
        jan_2022_mom=bool(abs(100*(national['2022-01']/national['2021-12']-1)+8)<=.5))
    d1,v1,s1 = raster(chart)
    d2,v2,s2 = vector(raw)
    scan, first = compare(data,national,d1,v1,s1,[1,2,4],'Hongyuan_pixels')
    draw, second = compare(data,national,d2,v2,s2,[.25,.5,1.],'Founder_points')
    # Internal consistency of the two graphics for the five months in common.
    require(d1[-5:] == d2[:5], 'Common chart months')
    both = abs(v1[-5:]/s1-v2[:5]/s2)
    checks = [[int(t) for t in (both <= px/s1 + pt/s2).sum(axis=0)]
              for px,pt in zip(scan['cutoffs'],draw['cutoffs'],strict=True)]
    return dict(annual=annual,raster=scan,vector=draw,overlap=checks,
                profiles=image_check(chart,national)), first+second
