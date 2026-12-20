"""Private monthly comparison of 65c market changes and the checked O114/R116 histories."""
import argparse
from pathlib import Path

import numpy as np

from . import market_band as band, route_calendar as calendar
from .record import (close, digest, fingerprints, finish, months, private_directory,
                     read, require, rows)


CHART = '碳酸锂月度价量变动与模型范围.png'
FONT = 'Microsoft YaHei'
NAMES = ('O114', 'R116')
UNITS = '100 × Δlog'
INK, MUTED, GRID = '#142F45', '#476073', '#DFE6EC'
LINE, SHADE, EDGE, HIT = '#1A567E', '#9AD8CA', '#278570', '#CC520D'


def market(base, e):
    """Use printed three-route tonnages and separately check the rounding intersections."""
    la = band.scales.ray.w.la
    src = la.inputs(base, e/'产能口径/正式核验')
    box, detail = la.ledger(src, 5, .5)
    dates = [r['month'] for r in src[0]]
    require(dates == months('2023-01', '2025-04') == [r['month'] for r in detail],
            'Expected 28 aligned monthly levels')
    x = np.array([[float(r[la.o.cap.ROUTES[k][0]]) for k in calendar.ROUTES] for r in src[0]])
    require(np.allclose(x.sum(1), [r['center'] for r in detail], atol=1.e-9, rtol=0.),
            'Printed levels, excluding recycling')
    p, q = src[-2], np.diff(np.log(x.sum(1)))
    require(np.max(abs(p-la.price_clocks(base, src)[0][0])) < 1.e-10, 'Mean real spot')
    sample = calendar.validate(read(calendar.OUT))['cases']['average']['full']
    close(np.corrcoef(p, q)[0, 1], sample['monthly']['now']['total'], 1.e-11)
    close(np.std(q, ddof=1), sample['monthly']['sd'], 1.e-11)
    actual = np.stack([p, q])
    low, high = band.market(box, p)
    require(actual.shape == (2, 27) and np.all(low <= actual) and np.all(actual <= high),
            'Printed series outside measurement intervals')
    return dates[1:], actual, low, high


def matches(actual, low, high, lower, upper):
    hits = (actual >= lower[:, None]) & (actual <= upper[:, None])
    possible = (high >= lower[:, None]) & (low <= upper[:, None])
    require(np.array_equal(hits, possible), 'Rounding changes coverage: revise the figure')
    return hits


def archive(e, actual, low, high):
    """Rebuild the published no-shift bands and verify every date against the local gaps."""
    verified = band.validate(read(band.OUT))
    reference = band.audit.validate(read(band.audit.OUT))
    gaps = rows(e/'高阶波动/shortfall.csv', verified['local_sha256']['shortfall.csv'])
    records, edges = {}, []
    for name in NAMES:
        info = verified['models'][name]
        history = band.ordinary(e, name)
        shocks, ledger = band.stress(e, name, reference)
        require(ledger == info['ledger'] and not ledger['failed'] and not ledger['stopped'],
                'Numerical exceptions in the stress archive')
        z = np.hstack([history, shocks])
        result, gap = band.coverage(z, low, high)
        # The original audit recomputed monthly means from daily quotes. The panel
        # means agree to roundoff, which can propagate into the two distance fields.
        old = info['quotes'][0]['expanded']
        require(z.shape == (2, 64200) and result.keys() == old.keys(), 'Published design')
        for key, value in result.items():
            equivalent = (np.allclose(value, old[key], atol=1.e-11, rtol=0.)
                          if key in ('worst', 'minimax') else value == old[key])
            require(equivalent, 'Published envelope mismatch: '+key)
        prev = [r for r in gaps if r['name'] == name and r['rule'] == '0' and r['scope'] == 'expanded']
        require([int(r['index']) for r in prev] == list(range(37, 64)), 'Monthly archive index')
        stored = np.array([[float(r[k]) for r in prev] for k in ['price', 'output']])
        require(np.allclose(gap, stored, atol=1.e-11, rtol=0.), 'Shortfall dates')
        a, b = z.min(axis=1), z.max(axis=1)
        hits = matches(actual, low, high, a, b)
        require(np.array_equal(hits, gap == 0) and hits.sum(1).tolist() == result['zero']
                and hits.all(axis=0).sum() == result['zero_joint'], 'Individual intersections')
        records[name] = dict(n=z.shape[1], lower=a.tolist(), upper=b.tolist(),
                             inside=result['zero'], both=result['zero_joint'])
        edges.append([a, b])
    lower = np.min([a for a, _ in edges], axis=0)
    upper = np.max([b for _, b in edges], axis=0)
    hits = matches(actual, low, high, lower, upper)
    require(hits.sum(1).tolist() == [3, 1] and not hits.all(axis=0).any(), 'Pooled coverage')
    return lower, upper, hits, records


def draw(dates, y, a, b, hits, target):
    """All values supplied to this renderer are 100 times log changes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.font_manager import findfont, FontProperties

    fonts = {weight: digest(Path(findfont(FontProperties(family=FONT, weight=weight),
                                           fallback_to_default=False)))
             for weight in ['normal', 'bold']}
    config = {'font.family': FONT, 'axes.unicode_minus': False, 'figure.facecolor': 'white',
              'axes.facecolor': 'white', 'axes.spines.top': False, 'axes.spines.bottom': False,
              'axes.spines.left': False, 'axes.spines.right': False, 'text.color': INK}
    with plt.rc_context(config):
        fig = plt.figure(figsize=(16, 10))
        try:
            fig.text(.046, .935, '碳酸锂价格与产量的月度变化', fontsize=26, weight='bold')
            fig.text(.046, .888, '2023 年 2 月至 2025 年 4 月，27 个月中没有一个月的价格和产量变化同时落入模型范围。',
                     fontsize=15, color=MUTED)
            fig.text(.046, .838, '统一纵轴    '+UNITS+'（本月与上月的对数差）', fontsize=12.2, color=MUTED)
            symbols = [
                Line2D([0], [0], color=LINE, lw=2.4, marker='o', ms=6, label='实际月度变动'),
                Patch(facecolor=SHADE, edgecolor=EDGE, lw=.7, label='两套政策合并范围'),
                Line2D([0], [0], color=HIT, marker='o', lw=0, ms=8, label='落入范围的月份')]
            fig.legend(handles=symbols, loc='center right', bbox_to_anchor=(.959, .846),
                       frameon=False, ncol=3, fontsize=12.2, handlelength=1.8,
                       handletextpad=.6, columnspacing=1.6, borderaxespad=0)
            fig.add_artist(Line2D([.046, .954], [.811, .811], lw=.85, color='#BBCBD5',
                                  transform=fig.transFigure))
            x = np.arange(len(dates))
            for i, (level, title) in enumerate(zip((.478, .158),
                    ('电池级碳酸锂月均现货价（经 CPI 平减）', '锂辉石、锂云母和盐湖合计月产量'), strict=True)):
                fig.text(.047, level+.29, title, fontsize=16.5, weight='bold')
                ax = fig.add_axes([.078, level, .682, .258])
                ax.set_ylim(-56, 37)
                ax.set_xlim(-.52, 26.52)
                ax.set_yticks(np.arange(-50, 31, 10))
                ax.tick_params(axis='both', labelsize=10.8, colors=MUTED, length=0, pad=7)
                ax.set_axisbelow(True)
                ax.grid(axis='y', color=GRID, lw=.7)
                ax.set_xticks([0, 2, 5, 8, 11, 14, 17, 20, 23, 26])
                ax.set_xticklabels([dates[j].replace('-', '.') for j in ax.get_xticks()])
                ax.tick_params(axis='x', labelbottom=i == 1)
                for j in (10.5, 22.5):
                    ax.axvline(j, color='#AFBFCB', lw=.75, ls=(0, (3, 4)), zorder=0)
                ax.axhspan(a[i], b[i], facecolor=SHADE, edgecolor=EDGE, lw=.7, zorder=1)
                ax.plot(x, y[i], color=LINE, lw=2.15, marker='o', markersize=5.1,
                        markeredgecolor='white', markeredgewidth=.65, zorder=3)
                ax.scatter(x[hits[i]], y[i, hits[i]], s=86, facecolor=HIT, edgecolor='white',
                           linewidth=1.4, zorder=5)
                for positive, j in [(True, int(y[i].argmax())), (False, int(y[i].argmin()))]:
                    # Put the two peak labels clear of the adjacent line and ticks.
                    period = dates[j].replace('-', '.')
                    ax.annotate(f'{period}   {y[i, j]:+.2f}', xy=(x[j], y[i, j]),
                                xytext=(10, 4) if positive else (10, -2),
                                textcoords='offset points', ha='left', va='center', color=INK,
                                fontsize=11.5, weight='bold',
                                bbox=dict(facecolor='white', edgecolor='none', pad=.65))
                left = .792
                fig.text(left, level+.212, '模型范围', color=MUTED, fontsize=12)
                fig.text(left, level+.168, f'{a[i]:+.2f}  至  {b[i]:+.2f}', color=INK,
                         fontsize=16, weight='bold')
                fig.text(left, level+.106, f'{hits[i].sum()} 个月落入范围',
                         color=HIT, fontsize=14.8, weight='bold')
                groups = {}
                for t in x[hits[i]]:
                    year, month = dates[t].split('-')
                    groups.setdefault(year, []).append(str(int(month))+' 月')
                for j, (year, months_in) in enumerate(groups.items()):
                    fig.text(left, level+.064-.033*j, year+' 年 '+'、'.join(months_in),
                             color=MUTED, fontsize=12.1)
            fig.add_artist(Line2D([.046, .954], [.102, .102], lw=.85, color='#BBCBD5',
                                  transform=fig.transFigure))
            fig.text(.046, .062, '阴影表示已检查路径的最小至最大变动，O114 和 R116 两套政策各有 64,200 次月度变动。范围未作平移，不代表概率区间。',
                     fontsize=12, color=MUTED)
            fig.text(.046, .026, '产量按三条路线的月产量加总，不含回收。价格和产量分别取上下限，极值可来自不同月份和不同路径。',
                     fontsize=12, color=MUTED)
            fig.savefig(target, dpi=170)
        finally:
            plt.close(fig)
    return fonts


def run(base, e, out):
    out = private_directory(out)
    dates, actual, low, high = market(base, e)
    lower, upper, hits, records = archive(e, actual, low, high)
    image = out/CHART
    font_hashes = draw(dates, 100*actual, 100*lower, 100*upper, hits, image)
    joined = [dict(month=d, spot=100*actual[0, i], output=100*actual[1, i],
                   output_low=100*low[1, i], output_high=100*high[1, i],
                   spot_inside=bool(hits[0, i]), output_inside=bool(hits[1, i]))
              for i, d in enumerate(dates)]
    audit = dict(image=CHART, image_sha256=digest(image), font=FONT, font_sha256=font_hashes,
                 sha256_lf=fingerprints([Path(__file__).resolve(), band.OUT, calendar.OUT]),
                 quote='mean CPI-deflated spot', routes=list(calendar.ROUTES), units=UNITS,
                 axis=['spot', 'output'], individual_log_changes=records,
                 pooled_lower=(100*lower).tolist(), pooled_upper=(100*upper).tolist(),
                 dates_inside=[[dates[j] for j in np.flatnonzero(mask)] for mask in hits],
                 joint=int(hits.all(0).sum()), rounding_changes_membership=False)
    return finish(out, audit, {'monthly.csv': joined})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'e', 'out'):
        cli.add_argument('--'+k, type=Path, required=True)
    args = cli.parse_args()
    report = run(args.base, args.e, args.out)
    print(report['image'], report['dates_inside'], report['joint'])
