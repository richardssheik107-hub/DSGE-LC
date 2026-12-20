"""Local Chinese response sheets from the verified paired simulation only."""
import argparse
from pathlib import Path

import numpy as np

from . import operating_report as rep
from .record import digest, fingerprints, private_directory, read, require, rows, write_json

PANELS = [('spot','现货价格',3),('forward','期货价格',3),('c','新增采购承诺',3),
          ('risk','风险溢价',9),('q','实际产量',3),('active','开机规模',3),
          ('intensity','单线负荷',3),('j','新开工',6),('inv','可售库存',3),
          ('earmarked','卖方履约备货',6),('physical','厂内实物库存',3),('capacity','有效产能',3)]
COLORS = ['#ba581a','#00598f']


def series(e):
    v = rep.validate(read(rep.ir.OUT))
    require(v['passed'],'Only for a complete simulation')
    records = rows(e/'响应汇总/girf.csv',v['local_sha256']['girf.csv'])
    by = {}
    for r in records:
        if float(r['initial'])!=1.:
            continue
        key = (r['model'],r['target'],r['variable'])
        a = by.setdefault(key,[])
        require(int(r['h'])==len(a) and
                abs(float(r['plus'])-float(r['base'])-float(r['response']))<1.e-13,'Series')
        a.append(float(r['response']))
    require(all(len(v)==61 and np.isfinite(v).all() for v in by.values()),'Incomplete response')
    return by


def render(data,target,font,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    style = {'font.family':font,'axes.unicode_minus':False,'axes.spines.top':False,
             'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
             'figure.facecolor':'white','axes.facecolor':'white','axes.axisbelow':True}
    with plt.rc_context(style):
        title = '行业需求增强' if target=='demand' else '原料成本上升'
        fig,axes = plt.subplots(3,4,figsize=(17.4,10.4))
        fig.subplots_adjust(left=.058,right=.978,top=.818,bottom=.108,wspace=.282,hspace=.59)
        fig.text(.033,.938,title+'后的生产、库存与期现价格',fontsize=23,weight='bold',color='#112f4a')
        fig.text(.034,.894,'碳酸锂  /  合成参数下的配对实验     ·     各自稳态起点、共用冲击序列     ·     第 0 月为消息到达后的首次决策',
                 fontsize=13,color='#445b6d')
        legend = [Line2D([],[],color=COLORS[i],lw=2.8,ls=['--','-'][i],
                         label=t) for i,t in enumerate(['不设月内改排  O114','允许月内改排  R116'])]
        fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.985,.97),frameon=False,fontsize=14)
        for ax,(key,label,power) in zip(axes.flat,PANELS,strict=True):
            ax.set_title(label,loc='left',color='#122d46',fontsize=15,pad=10,weight='bold')
            ax.set_title(r'$\times 10^{-'+str(power)+'}$',loc='right',fontsize=12,color='#596e83',pad=10)
            ax.axhline(0,color='#9daebb',lw=.95)
            for j,name in enumerate(['O114','R116']):
                y = np.array(data[name,target,key])*(10.**power)
                ax.plot(np.arange(len(y)),y,color=COLORS[j],lw=[2.3,2.1][j],ls=['--','-'][j],
                        marker='o',markersize=4.8,markevery=[0],zorder=[4,3][j])
            ax.set_xticks([0,6,12,24,36,48,60])
            ax.set_xlim(-1.5,61)
            ax.margins(y=.09)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.3g}'))
            ax.tick_params(axis='both',length=0,labelsize=10.8,labelcolor='#466075',pad=4)
            ax.grid(True,axis='y',color='#e4eaf0',lw=.8)
        fig.text(.034,.033,'横轴为冲击后月数，纵轴为条件均值相对随机基准的水平差。风险溢价 = 下月预期现货价 − 当月期货价。均为模型单位。',
                 fontsize=12,color='#445b6d')
        # Keep the plotting bounds fixed. Avoid silently clipping titles on other systems.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for t in [*fig.texts,*fig.legends,*[t for a in axes.flat for t in a.get_yticklabels()]]:
            bounds = t.get_window_extent(renderer)
            require(bounds.x0>=0 and bounds.x1<=fig.bbox.width and bounds.y0>=0 and
                    bounds.y1<=fig.bbox.height,'Font overflow')
        fig.savefig(output,dpi=154)
        plt.close(fig)


def run(e,out,font):
    from matplotlib.font_manager import findfont
    private_directory(out)
    data = series(e)
    files = {}
    for t,title in [('demand','需求冲击'),('material','原料成本冲击')]:
        output = out/(title+'.png')
        render(data,t,font,output)
        files[output.name] = digest(output)
    write_json(out/'charts.json',dict(font=font,font_sha256=digest(Path(findfont(font,fallback_to_default=False))),
               sha256_lf=fingerprints([Path(__file__).resolve(),rep.ir.OUT]),pictures=files))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--font',default='Microsoft YaHei')
    run(**vars(cli.parse_args()))
