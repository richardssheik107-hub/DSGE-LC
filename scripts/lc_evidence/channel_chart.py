"""A portable diagnostic figure from published summary moments, no licensed rows."""
import argparse
from pathlib import Path

import numpy as np

from . import conditional_channels as c, operating_markets as m
from .record import (digest, fingerprints, private_directory, read, require, write_json)

LABELS = ['参照安排','增加开机和建设调整','再允许月内改排']
INK = '#17334c'
BLUE = '#135c97'
WARM = '#ba5127'
GREY = '#586f81'


def graphic(out,font):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    private_directory(out)
    market = m.validate(read(m.OUT))
    channels = c.validate(read(c.OUT))
    require(all(r['complete'] for r in channels['results'].values()),'Incomplete branches')
    names = m.PLAN['cases']
    spec = {'font.family':font,'axes.unicode_minus':False,'axes.spines.top':False,
            'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
            'figure.facecolor':'white','axes.facecolor':'white'}
    with plt.rc_context(spec):
        fig = plt.figure(figsize=(14.4,9.8))
        fig.text(.047,.928,'碳酸锂价量关系为什么由负转正',fontsize=24,color=INK,weight='bold')
        fig.text(.047,.874,'相同的外部冲击序列，三种生产安排。横轴为同期价量相关或组成它的贡献，正值表示同向。',
                 fontsize=13.5,color=GREY)
        levels = [market['targets']['national']['now_Q'][0]]
        levels.extend(market['cases'][s]['windows']['national']['pooled']['now_Q'] for s in names)
        a = fig.add_axes([.257,.572,.678,.205])
        a.set_xlim(-.53,.59)
        a.set_ylim(-.6,3.6)
        a.axvline(0,c='#a9bac6',lw=1)
        for i,v in enumerate(levels):
            color = '#267967' if i==0 else BLUE if v>0 else WARM
            a.barh(3-i,v,height=.49,color=color)
            a.text(v+np.sign(v)*.014,3-i,f'{v:+.3f}',va='center',ha='left' if v>0 else 'right',
                   fontsize=14,color=color,weight='bold')
        a.set_yticks(range(4),['历史月均价格与产量',*LABELS][::-1],fontsize=13.5,color=INK)
        a.set_xticks([-.4,-.2,0.,.2,.4])
        a.tick_params(axis='x',length=0,labelsize=11,labelcolor=GREY)
        a.tick_params(axis='y',length=0,pad=16)
        fig.text(.047,.808,'一    全国窗口的实际与模拟相关',color=INK,weight='bold',fontsize=16)
        fig.text(.936,.808,'28 次月度变化    /    每组 32 条模拟路径',ha='right',color=GREY,fontsize=12.5)
        fig.text(.047,.468,'二    同一历史下，重新计算当月所有消息组合',color=INK,weight='bold',fontsize=16)
        fig.text(.936,.468,'每组 896 个历史时点    /    每点 16 个分支',ha='right',color=GREY,fontsize=12.5)
        columns = ['已有状态','需求消息','原料成本消息','建设等其余项','合计']
        centers = np.linspace(.301,.884,5)
        for x,txt in zip(centers,columns,strict=True):
            fig.text(x,.406,txt,color=GREY,fontsize=13.5,ha='center')
        for i,key in enumerate(names):
            y = .338-.081*i
            z = channels['results'][key]['decomposition']['current']['output']
            vals = [z['history'],z['demand'],z['material'],
                    sum(z[s] for s in ['investment','collateral','interaction']),z['total']]
            require(abs(sum(vals[:-1])-vals[-1])<1.e-11,'Accounting')
            fig.text(.047,y,LABELS[i],color=INK,fontsize=13.5,va='center')
            for j,(x,v) in enumerate(zip(centers,vals,strict=True)):
                color = BLUE if v>=0 else WARM
                fig.add_artist(plt.Rectangle((x-.069,y-.033),.138,.066,
                               facecolor=color,alpha=.035+.38*abs(v),edgecolor='none',
                               transform=fig.transFigure))
                label = f'{v:+.3f}' if abs(v)>=.0005 else '≈ 0'
                fig.text(x,y,label,ha='center',va='center',color=INK if j==4 else color,
                         fontsize=15,weight='bold' if j==4 else 'normal')
        fig.text(.047,.073,'上图每月使用一次抽取的创新，下表对当月所有分支等权积分，因此两处合计略有不同。',fontsize=12.5,color=GREY)
        fig.text(.047,.032,'数据口径   /   2022 年 12 月至 2025 年 3 月的实际变化及同窗模拟。合成参数下的局部机制对照。',fontsize=12.5,color=GREY)
        file = out/'价量机制对照.png'
        fig.savefig(file,dpi=154)
        plt.close(fig)
    write_json(out/'figure.json',dict(font=font,font_sha256=digest(Path(findfont(font,fallback_to_default=False))),
               sha256_lf=fingerprints([Path(__file__).resolve(),c.OUT,m.OUT]),image=digest(file)))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--font',default='Microsoft YaHei')
    a = cli.parse_args()
    graphic(a.out,a.font)
