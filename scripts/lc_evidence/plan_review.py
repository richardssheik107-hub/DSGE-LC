"""One-page diagnostic for the production forecast. Reads verified aggregates only."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from . import schedule_inertia as sr
from .record import read, require, private_directory, close

NAVY,TEAL,RED,BLUE,GRAY = '#163854','#007d76','#bc4b2d','#34699a','#53697b'


def draw(out):
    v = sr.validate(read(sr.OUT))
    x = sr.pi.validate(read(sr.pi.OUT))
    m = x['market'][0]
    a = next(r for r in x['cases'] if r['tag']=='R26')['now']
    pairs = np.array([m,a['joint'],np.array(a['by_source'])[:,0]])
    runs = v['runs']
    require(len(runs)==28 and all('error' not in r for r in runs),'Unsolved local models')
    close(runs[14]['now']['total'],pairs[1,0])
    require(np.allclose(pairs[:,1:].sum(1),pairs[:,0]),'Bad accounting')
    folder = private_directory(out)
    with plt.rc_context({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'pdf.fonttype':42,'font.size':13,'text.color':NAVY,
                         'xtick.color':GRAY,'ytick.color':NAVY}):
        fig = plt.figure(figsize=(15,8.6),facecolor='white')
        def txt(x,y,t,s=14,c=NAVY,b=False,**kw):
            fig.text(x,y,t,fontsize=s,color=c,weight='bold' if b else 'normal',**kw)
        txt(.043,.936,'碳酸锂期现价格形成机制研究     /     生产决策',14,TEAL,True)
        txt(.96,.936,'2022 年 12 月至 2025 年 3 月    ·    28 次月度变化',13,GRAY,ha='right')
        txt(.043,.853,'市场上的价量同向，大部分已体现在排产预告里',27,NAVY,True)
        txt(.043,.794,'只保留需求创新时，模型的同期相关接近实测，但正向变化集中在计划以外。',16,GRAY)
        txt(.043,.699,'价量相关由哪两部分组成',17,NAVY,True)
        txt(.548,.699,'改排成本提高后，排产还能反映实际产量吗',17,NAVY,True)
        ax = fig.add_axes([.146,.268,.333,.334])
        for i,(c,tag) in enumerate([(TEAL,'排产项'),(BLUE,'实际减排产项')]):
            ax.barh(np.arange(3)+(i-.5)*.30,pairs[:,i+1],height=.23,color=c,label=tag,zorder=3)
            for j,w in enumerate(pairs[:,i+1]):
                ax.text(w+(.016 if w>=0 else -.016),j+(i-.5)*.30,f'{w:+.3f}',va='center',
                        ha='left' if w>=0 else 'right',color=c,fontsize=12,weight='bold')
        ax.legend(loc='lower left',bbox_to_anchor=(-.32,1.015),ncol=2,frameon=False,fontsize=12)
        ax.set_yticks(range(3),[k+'\n合计 '+f'{z:+.3f}' for k,z in zip(
            ['市场观察','备货方案','仅需求创新'],pairs[:,0],strict=True)])
        ax.invert_yaxis()
        ax.set_xlim(-.52,.68)
        ax.axvline(0,color='#7993a6',lw=1)
        ax.set_xticks([-.4,-.2,0,.2,.4,.6])
        ax.grid(axis='x',c='#dbe3e8',zorder=0)
        bx = fig.add_axes([.61,.268,.335,.365])
        for k in ([i for i in range(28) if i not in [14,16,18,20]]):
            r = runs[k]
            bx.scatter(r['tracking']['correlation'],r['now']['total'],s=37,c='#aabbc9',zorder=3)
        rr = [runs[i] for i in [14,16,18,20]]
        p = [r['tracking']['correlation'] for r in rr]
        q = [r['now']['total'] for r in rr]
        bx.plot(p,q,'o-',color=BLUE,lw=2,markersize=8,zorder=4)
        for lab,u,w,offset in zip(['原方案','0.25','1','4'],p,q,
                [(-16,14),(-5,12),(4,10),(6,8)],strict=True):
            bx.annotate(lab,(u,w),xytext=offset,textcoords='offset points',fontsize=12,color=BLUE,weight='bold')
        spot = v['observed']['correlation']
        bx.scatter(spot,m[0],s=115,marker='D',c=RED,zorder=4)
        bx.annotate(f'市场  ({spot:.3f}, {m[0]:.3f})',(spot,m[0]),xytext=(-12,-4),ha='right',
                    textcoords='offset points',fontsize=13,color=RED,weight='bold')
        bx.set(xlim=(.2,1.),ylim=(-.55,.55),xticks=np.arange(.2,1.1,.2),yticks=[-.4,-.2,0,.2,.4])
        bx.set_xlabel('排产与实际产量的相关系数',color=NAVY,labelpad=9)
        bx.set_ylabel('同期价量相关系数',color=NAVY,labelpad=5)
        bx.grid(color='#dbe3e8',lw=.8)
        bx.axhline(0,color='#7993a6',lw=1)
        for a in (ax,bx):
            a.tick_params(length=0,pad=7)
            for spine in a.spines.values():
                spine.set_visible(False)
        fig.add_artist(Line2D([.505,.505],[.193,.726],transform=fig.transFigure,color='#dbe3e8'))
        txt(.043,.158,'排产项与实际偏离项使用同一分母，两者相加得到同期相关。',12,GRAY)
        txt(.548,.158,'蓝线为备货方案的改排成本四档，灰点为其余 24 组。',12,GRAY)
        fig.add_artist(Line2D([.043,.954],[.124,.124],transform=fig.transFigure,color='#dbe3e8'))
        txt(.043,.081,'口径    实际现货月均价与全国产量均取对数变化。调查预告多在月内发布，模型计划在上月决定。',12,GRAY)
        txt(.043,.041,'来源    47b 排产与初报对照、47c 价量分解、47f 排产调整实验。模型为 R26 等候选的一阶比较，使用合成参数。',12,GRAY)
        for ext in ('pdf','png'):
            path = folder/('排产与实际产量对照.'+ext)
            with path.open('xb') as stream:
                fig.savefig(stream,format=ext,dpi=135)
        plt.close(fig)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    draw(cli.parse_args().out)
