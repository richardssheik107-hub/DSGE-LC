"""Local-only figures and scores for the historical and synthetic comparisons."""
import argparse
from pathlib import Path
from openpyxl import Workbook
from .record import ROOT, read, require, rows
from .dispatch_book import sheet, GOLD, NAVY as HEX
from .dispatch_figures import TEAL, ORANGE, NAVY, GRAY, INK, BLUE, frame, note, PdfPages, plt, Line2D
from .nowcast_run import RECEIPT


def page(i,tag,title,text,source):
    f=plt.figure(figsize=(13.8,8.2))
    note(f,.055,.944,"碳酸锂期现价格形成机制研究     /     期货的增量信息",11,TEAL,True)
    note(f,.945,.944,tag,11,INK,True,"right")
    note(f,.055,.86,title,23,NAVY,True)
    note(f,.055,.79,text,12.8,INK)
    f.add_artist(Line2D([.055,.945],[.086,.086],color=GRAY,lw=1))
    note(f,.055,.047,source,10,INK)
    note(f,.945,.047,f"第四阶段    /    {i:02d}",10,TEAL,True,"right")
    return f


def summary(facts,obs):
    f=page(1,"01   全国月产量首报","加入期货后，平均误差只减少了 0.038 个百分点",
           "从 2023 年 12 月起，先用 12 个月训练，再逐月向前判断。比较 2024 年 12 月至 2025 年 8 月的 9 次产量首报环比。",
           "历史回看   /   每月第十个交易日，假定次日可见当日价格   /   评分汇总.csv、逐月判断.csv")
    p=facts["historical"]["primary"]
    note(f,.055,.696,"平均绝对误差（百分点，越低越好）",13,NAVY,True)
    ax=frame(f,[.188,.276,.355,.357])
    order=["mean","median","zero","plus","base","lag"]
    labels=["历史均值","历史中位数","环比为零","现货组加期现比","现货组","沿用上月环比"]
    values=[p[k+"_mae"] for k in order]
    bars=ax.barh(range(6),values,height=.58,color=[TEAL,GRAY,GRAY,BLUE,INK,GRAY])
    ax.set(yticks=range(6),yticklabels=labels,xlim=(0,13.7),ylim=(5.55,-.65))
    ax.bar_label(bars,fmt="%.3f",padding=4,color=NAVY,fontsize=10)
    ax.yaxis.grid(False)
    note(f,.58,.682,"两组在同一时间能看到什么？",14,BLUE,True)
    note(f,.58,.544,"现货组使用已公布的上月首报环比和当日名义\n现货价。另一组只额外加入下月合约收盘价与\n同日现货价的对数比。",12,INK)
    note(f,.58,.39,"哪一组更接近首报？",14,TEAL,True)
    note(f,.58,.26,"期货组有 5 个月误差更小，4 个月更大。两组\n都只判断对 3 次方向。只用历史均值判断对了\n6 次，平均误差也更小。",12,INK)
    note(f,.055,.131,"目标是当月首份存档公告的全国环比。未用后期修订值，未用相邻吨数反推首报。",11,INK)
    return f


def monthly(facts,obs):
    f=page(2,"02   逐月贡献","5 月与 7 月的两次变化，几乎相互抵消",
           "正值表示加入期现比以后，绝对误差减少。9 个月合计减少约 0.34 个百分点，去掉 2025 年 7 月后，平均误差反而增加。",
           "第十个交易日收盘，普通最小二乘，逐月扩展训练   /   逐月判断.csv、去除月份检验.csv")
    note(f,.055,.693,"各月绝对误差的减少量（百分点）",13,NAVY,True)
    ax=frame(f,[.094,.308,.81,.333])
    values=[float(x["gain"]) for x in obs]
    bars=ax.bar(range(len(obs)),values,width=.58,color=[TEAL if v>0 else ORANGE for v in values])
    ax.bar_label(bars,fmt="%+.2f",fontsize=11,padding=4,color=INK)
    ax.set(xticks=range(len(obs)),xticklabels=[r["month"].replace("-",".") for r in obs],
           ylim=(-1.95,2.17),yticks=[-1.5,-1,-.5,0,.5,1,1.5,2])
    ax.axhline(0,color=NAVY,lw=.8)
    note(f,.055,.208,"去掉一份公告",13,TEAL,True)
    note(f,.214,.208,"同时去掉当月目标和下月的滞后输入，重新训练。22 次检查中，只有 10 次仍有改善。",12,INK)
    note(f,.055,.134,"首报的精度",13,TEAL,True)
    note(f,.214,.134,"九次环比都按整数百分点刊载。固定预测值，目标上下各动 0.5 个百分点，平均改善可正可负。",12,INK)
    return f


def variations(facts,obs):
    f=page(3,"03   替代设定","16 组设定中，只有 2 组的平均误差下降",
           "固定 9 个检验月，比较两种报价日、收盘与结算、两种估计方法及是否计入月长。数字为现货组误差减去期货组误差。",
           "普通最小二乘与岭回归   /   正数代表改善，单位为百分点   /   评分汇总.csv、共同训练月份.csv")
    rows0=[s for s in facts["historical"]["summary"] if s["initial"]==12 and s["scope"]=="all"]
    for j,label in enumerate(["普通回归","普通回归 + 月长","岭回归","岭回归 + 月长"]):
        note(f,.357+j*.159,.68,label,12,NAVY,True,"center")
    for i,label in enumerate(["第十交易日 · 收盘","第十交易日 · 结算","距到期约 30 天 · 收盘","距到期约 30 天 · 结算"]):
        note(f,.057,.6-.084*i,label,12,NAVY,True)
        for j in range(4):
            s=rows0[4*i+j]
            v=s["gain"]
            x,y=.357+j*.159,.6-i*.084
            c=TEAL if v>0 else ORANGE
            f.add_artist(plt.Rectangle((x-.077,y-.039),.154,.077,color=c,alpha=.105+abs(v)*.15,
                                       transform=f.transFigure,lw=0))
            note(f,x,y,f"{v:+.3f}",13,c,True,"center")
    note(f,.055,.233,"对齐训练月份",13,TEAL,True)
    note(f,.206,.233,"2024 年 2 月缺少约 30 天的报价。两种日期规则都去掉该训练月后，四种报价的普通回归均未改善。",11.5,INK)
    note(f,.055,.155,"适用范围",13,TEAL,True)
    note(f,.206,.155,"各组重复使用同一批月份。结果只能说明本次判断首报的表现，无法据此认定期货缺乏价格发现作用。",11.5,INK)
    return f


def tabs(facts,t,obs):
    w=Workbook()
    w.remove(w.active)
    w.properties.creator="DSGE-LC"
    w.properties.title="期货增量信息与滚动评分"
    def add(name,desc,header,widths,data,color=HEX):
        sheet(w,name,desc,header,widths,data,color,1)
        w[name]["A1"]="期现信息   /   "+name
        w[name].row_dimensions[2].height=45
    p=facts["historical"]["primary"]
    add("主结果","2024.12 至 2025.08 共 9 个检验月。环比、平均绝对误差和均方根误差的单位均为百分点。预测按历史信息扩窗重算。",
        ["设定","平均绝对误差","均方根误差","方向正确月数","输入"],[24,19,19,19,47],
        [[label,p[k+"_mae"],p[k+"_rmse"],p[k+"_hits"],note] for k,label,note in [
            ("base","现货组","上月首报与当日现货对数"),("plus","加入期现比","现货组增加对数期现比"),
            ("mean","历史均值","已知首报环比的均值"),("median","历史中位数","已知首报环比的中位数"),
            ("lag","上月首报","沿用上月首报环比"),("zero","环比为零","每月按零变化")]])
    add("九个月逐期","正值表示期现比减少了误差。截止时点取报价后次日的日初，报价可见性有待逐日核实。",
        ["目标月","合约","报价日","截止日","训练数","首报","现货组","期货组","误差减少","历史均值","目标首次发布时间"],
        [13,13,15,15,11,12,13,13,14,14,24],[[r[k] for k in ("month","contract","day","cutoff")]+
        [int(r["n_train"])]+[float(r[k]) for k in ("actual","base","plus","gain","mean")]+[r["published"]] for r in obs])
    add("全设定评分","初始月数按日历。30 天规则缺 2024 年 2 月。月末未见组仅在评分时排除月末前已发布的月份。",
        ["日期规则","价格","回归","月长","初始月数","评分子集","月数","现货误差","期货误差","改善","现货对","期货对","历史均值误差"],
        [14,10,12,9,11,18,9,12,12,12,10,10,16],
        [["第十交易日" if x["quote"]=="10th" else "约30天","收盘" if x["price"]=="close" else "结算",
          "普通" if x["regression"]=="ols" else "岭","含" if x["controls"]=="calendar" else "无",x["initial"],
          {"all":"所有","month_end_unknown":"月末未见","both_quotes":"双规则均有报价"}[x["scope"]]]+
         [x[k] for k in ("n","base_mae","plus_mae","gain","base_hits","plus_hits","mean_mae")]
         for x in facts["historical"]["summary"]])
    add("敏感性","公告关联会同时去掉引用该期数据的次月。原始结果全部保留。",
        ["处理","去掉的月份","退出评分月份","保留月数","现货误差","期货误差","改善","改善月数"],
        [20,17,28,15,15,15,15,15],[[{"score":"仅评分","observation":"训练及评分","release":"公告关联"}[x["action"]],
        x["removed"],x["excluded"],int(x["n"])]+[float(x[k]) for k in ("base_mae","plus_mae","gain")]+[int(x["wins"])]
        for x in t["去除月份检验.csv"]],GOLD)
    syn=facts["synthetic"]["comparisons"]
    add("合成方向","合成月度系统，数值为百分数，改善和模拟标准误以百分点计。基准与增强组均可见当日现货代理，未把真实首报用作冲击。",
        ["误差设定","窗口","期现比增量","基准联合","增强联合","联合提高","需求提高","成本提高","模拟标准误"],
        [19,17,21,14,14,14,14,14,16],
        [[{"reference":"原误差","shared":"共用现货误差","matched_variance":"独立同边际方差"}[s["mode"]],
          {"all21":"21 个月","last9":"后 9 个月","days25_35":"25—35 天"}[s["window"]],
          "全部期现比" if s["comparison"]=="all_ratios" else "仅当期新增",
          100*s["baseline"]["joint"],100*s["enhanced"]["joint"]]+
         [100*s["gain"][k] for k in ("joint","demand","cost","se_joint")] for s in syn])
    return w


def synthetic(facts,obs):
    f=page(4,"04   合成冲击辨识","在模型中，期现比有助于同时判断需求和成本变化的方向",
           "给两组同样的现货信号和已公布的生产信息，再给第二组期现比。图中比较模型已知的两项创新方向是否同时判断正确。",
           "冻结局部政策与配对路径   /   按 21 个可比月份等权   /   合成方向逐月.csv、合成方向配对块.csv")
    block=facts["synthetic"]["comparisons"]
    views=[("reference","all21"),("reference","last9"),("shared","all21"),("matched_variance","all21")]
    selected=[next(x for x in block if x["mode"]==m and x["window"]==w and x["comparison"]=="all_ratios")
              for m,w in views]
    ax=frame(f,[.195,.294,.41,.38])
    for j,key in enumerate(["baseline","enhanced"]):
        values=[100*v[key]["joint"] for v in selected]
        bars=ax.barh([x+(-.17 if j==0 else .17) for x in range(4)],values,height=.302,
                     color=[INK,TEAL][j],label=["现货信息","再加期现比"][j])
        ax.bar_label(bars,fmt="%.2f",padding=3,color=INK,fontsize=10)
    ax.set(xlim=(0,47),ylim=(3.65,-.65),yticks=range(4),
           yticklabels=["原误差 · 21 个月","原误差 · 后 9 个月","共用现货误差","独立同边际方差"])
    ax.yaxis.grid(False)
    ax.xaxis.grid(True,color=GRAY,lw=.65)
    ax.set_xlabel("联合方向正确率（%）",fontsize=11,labelpad=10)
    ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.50,1.015),fontsize=10,frameon=False)
    note(f,.645,.655,"原误差设定",13,TEAL,True)
    note(f,.645,.56,"加入期现比，联合正确率从\n35.87% 升至 37.85%。",12,INK)
    note(f,.645,.426,"为什么与实际评分不同？",13,NAVY,True)
    note(f,.645,.297,"模型里知道冲击方向，实际资料只\n能核对产量首报。首报还受到产能、\n生产安排和统计口径影响。",12,INK)
    note(f,.055,.139,"合成结果依赖月内信号与误差设定。提高约 1.98 个百分点指模型内联合方向，不能当作真实预测准确率。",11,INK)
    return f


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    a=read(args.inputs/"audit.json")
    if RECEIPT.exists():
        require(a==read(RECEIPT),"Changed version")
    t={k:rows(args.inputs/k,h) for k,h in a["local_sha256"].items()}
    require({k:len(s) for k,s in t.items()}==a["row_counts"],"Incomplete data")
    selected=[s for s in t["逐月判断.csv"] if (s["quote"],s["price"],s["regression"],s["controls"])==
              ("10th","close","ols","basic") and int(s["i"])>=12]
    require(len(selected)==9 and not a["historical"]["robust_gain"],"Check annotations")
    require(not args.out.resolve().is_relative_to(ROOT),"Save locally")
    pdfname=args.out/"第四阶段_期货增量信息.pdf"
    bookname=args.out/"第四阶段_逐月评分.xlsx"
    require(not pdfname.exists() and not bookname.exists(),"Fresh output files")
    args.out.mkdir(exist_ok=True,parents=True)
    book=tabs(a,t,selected)
    with pdfname.open("xb") as stream, PdfPages(stream,metadata={"Title":"期货增量信息与首报核对"}) as pdf:
        for fn in (summary,monthly,variations,synthetic):
            fig=fn(a,selected)
            pdf.savefig(fig)
            plt.close(fig)
    with bookname.open("xb") as out:
        book.save(out)


if __name__=="__main__":
    main()
