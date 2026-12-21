"""Render the exploratory transfer and timing results from the paired tables."""
from statistics import mean
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
from .common import OUT, read, groups

BLUE, TEAL, GREY, WARM = "#0F4D92", "#137970", "#506076", "#AD462F"
INK = "#162C41"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                     "font.size":10,"pdf.fonttype":42,"svg.fonttype":"none","text.color":INK,
                     "axes.labelcolor":INK,"xtick.color":GREY,"ytick.color":GREY,
                     "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,
                     "axes.edgecolor":"#748798","legend.frameon":False})


def save(fig, stem):
    for ext in ("pdf","png","svg"):
        fig.savefig(OUT/f"{stem}.{ext}",dpi=300,facecolor="white")
    plt.close(fig)


def transfer():
    rows = [r for r in read(OUT/"budget_summary.csv") if r["stage"]=="auc"]
    models = {r["id"]:r["model"] for r in read(OUT/"comparisons.csv")}
    labels = {"O03":"New target","O04":"Duration","O08":"Combination","O10":"New donor"}
    settings = dict(zip(range(221,227),["Known","New · matched GO","New · default GO","Known",
                                        "New · public GO","New"]))
    settings.update({229:"All queries",230:"Subset",231:"All queries",232:"Subset"})
    fig = plt.figure(figsize=(11.2,8))
    ax = fig.add_axes([.478,.119,.36,.728])
    ax.set_xscale("log", base=2)
    ax.set_xlim(.1,12)
    ax.set_ylim(22.6,-.65)
    ax.set_yticks([])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([.125,.25,.5,1,2,4,8],["⅛","¼","½","1","2","4","8"])
    ax.grid(axis="x",color="#DBE3EB",lw=.7)
    ax.axvline(1,color=INK,lw=1,ls="--")
    ax.set_xlabel("Model AUC / reference AUC  (log scale)",labelpad=6)
    fig.text(.027,.951,"Transfer performance depends on the reference population",fontsize=16,weight="bold")
    fig.text(.028,.915,"Lower error–budget AUC is better. A ratio above 1 favors the reference.",color=GREY)
    keys = [( .028,"Source"),(.103,"Setting"),(.261,"Model"),(.366,"Groups"),(.431,"AUC"),
            (.848,"Affine AUC"),(.944,"Drop")]
    for xx,txt in keys:
        fig.text(xx,.859,txt,size=9,weight="bold")
    fig.legend([Line2D([],[],color=c,ls="",marker=s,markersize=6,markerfacecolor=f)
                for c,s,f in ((WARM,"o","white"),(BLUE,"D",BLUE))],
               ["Original reference","Affine control"],loc="lower center",bbox_to_anchor=(.65,.84),
               ncol=2,handletextpad=.3,fontsize=9)
    for i,r in enumerate(rows):
        if i and r["source"]!=rows[i-1]["source"]:
            ax.plot([-1.25,1.398],[i-.5]*2,transform=ax.get_yaxis_transform(),color="#C5D4E1",
                    lw=.7,clip_on=False,zorder=0)
        v,p,a = [float(r[k]) for k in ("score","published","affine")]
        gap = (1-a/v)*100
        ax.plot([v/p,v/a],[i,i],color="#98ABBC",lw=1.2,zorder=2)
        ax.scatter(v/p,i,marker="o",s=55,edgecolors=WARM,facecolors="white",lw=1.3,zorder=3)
        ax.scatter(v/a,i,marker="D",s=19,color=BLUE,zorder=4)
        y=.119+.728*(22.6-i)/23.25
        rowid=int(r["id"][1:])
        label=settings.get(rowid,labels.get(r["source"]))
        for xx,txt in [(.028,r["source"] if not i or rows[i-1]["source"]!=r["source"] else ""),
                       (.103,label),(.261,models[r["id"]]),(.385,r["n"]),(.458,f"{v:.3f}"),
                       (.909,f"{a:.3f}"),(.985,f"{gap:.2f}%")]:
            fig.text(xx,y,txt,ha="right" if xx>.4 else "left",va="center",fontsize=9,
                     weight="bold" if xx<.1 else "normal",
                     color=(WARM if gap<5 else BLUE) if xx>.93 else INK)
    fig.text(.028,.031,"Drop is the percentage decrease from model AUC to affine AUC. Rows share data within each source.",size=9,color=GREY)
    save(fig,"transfer")


def timing():
    folds = [r for r in read(OUT/"timing_folds.csv") if r["source"]=="S02"]
    subset = groups(folds,"policy")
    direct = groups(read(OUT/"direct_summary.csv"),"split","policy")
    keys = ["fixed","plan_vote","B01","B02","B03","B04","B05","B06","B07","B08","schedule"]
    labels = ["Fixed minute","Schedule → forecast","ARX","LGSSM","GRU","TCN","Transformer",
              "Latent ODE","Neural CDE","Latent SDE","Schedule → decision"]
    fig, axes = plt.subplots(1,2,figsize=(11,5.4),gridspec_kw={"width_ratios":[1.45,1]})
    fig.subplots_adjust(left=.17,bottom=.17,top=.78,right=.966,wspace=.36)
    fig.text(.028,.92,"One-image timing in the S02 replay",fontsize=16,weight="bold")
    fig.text(.028,.863,"Circles show held-out replicates. Each field has one decision per window. Only complete, clear peaks are scored.",color=GREY)
    a,b = axes
    a.set_title("a    Peak capture by policy",loc="left",pad=12,weight="bold",size=11)
    for i,k in enumerate(keys):
        rr = subset[k,]
        vals = np.array([float(r["hit"]) for r in rr])*100
        a.plot([min(vals),max(vals)],[i]*2,lw=.8,color="#8CA1B5")
        a.scatter(vals,[i]*len(vals),s=23,edgecolor="white",lw=.5,color="#9BADBF",zorder=3)
        color = TEAL if k=="schedule" else BLUE
        a.scatter(mean(vals),i,s=43,marker="D",color=color,zorder=4)
        a.text(85,i,f"{mean(vals):.1f}",ha="right",va="center",color=color,size=9,weight="bold")
    a.set_yticks(range(len(keys)),labels)
    a.invert_yaxis()
    a.tick_params(axis="y",length=0)
    a.set_xlim(0,86)
    a.set_xticks([0,20,40,60,80])
    a.set_xlabel("Peak capture (%)     ◆ mean",labelpad=8)
    a.grid(axis="x",color="#E1E8EF")
    b.set_title("b    Direct decision models",loc="left",pad=12,weight="bold",size=11)
    for i,(k,title) in enumerate([("schedule","Linear"),("mlp_schedule","MLP")]):
        for j,split in enumerate(["heldout_replicate","heldout_replicate_and_program"]):
            r = direct[split,k]
            vals = [mean(float(rr[f"fold_{f}"]) for rr in r)*100 for f in range(1,6)]
            x = i*3+j
            if j==0:
                start=vals
            else:
                for p,q in zip(start,vals):
                    b.plot([x-1,x],[p,q],lw=.8,color="#B1C0CC",zorder=1)
            color=TEAL if j==0 else BLUE
            b.scatter([x]*5,vals,color=color,s=26,edgecolor="white",lw=.5,zorder=3)
            b.plot([x-.27,x+.27],[mean(vals)]*2,lw=2.4,color=color,zorder=4)
            b.text(x,26,f"{mean(vals):.1f}",ha="center",weight="bold",color=color)
        b.text(i*3+.5,81,title,ha="center",va="top",weight="bold")
    b.set_ylim(20,83)
    b.set_xlim(-.6,4.6)
    b.set_ylabel("Peak capture (%)")
    b.set_xticks([0,1,3,4],["Rep.","Both","Rep.","Both"])
    b.set_xlabel("Exclusion during training",labelpad=8)
    b.grid(axis="y",color="#E1E8EF")
    fig.text(.028,.035,"Rep. excludes the test replicate. Both also excludes the test field’s full pulse program. MLP points average three seeds.",size=9,color=GREY)
    save(fig,"timing")


if __name__=="__main__":
    transfer()
    timing()
