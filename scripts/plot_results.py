"""Create reproducible, publication-ready visual summaries from saved experiment tables."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(results):
    path=Path(results)
    meta=json.loads((path/"metadata.json").read_text())
    grid=pd.read_csv(path/"grid.csv"); st=pd.read_csv(path/"stability_summary.csv")
    sim=pd.read_csv(path/"simulation.csv"); sens=pd.read_csv(path/"sensitivity.csv")
    external=pd.read_csv(path/"external.csv"); profiles=pd.read_csv(path/"profiles.csv")
    colors={"kmeans":"#126A70","gmm_diag":"#B46A3E","gmm_full":"#6A75A0"}
    names={"kmeans":"K-means","gmm_diag":"GMM · diagonal","gmm_full":"GMM · full"}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":"#263746","text.color":"#263746",
                         "xtick.color":"#516171","ytick.color":"#516171","svg.fonttype":"none"})
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    fig.suptitle("Stable partitions are not necessarily natural customer segments",fontsize=17,fontweight="bold")
    ax=axs[0,0]
    for method,g in grid.groupby("method",sort=False):
        ax.plot(g.k,g.silhouette,marker="o",label=names[method],color=colors[method])
    ax.set(title="A  ·  Held-out internal separation",xlabel="Number of clusters",ylabel="Silhouette",xticks=range(2,7),ylim=(0,.5))
    ax.legend(frameon=False,fontsize=9)
    ax=axs[0,1]
    for method,g in st[st.kind=="subsample"].groupby("method",sort=False):
        ax.plot(g.k,g["median"],marker="o",color=colors[method],label=names[method])
        ax.fill_between(g.k,g.q10,g.q90,color=colors[method],alpha=.13)
    ax.set(title="B  ·  Refit stability (middle 80% of pairwise ARIs)",xlabel="Number of clusters",ylabel="Adjusted Rand index",xticks=range(2,7),ylim=(0,1.05))
    ax=axs[1,0]
    order=["gaussian_null","separated_control"]
    data=[sim.loc[sim.kind==k,"silhouette"] for k in order]
    bp=ax.boxplot(data,tick_labels=["Unimodal Gaussian","Separated control"],patch_artist=True,showfliers=True)
    for patch,c in zip(bp["boxes"],["#A8BAC4","#8FC9C3"]):patch.set_facecolor(c)
    actual=grid.loc[(grid.method==meta["reference_method"])&(grid.k==meta["reference_k"]),"silhouette"].iloc[0]
    ax.axhline(actual,color="#B46A3E",linestyle="--",label=f"Retail reference: {actual:.3f}")
    ax.set(title="C  ·  Controlled simulation benchmark",ylabel="Selected model held-out silhouette",ylim=(0,1))
    ax.legend(frameon=False,loc="upper left",fontsize=9)
    ax=axs[1,1]
    g=sens[sens.method==meta["reference_method"]].set_index("variant").drop("baseline")
    labels={"raw_standard":"Raw, standardized","log_robust":"Log + robust scale","winsorized":"Log + winsorize","rfm":"RFM only","pca2":"Two principal components","basket":"Basket instead of spend"}
    ax.barh([labels[v] for v in g.index],g.ari_reference,color=["#B46A3E" if x<.5 else "#126A70" for x in g.ari_reference])
    ax.invert_yaxis();ax.set(title="D  ·  Preprocessing sensitivity",xlabel="ARI vs. reference partition",xlim=(0,1.05))
    for ax in axs.flat:ax.grid(axis="y" if ax!=axs[1,1] else "x",alpha=.15);ax.set_axisbelow(True)
    fig.savefig(path/"research_summary.svg"); fig.savefig(path/"research_summary.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    fig.suptitle("Segments describe purchasing behavior; continuous features predict better",fontsize=15,fontweight="bold")
    p=profiles[profiles.cohort.isin(["2010_holdout","2011_not_in_2010_baseline"])]
    x=np.arange(2);w=.35
    for label in sorted(p.label.unique()):
        g=p[p.label==label].set_index("cohort").loc[["2010_holdout","2011_not_in_2010_baseline"]]
        axs[0].bar(x+(label-.5)*w,g.repeat_rate,width=w,label=f"Segment {label}",color=["#A8BAC4","#126A70"][label])
    axs[0].set(title="Observed future repeat rates",xticks=x,xticklabels=["2010 holdout","2011 non-overlap"],ylabel="Repeat purchase share",ylim=(0,1))
    axs[0].legend(frameon=False)
    g=external[external.cohort.isin(["2010_holdout","2011_not_in_2010_baseline"])]
    for idx,(key,c) in enumerate(zip(["constant","segments","continuous","combined"],["#B9C6CC","#B46A3E","#126A70","#6A75A0"])):
        v=g[g.model==key].set_index("cohort").loc[["2010_holdout","2011_not_in_2010_baseline"]]
        axs[1].bar(x+(idx-1.5)*.19,v.brier,width=.19,label=key.capitalize(),color=c)
    axs[1].set(title="Repeat-purchase prediction (lower is better)",xticks=x,xticklabels=["2010 holdout","2011 non-overlap"],ylabel="Brier score",ylim=(0,.31))
    axs[1].legend(frameon=False,ncol=2,fontsize=8)
    for ax in axs:ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    fig.savefig(path/"external_validation.svg");fig.savefig(path/"external_validation.png",dpi=150);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--results",default="results");plot(p.parse_args().results)
