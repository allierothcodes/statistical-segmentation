"""Prespecified experiments: development grid, held-out stability, null and temporal checks."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, brier_score_loss, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
from .data import prepare, FEATURES
from .models import fit, transform, estimator, METHODS, VARIANTS

SEED = 42
KS = range(2,7)

def metrics(x, labels):
    n = len(np.unique(labels))
    if n < 2 or n >= len(labels):
        return {"silhouette":np.nan,"db":np.nan,"ch":np.nan,"min_share":1.0}
    return {"silhouette":silhouette_score(x,labels), "db":davies_bouldin_score(x,labels),
            "ch":calinski_harabasz_score(x,labels), "min_share":np.unique(labels,return_counts=True)[1].min()/len(labels)}

def pairwise_agreement(labels):
    return [adjusted_rand_score(a,b) for a,b in itertools.combinations(labels,2)]

def run(a,b,out,reps=20):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    train, test = train_test_split(a,test_size=.25,random_state=SEED)
    train=train.sort_index(); test=test.sort_index()
    rng=np.random.default_rng(SEED)
    grid=[]; stability=[]; predictions={}
    # All models are compared on the same untouched customers.
    for method,k in itertools.product(METHODS,KS):
        p,m=fit(train,method,k)
        xtr=transform(p,train,"baseline"); x=transform(p,test,"baseline")
        lab=m.predict(x); predictions[method,k]=lab
        row={"method":method,"k":k,"train_silhouette":metrics(xtr,m.predict(xtr))["silhouette"],
             **metrics(x,lab),"bic_train":m.bic(xtr) if method.startswith("gmm") else np.nan,
             "converged":getattr(m,"converged_",True)}
        grid.append(row)
        init=[]; sub=[]
        for i in range(reps):
            p0,m0=fit(train,method,k,seed=1000+i)
            init.append(m0.predict(transform(p0,test,"baseline")))
            sample=train.iloc[rng.choice(len(train),size=int(.8*len(train)),replace=False)]
            ps,ms=fit(sample,method,k,seed=2000+i)
            sub.append(ms.predict(transform(ps,test,"baseline")))
        for kind,ls in [("initialization",init),("subsample",sub)]:
            for i, value in enumerate(pairwise_agreement(ls)):
                stability.append(dict(method=method,k=k,kind=kind,pair=i,ari=value))
    grid=pd.DataFrame(grid); st=pd.DataFrame(stability)
    grid.to_csv(out/"grid.csv",index=False); st.to_csv(out/"stability.csv",index=False)
    agg=st.groupby(["method","k","kind"]).ari.agg(median="median",q10=lambda x:x.quantile(.1),q90=lambda x:x.quantile(.9)).reset_index()
    agg.to_csv(out/"stability_summary.csv",index=False)
    # Reference chosen without using holdout or future outcomes; exploratory, not a claim of optimality.
    eligible=grid[grid.converged & grid.train_silhouette.notna()]
    ref=eligible.sort_values(["train_silhouette","method","k"],ascending=[False,True,True]).iloc[0]
    method,k=str(ref.method),int(ref.k)
    p,m=fit(train,method,k); xtr=transform(p,train,"baseline"); xt=transform(p,test,"baseline")
    labels=m.predict(xt)
    sensitivity=[]
    for meth,var in itertools.product(METHODS,VARIANTS):
        q,z=fit(train,meth,k,var)
        v=transform(q,test,var); lab=z.predict(v)
        sensitivity.append({"method":meth,"variant":var,"k":k,"ari_reference":adjusted_rand_score(labels,lab),
                            **metrics(v,lab)})
    pd.DataFrame(sensitivity).to_csv(out/"sensitivity.csv",index=False)
    agreement=[]
    for kk in KS:
        for u,v in itertools.combinations(METHODS,2):
            agreement.append(dict(k=kk,method_a=u,method_b=v,ari=adjusted_rand_score(predictions[u,kk],predictions[v,kk])))
    pd.DataFrame(agreement).to_csv(out/"agreement.csv",index=False)
    # Gaussian unimodal null, covariance matched in baseline transformed space.
    # Search over the same grid by train silhouette; evaluate only selected solution on held-out draws.
    sim=[]
    cov=np.cov(xtr,rowvar=False); mu=xtr.mean(axis=0)
    for rep in range(reps):
        for kind in ("gaussian_null","separated_control"):
            n=len(train)+len(test)
            if kind=="gaussian_null":
                x=rng.multivariate_normal(mu,cov,n); truth=None
            else:
                truth=rng.integers(0,2,n)
                x=rng.multivariate_normal(mu,cov*.15,n)
                x[:,0]+=(2*truth-1)*3
            tr,te=x[:len(train)],x[len(train):]
            candidates=[]
            for meth,kk in itertools.product(METHODS,KS):
                z=estimator(meth,kk,rep).fit(tr)
                if not getattr(z,"converged_",True): continue
                score=metrics(tr,z.predict(tr))["silhouette"]
                if np.isfinite(score): candidates.append((score,meth,kk,z))
            _,meth,kk,z=max(candidates,key=lambda t:t[0]); lab=z.predict(te)
            repeated=[]
            for j in range(10):
                sub=tr[rng.choice(len(tr),size=int(.8*len(tr)),replace=False)]
                zz=estimator(meth,kk,100+j).fit(sub)
                repeated.append(zz.predict(te))
            sim.append(dict(kind=kind,rep=rep,method=meth,k=kk,silhouette=metrics(te,lab)["silhouette"],
                            truth_ari=adjusted_rand_score(truth[len(train):],lab) if truth is not None else np.nan,
                            subsample_ari_median=float(np.median(pairwise_agreement(repeated)))))
    pd.DataFrame(sim).to_csv(out/"simulation.csv",index=False)
    # Fixed reference for external validation. No outcome enters clustering.
    tr_lab=m.predict(xtr); xb=transform(p,b,"baseline"); blab=m.predict(xb)
    encoder=OneHotEncoder(categories=[np.arange(k)],sparse_output=False,handle_unknown="ignore").fit(tr_lab[:,None])
    def design(x,l):
        one=encoder.transform(l[:,None])
        return {"segments":one,"continuous":x,"combined":np.column_stack([x,one])}
    lr={key:LogisticRegression(max_iter=1000).fit(v,train.repeat) for key,v in design(xtr,tr_lab).items()}
    evaluation=[]; rows=[]; profiles=[]
    for name,df,x,l in [("2010_holdout",test,xt,labels),("2011_all",b,xb,blab),
                        ("2011_not_in_2010_baseline",b.loc[~b.index.isin(a.index)],xb[~b.index.isin(a.index)],blab[~b.index.isin(a.index)])]:
        if len(df)==0: continue
        pred={"constant":np.repeat(train.repeat.mean(),len(df))}
        pred.update({key:lr[key].predict_proba(v)[:,1] for key,v in design(x,l).items()})
        for key,vals in pred.items():
            evaluation.append(dict(cohort=name,model=key,n=len(df),brier=brier_score_loss(df.repeat,vals),
                                   auc=roc_auc_score(df.repeat,vals) if df.repeat.nunique()>1 else np.nan))
        for i,customer in enumerate(df.index):
            if name=="2011_all": continue
            rows.append(dict(cohort=name,customer=customer,repeat=int(df.repeat.iloc[i]),label=int(l[i]),
                             **{key:vals[i] for key,vals in pred.items()}))
        profile=df.assign(label=l).groupby("label").agg(n=("repeat","size"),repeat_rate=("repeat","mean"),
                    future_spend_median=("future_spend","median"),recency_median=("recency","median"),
                    frequency_median=("frequency","median"),spend_median=("spend","median"),breadth_median=("breadth","median")).reset_index()
        profile["cohort"]=name; profiles.append(profile)
    pd.DataFrame(evaluation).to_csv(out/"external.csv",index=False)
    pd.concat(profiles).to_csv(out/"profiles.csv",index=False)
    # Paired customer bootstrap measures uncertainty in downstream Brier difference conditional on fitted models.
    pr=pd.DataFrame(rows); intervals=[]
    bootstrap_rng=np.random.default_rng(314159)
    for cohort,d in pr.groupby("cohort"):
        for model in ("segments","combined"):
            diff=(d[model]-d.repeat)**2-(d.continuous-d.repeat)**2
            samples=bootstrap_rng.choice(diff.to_numpy(),size=(1000,len(diff)),replace=True).mean(axis=1)
            intervals.append(dict(cohort=cohort,model=model,delta_brier=diff.mean(),lo=np.quantile(samples,.025),hi=np.quantile(samples,.975)))
    pd.DataFrame(intervals).to_csv(out/"external_intervals.csv",index=False)
    # Store holdout predictions without customer identifiers for independent metric verification.
    pr.drop(columns="customer").to_csv(out/"predictions.csv",index=False)
    q,z=fit(b,method,k)
    refit=z.predict(transform(q,b,"baseline"))
    common=a.index.intersection(b.index)
    temporal={"refit_2011_ari":adjusted_rand_score(blab,refit),
              "common_customers":len(common),"common_customer_ari":adjusted_rand_score(
                 m.predict(transform(p,a.loc[common],"baseline")),m.predict(transform(p,b.loc[common],"baseline"))) if len(common)>1 else None}
    metadata={"reference_method":method,"reference_k":k,"train_n":len(train),"test_n":len(test),"temporal_n":len(b),
              "reps":reps,"seed":SEED,**temporal}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    pd.DataFrame(train[FEATURES].corr()).to_csv(out/"correlations.csv")
    return metadata

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="data"); parser.add_argument("--out",default="results")
    parser.add_argument("--reps",type=int,default=20); parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    if args.reps<2: parser.error("--reps must be at least 2")
    if args.prepare: prepare(args.data)
    a,b=[pd.read_csv(Path(args.data)/f"customers_{y}.csv",index_col="customer") for y in (2010,2011)]
    with threadpool_limits(limits=1):
        print(run(a,b,args.out,args.reps))
    import shutil
    shutil.copy(Path(args.data)/"audit.json",Path(args.out)/"audit.json")

if __name__=="__main__": main()
