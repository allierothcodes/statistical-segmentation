"""Independent arithmetic and source spot checks; does not call the experiment runner."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from segmentation.models import fit, transform

def verify(data,results,source=False):
    data,results=Path(data),Path(results)
    audit=json.loads((results/"audit.json").read_text())
    assert audit["raw_rows"]==1067371
    assert sum(audit[x] for x in ["missing_customer","non_uk","invalid_or_nonpurchase","outside_windows","retained_rows"])==audit["raw_rows"]
    a,b=[pd.read_csv(data/f"customers_{y}.csv",index_col="customer") for y in (2010,2011)]
    assert len(a)==audit["customers_2010"] and len(b)==audit["customers_2011"]
    assert len(a.index.intersection(b.index))==json.loads((results/"metadata.json").read_text())["common_customers"]
    metadata=json.loads((results/"metadata.json").read_text())
    train,test=train_test_split(a,test_size=.25,random_state=42)
    train=train.sort_index(); test=test.sort_index()
    method,k=metadata["reference_method"],metadata["reference_k"]
    with threadpool_limits(limits=1):
        p,m=fit(train,method,k)
    x=transform(p,test,"baseline"); y=m.predict(x)
    # Direct calculation of silhouette from pairwise distances, independent of sklearn metrics.
    d=cdist(x,x); values=[]
    for i,label in enumerate(y):
        mask=y==label
        if mask.sum()==1: values.append(0); continue
        within=d[i,mask].sum()/(mask.sum()-1)
        between=min(d[i,y==other].mean() for other in np.unique(y) if other!=label)
        values.append((between-within)/max(within,between) if max(within,between)>0 else 0)
    actual=float(np.mean(values))
    grid=pd.read_csv(results/"grid.csv")
    expected=grid.loc[(grid.method==method)&(grid.k==k),"silhouette"].iloc[0]
    assert np.isclose(actual,expected,atol=1e-10)
    pred=pd.read_csv(results/"predictions.csv")
    ext=pd.read_csv(results/"external.csv")
    checked=0
    for cohort,g in pred.groupby("cohort"):
        for model in ("constant","segments","continuous","combined"):
            v=float(np.mean((g[model]-g["repeat"])**2))
            target=ext.loc[(ext.cohort==cohort)&(ext.model==model),"brier"].iloc[0]
            assert np.isclose(v,target,atol=1e-12)
            # AUC via direct Mann–Whitney pair counting, ties worth half.
            yes=g.loc[g["repeat"]==1,model].to_numpy()
            no=g.loc[g["repeat"]==0,model].to_numpy()
            auc=((yes[:,None]>no).sum()+.5*(yes[:,None]==no).sum())/(len(yes)*len(no))
            assert np.isclose(auc,ext.loc[(ext.cohort==cohort)&(ext.model==model),"auc"].iloc[0])
            checked+=1
    st=pd.read_csv(results/"stability.csv"); summary=pd.read_csv(results/"stability_summary.csv")
    for _,r in summary.iterrows():
        v=sorted(st.loc[(st.method==r.method)&(st.k==r.k)&(st.kind==r.kind),"ari"])
        assert len(v)==metadata["reps"]*(metadata["reps"]-1)//2
        assert np.isclose(np.median(v),r["median"])
    result={"source_accounting":"pass","cohort_counts":"pass","reference_silhouette_direct":actual,
            "external_brier_auc_checks":checked,"stability_group_medians":len(summary)}
    if source:
        # Independent raw-row scan for 12 deterministic sampled customers in each cohort.
        samples={year:df.sample(12,random_state=17) for year,df in [(2010,a),(2011,b)]}
        obs=defaultdict(lambda:dict(invoices=set(),stocks=set(),spend=0.,last=None,future_invoices=set(),future_spend=0.))
        book=load_workbook(data/"online_retail_II.xlsx",read_only=True,data_only=True)
        for sheet in book:
            for row in sheet.values:
                if not isinstance(row[4],datetime): continue
                year=row[4].year
                if year not in samples or row[6] not in samples[year].index: continue
                if row[7]!="United Kingdom" or str(row[0]).upper().startswith("C") or row[0] is None or row[1] is None: continue
                if not isinstance(row[3],(int,float)) or not isinstance(row[5],(int,float)) or min(row[3],row[5])<=0: continue
                o=obs[year,row[6]]
                if row[4].month<=6:
                    o["invoices"].add(str(row[0])); o["stocks"].add(str(row[1])); o["spend"]+=row[3]*row[5]
                    o["last"]=max(o["last"] or row[4],row[4])
                elif row[4].month<=11:
                    o["future_invoices"].add(str(row[0])); o["future_spend"]+=row[3]*row[5]
        book.close()
        for year,df in samples.items():
            for customer,r in df.iterrows():
                o=obs[year,customer]
                assert len(o["invoices"])==r.frequency and len(o["stocks"])==r.breadth
                assert np.isclose(o["spend"],r.spend) and np.isclose(o["future_spend"],r.future_spend)
                assert len(o["future_invoices"])==r.future_frequency
                assert np.isclose((datetime(year,7,1)-o["last"]).total_seconds()/86400,r.recency)
        result["raw_customer_spot_checks"]=24
    print(json.dumps(result,indent=2))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data",default="data");p.add_argument("--results",default="results");p.add_argument("--source",action="store_true")
    args=p.parse_args(); verify(args.data,args.results,args.source)
