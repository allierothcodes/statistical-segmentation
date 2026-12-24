import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from segmentation.data import customer_window
from segmentation.models import preprocessing,fit,transform,VARIANTS
from segmentation.experiment import pairwise_agreement,metrics,run

def test_windows_and_unique_invoices():
    tx=pd.DataFrame([
        ["a","1","x","2010-01-01",5.],["a","1","y","2010-01-01",6.],
        ["a","2","x","2010-07-01",7.],["a","3","z","2010-12-01",99.],
        ["b","4","x","2010-06-30",9.],["c","5","x","2010-07-01",10.]],
        columns=["customer","invoice","stock","date","line_spend"])
    d=customer_window(tx,2010)
    assert set(d.index)=={"a","b"}
    assert d.loc["a","frequency"]==1 and d.loc["a","spend"]==11
    assert d.loc["a","breadth"]==2 and d.loc["a","future_spend"]==7
    assert d.loc["b","repeat"]==0 and d.loc["b","recency"]==1

def test_transform_learned_on_training():
    p=preprocessing("winsorized")
    x=np.arange(1,41).reshape(10,4)
    p.fit(x)
    center=p.named_steps["scale"].mean_.copy()
    p.transform(np.ones((3,4))*1e9)
    np.testing.assert_equal(center,p.named_steps["scale"].mean_)
    assert np.isfinite(p.transform([[np.nan,2,3,4]])).all()

def test_agreement_label_invariant():
    assert pairwise_agreement([[0,0,1,1],[1,1,0,0]])==[1.]
    assert adjusted_rand_score([0,0,1,1],[0,1,0,1])<0

def test_degenerate_metrics():
    assert np.isnan(metrics(np.ones((5,2)),np.zeros(5))["silhouette"])

def fixture(seed,n):
    r=np.random.default_rng(seed)
    f=pd.DataFrame(np.exp(r.normal(size=(n,4))),columns=["recency","frequency","spend","breadth"])
    f["basket"]=f.spend/f.frequency
    f["repeat"]=r.integers(0,2,n); f["future_spend"]=f["repeat"]*r.uniform(1,100,n)
    return f

def test_integration(tmp_path):
    a=fixture(7,160); b=fixture(8,150); b.index+=100
    with threadpool_limits(limits=1):
        result=run(a,b,tmp_path,reps=2)
    assert result["test_n"]==40
    assert len(pd.read_csv(tmp_path/"grid.csv"))==15
    assert len(pd.read_csv(tmp_path/"sensitivity.csv"))==3*len(VARIANTS)
    assert len(pd.read_csv(tmp_path/"simulation.csv"))==4
    assert pd.read_csv(tmp_path/"external.csv").brier.between(0,1).all()
