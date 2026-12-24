"""Fit-only preprocessing; holdout observations are never used to learn transforms."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, TransformerMixin
from .data import FEATURES

class Winsorizer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.quantile(X,[.01,.99],axis=0)
        return self
    def transform(self,X):
        return np.clip(X,self.lo_,self.hi_)

VARIANTS = ("baseline","raw_standard","log_robust","winsorized","rfm","pca2","basket")
METHODS = ("kmeans","gmm_diag","gmm_full")

def columns(variant):
    if variant == "rfm": return FEATURES[:3]
    if variant == "basket": return ["recency","frequency","breadth","basket"]
    return FEATURES

def preprocessing(variant):
    if variant not in VARIANTS: raise ValueError(variant)
    steps = [("impute",SimpleImputer(strategy="median"))]
    if variant != "raw_standard":
        steps.append(("log",FunctionTransformer(np.log1p)))
    if variant == "winsorized":
        steps.append(("clip",Winsorizer()))
    steps.append(("scale",RobustScaler() if variant=="log_robust" else StandardScaler()))
    if variant=="pca2": steps.append(("pca",PCA(n_components=2,random_state=42)))
    return Pipeline(steps)

def estimator(method,k,seed):
    if method=="kmeans": return KMeans(n_clusters=k,n_init=10,random_state=seed)
    if method in ("gmm_diag","gmm_full"):
        return GaussianMixture(n_components=k,covariance_type=method[4:],n_init=3,reg_covar=1e-5,random_state=seed)
    raise ValueError(method)

def fit(train,method,k,variant="baseline",seed=42):
    p = preprocessing(variant)
    x = p.fit_transform(train[columns(variant)])
    m = estimator(method,k,seed).fit(x)
    return p,m

def transform(p,frame,variant):
    return p.transform(frame[columns(variant)])
