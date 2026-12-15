"""Fit on a reproducible bounded cohort. Freeze choices before test scoring."""
import json,joblib
from pathlib import Path
import numpy as np
import duckdb
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from src.evaluation import metrics, scenario, audit, drift

def cohort():
    db=duckdb.connect(config={"threads":2,"memory_limit":"256MB"})
    db.execute("create view data as select * from 'artifacts/features.parquet'")
    profile=db.execute("select age_band,count(*),avg(TARGET),median(credit_income) from data group by 1 order by 1").fetchall()
    df=db.execute("select * from data where hash(SK_ID_CURR)%3=0 order by SK_ID_CURR").df()
    y=df.pop("TARGET").to_numpy()
    df.pop("SK_ID_CURR")
    groups={k:df.pop(k).astype(str).to_numpy() for k in ["CODE_GENDER","age_band"]}
    a,t=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    a,v=train_test_split(a,test_size=.25,random_state=42,stratify=y[a])
    return df.astype("float32"),y,groups,a,v,t,profile

def tree(**opts):
    return LGBMClassifier(random_state=42,n_jobs=2,verbosity=-1,force_col_wise=True,**opts)

def experiment():
    df,y,groups,a,v,t,profile=cohort()
    names=list(df)
    X=df.to_numpy()
    base=json.loads(Path("reports/source.json").read_text())["base"]-2
    report=dict(age_profile=profile,features=len(names),base=base,sizes=list(map(len,[a,v,t])),missing=df.isna().mean().sort_values(ascending=False).head(15).to_dict(),validation={})
    del df
    scores={}
    def run(label,model,width=len(names)):
        model.fit(X[a,:width],y[a])
        pred=model.predict_proba(X[v,:width])[:,1]
        scores[label]=pred
        report["validation"][label]=metrics(y[v],pred)
        print(label,report["validation"][label],flush=True)
        return model
    run("application",tree(),base)
    run("logistic",make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=300)))
    run("forest",make_pipeline(SimpleImputer(),RandomForestClassifier(n_estimators=60,max_depth=11,min_samples_leaf=15,n_jobs=2,random_state=42)))
    run("history",tree())
