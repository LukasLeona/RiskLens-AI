import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss

def metrics(y,p):
    return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)))

def scenario(y,p,t):
    flag=p>=t
    fp=int(sum(flag & (y==0)))
    fn=int(sum(~flag & (y==1)))
    return dict(threshold=float(t),flagged=int(sum(flag)),false_flags=fp,missed=fn,cost=fp+5*fn)

def audit(y,p,g,t):
    out={}
    for k in np.unique(g):
        ix=g==k
        if ix.sum()<100 or len(np.unique(y[ix]))<2: continue
        r=scenario(y[ix],p[ix],t)
        out[str(k)]=dict(n=int(ix.sum()),prevalence=float(y[ix].mean()),mean_score=float(p[ix].mean()),fpr=r["false_flags"]/int(sum(y[ix]==0)),fnr=r["missed"]/int(sum(y[ix]==1)))
    return out

def drift(reference,current):
    a,b=[(np.asarray(x,dtype=float)+0.5)/(sum(x)+0.5*len(x)) for x in (reference,current)]
    return float(sum((b-a)*np.log(b/a)))
