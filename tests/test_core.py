import numpy as np
from fastapi.testclient import TestClient
import api
from src.evaluation import audit, drift, metrics, scenario

y=np.array([0,0,1,1])
p=np.array([.1,.6,.4,.8])

def test_boundary():
    assert scenario(y,p,.6)==dict(threshold=.6,flagged=2,false_flags=1,missed=1,cost=6)

def test_rank():
    assert metrics(y,p)["auc"]==.75

def test_groups():
    assert not audit(y,p,np.array(["tiny"]*4),.5)
    g=audit(np.tile(y,30),np.tile(p,30),np.array(["a"]*120),.5)
    assert g["a"]["fpr"]==g["a"]["fnr"]==.5

def test_drift():
    assert drift([0,3],[0,3])==0
    assert drift([1,5],[5,1])>0

def test_missing_model(monkeypatch,tmp_path):
    monkeypatch.setattr(api,"artifact",tmp_path/"absent")
    api.bundle.cache_clear()
    client=TestClient(api.app)
    assert not client.get("/health").json()["trained"]
    assert client.post("/simulate",json={"features":{}}).status_code==503

def test_report():
    import json
    from pathlib import Path
    r=json.loads(Path("reports/results.json").read_text())
    assert sum(x[2] for x in r["calibration"])==r["sizes"][2]
    assert r["grid"][0]["flagged"]==r["sizes"][2]
    assert all(0<=r["test"][k]<=1 for k in ("auc","ap","brier"))
