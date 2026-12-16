"""Fit on a reproducible bounded cohort. Freeze choices before test scoring."""

import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import auc_interval, audit, drift, metrics, scenario


def cohort():
    db = duckdb.connect(config={"threads": 1, "memory_limit": "850MB"})
    db.execute("create view data as select * from 'artifacts/features.parquet'")
    expected = json.loads(Path("reports/source.json").read_text())["rows"][
        "application_train"
    ]
    counts = db.execute(
        "select count(*),count(distinct SK_ID_CURR),count(*) filter(TARGET in (0,1)) from data"
    ).fetchone()
    if not expected or counts != (expected, expected, expected):
        raise ValueError("Applicant grain or labels disagree with source manifest")
    profile = db.execute(
        "select age_band,count(*),avg(TARGET),median(credit_income) from data group by 1 order by 1"
    ).fetchall()
    df = (
        db.execute("select * from data where hash(SK_ID_CURR)%3=0")
        .df()
        .sort_values("SK_ID_CURR")
    )
    db.close()
    y = df.pop("TARGET").to_numpy()
    df.pop("SK_ID_CURR")
    groups = {k: df.pop(k).astype(str).to_numpy() for k in ["CODE_GENDER", "age_band"]}
    a, t = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=42, stratify=y
    )
    a, v = train_test_split(a, test_size=0.25, random_state=42, stratify=y[a])
    if {"SK_ID_CURR", "TARGET", "DAYS_BIRTH", *groups}.intersection(df.columns):
        raise ValueError("ID, target or audit fields leaked into model features")
    return df.astype("float32"), y, groups, a, v, t, profile


def tree(**opts):
    return LGBMClassifier(
        random_state=42, n_jobs=2, verbosity=-1, force_col_wise=True, **opts
    )


def experiment():
    df, y, groups, a, v, t, profile = cohort()
    names = list(df)
    X = df.to_numpy()
    base = json.loads(Path("reports/source.json").read_text())["base"] - 2
    report = {
        "age_profile": profile,
        "features": len(names),
        "base": base,
        "sizes": list(map(len, [a, v, t])),
        "missing": df.isna().mean().sort_values(ascending=False).head(15).to_dict(),
        "validation": {},
    }
    del df
    scores = {}

    full_width = len(names)

    def run(label, model, width=full_width):
        model.fit(X[a, :width], y[a])
        pred = model.predict_proba(X[v, :width])[:, 1]
        scores[label] = pred
        report["validation"][label] = metrics(y[v], pred)
        print(label, report["validation"][label], flush=True)
        return model

    run("application", tree(), base)
    run(
        "logistic",
        make_pipeline(
            SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=300)
        ),
    )
    run(
        "forest",
        make_pipeline(
            SimpleImputer(),
            RandomForestClassifier(
                n_estimators=60,
                max_depth=11,
                min_samples_leaf=15,
                n_jobs=2,
                random_state=42,
            ),
        ),
    )
    run("history", tree())
    import optuna
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier

    run(
        "xgboost",
        XGBClassifier(
            n_estimators=120, max_depth=5, learning_rate=0.08, n_jobs=2, random_state=42
        ),
    )
    run(
        "catboost",
        CatBoostClassifier(
            iterations=140, depth=6, thread_count=2, verbose=False, random_seed=42
        ),
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3),
    )

    def objective(trial):
        opts = {
            "num_leaves": trial.suggest_int("num_leaves", 8, 36),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.10),
            "n_estimators": trial.suggest_int("n_estimators", 90, 200),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 140),
        }
        folds = []
        for j, k in StratifiedKFold(3, shuffle=True, random_state=42).split(a, y[a]):
            m = tree(**opts).fit(X[a[j]], y[a[j]])
            folds.append(metrics(y[a[k]], m.predict_proba(X[a[k]])[:, 1])["auc"])
        return np.mean(folds)

    study.optimize(objective, n_trials=6)
    report["trials"] = [{"auc": r.value, "params": r.params} for r in study.trials]
    model = run("tuned", tree(**study.best_params))
    report["validation"]["blend"] = metrics(
        y[v], np.mean([scores[k] for k in ["tuned", "catboost", "xgboost"]], axis=0)
    )
    raw = lambda idx: model.booster_.predict(
        X[idx], raw_score=True, num_threads=2
    ).reshape(-1, 1)
    cal = LogisticRegression().fit(raw(v), y[v])
    predict = lambda idx: cal.predict_proba(raw(idx))[:, 1]
    pv = predict(v)
    threshold = min(
        (scenario(y[v], pv, x) for x in np.arange(0.02, 0.51, 0.005)),
        key=lambda d: d["cost"],
    )["threshold"]
    p = predict(t)
    report.update(
        test=metrics(y[t], p),
        auc_ci=auc_interval(y[t], p),
        uncalibrated=metrics(y[t], model.predict_proba(X[t])[:, 1]),
        prevalence=float(y[t].mean()),
        policy=scenario(y[t], p, threshold),
        grid=[scenario(y[t], p, x / 100) for x in range(101)],
        groups={k: audit(y[t], p, g[t], threshold) for k, g in groups.items()},
    )
    edges = [0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.01]
    hist = lambda x: np.histogram(x, edges)[0]
    report["psi"] = drift(hist(pv), hist(p))
    report["calibration"] = [
        [float(p[ix].mean()), float(y[t][ix].mean()), int(ix.sum())]
        for i in range(1, len(edges))
        if (ix := np.digitize(p, edges) == i).any()
    ]
    contrib = model.booster_.predict(X[t[:1000]], pred_contrib=True, num_threads=2)[
        :, :-1
    ]
    report["shap"] = dict(
        sorted(zip(names, np.abs(contrib).mean(axis=0).tolist()), key=lambda r: -r[1])[
            :20
        ]
    )
    joblib.dump(
        (model.booster_, cal, names, np.nanmedian(X[a], axis=0)),
        "artifacts/model.joblib",
    )
    Path("reports/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(report["test"])


if __name__ == "__main__":
    experiment()
