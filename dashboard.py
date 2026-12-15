import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="RiskLens", layout="wide")
st.caption("RISKLENS   /   HOME CREDIT     •     RESEARCH ONLY")
st.title("Repayment risk lab")
r = json.loads(Path("reports/results.json").read_text())
a, b, c, d = st.columns(4)
for col, label, value in zip(
    [a, b, c, d],
    ["Holdout size", "ROC AUC", "Average precision", "Event rate"],
    [
        f"{r['sizes'][2]:,}",
        f"{r['test']['auc']:.3f}",
        f"{r['test']['ap']:.3f}",
        f"{r['prevalence']:.1%}",
    ],
):
    col.metric(label, value)
compare, cost, groups, explain = st.tabs(
    ["Validation", "Cost simulator", "Group audit", "Drivers"]
)
with compare:
    df = pd.DataFrame(r["validation"]).T.sort_values("auc")
    st.plotly_chart(
        px.bar(
            df,
            x="auc",
            orientation="h",
            range_x=[0.5, 0.85],
            text_auto=".4f",
            color_discrete_sequence=["#00877d"],
        )
    )
    st.dataframe(df)
with cost:
    st.write(
        "Each missed event costs five units and each false flag costs one. Illustrative assumptions only."
    )
    k = st.slider("Flag threshold (%)", 0, 100, round(100 * r["policy"]["threshold"]))
    row = r["grid"][k]
    for col, key in zip(st.columns(4), ["flagged", "missed", "false_flags", "cost"]):
        col.metric(key.replace("_", " ").title(), f"{row[key]:,}")
    st.line_chart(pd.DataFrame(r["grid"]).set_index("threshold")[["cost"]])
    st.caption(
        "Exploratory holdout curve. The frozen policy was selected on validation."
    )
with groups:
    st.write(
        "At the frozen validation threshold. Groups below 100 observations or with only one outcome are omitted."
    )
    for field, rows in r["groups"].items():
        st.subheader(field)
        st.dataframe(pd.DataFrame(rows).T)
with explain:
    st.write(
        "Mean absolute TreeSHAP contribution in raw log odds across 1,000 holdout examples."
    )
    st.bar_chart(pd.Series(r["shap"], name="Magnitude"), horizontal=True)
