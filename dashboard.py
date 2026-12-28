"""Explore only aggregate results. No access to personal records is needed."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.comparison import comparison
from src.review_v3 import display_v3

st.set_page_config(page_title="RiskLens • Model review", layout="wide")
teal, ink, orange = "#00776F", "#173955", "#BA4F28"
raw = Path("reports/results.json").read_text(encoding="utf-8")
r = json.loads(raw)
diag = Path("reports/diagnostics.json")
d = json.loads(diag.read_text()) if diag.exists() else {}
if d.get("results_sha256") != hashlib.sha256(raw.encode()).hexdigest():
    st.warning(
        "The diagnostics and model report differ. Run python -m src.replay to refresh the dashboard."
    )
    st.stop()


def chart(fig, height=370):
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 24, "t": 16, "b": 8},
        font={"color": ink, "size": 13},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor="#DFE6ED", zeroline=False, automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def counts(row):
    for col, key, label in zip(
        st.columns(4),
        ["flagged", "detected", "false_flags", "missed"],
        ["Flagged", "Events detected", "False flags", "Events missed"],
    ):
        col.metric(label, f"{row[key]:,}")


st.markdown("**:green[RISKLENS]**　 / 　HOME CREDIT　 ·　 RESEARCH ONLY")
st.title("Repayment risk lab")
upgrade = Path("reports/upgrade.json")
recent = Path("reports/v3.json")
if upgrade.exists():
    section = st.radio(
        "Report",
        (["v3 vs v2"] if recent.exists() else [])
        + ["v2 vs v1", "Baseline diagnostics"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if section == "v3 vs v2":
        display_v3(json.loads(recent.read_text()), chart)
        st.stop()
    if section == "v2 vs v1":
        comparison(json.loads(upgrade.read_text()))
        st.stop()
st.caption("These diagnostics describe the original LightGBM model.")
frozen = round(r["policy"]["threshold"] * 100, 1)
base = d["grid"][round(frozen * 2)]
lo, hi = r["auc_ci"]
for col, label, value, caption in zip(
    st.columns(4),
    ["Holdout applicants", "ROC AUC", "Average precision", "Event rate"],
    [
        f"{r['sizes'][2]:,}",
        f"{r['test']['auc']:.4f}",
        f"{r['test']['ap']:.4f}",
        f"{r['prevalence']:.2%}",
    ],
    [
        "Frozen LightGBM pipeline",
        f"95% interval  ·  {lo:.3f}–{hi:.3f}",
        f"{r['test']['ap'] / r['prevalence']:.2f}× the event rate",
        f"{base['detected'] + base['missed']:,} repayment difficulties",
    ],
):
    with col.container(border=True):
        st.metric(label, value)
        st.caption(caption)

outage, cost, groups, compare, calibration, explain = st.tabs(
    [
        "Feed outages",
        "Cost simulator",
        "Group audit",
        "Validation",
        "Calibration",
        "Drivers",
    ]
)
with outage:
    df = pd.DataFrame.from_dict(d["cases"], orient="index").sort_values("delta_auc")
    left, right = st.columns([1.7, 1], gap="large")
    with right:
        selected = st.selectbox("Missing feed", df.index.tolist())
        row = d["cases"][selected]
        with st.container(border=True):
            st.markdown("**Impact at the frozen threshold**")
            st.metric("Applicants whose flag changed", f"{row['flag_changes']:,}")
            for label, key in [
                ("Flagged", "flagged"),
                ("Missed events", "missed"),
                ("False flags", "false_flags"),
            ]:
                st.markdown(f"{label}　 **{base[key]:,} → {row[key]:,}**")
            st.caption(f"{row['columns']} features masked  ·  {frozen:g}% cutoff")
    with left:
        st.subheader("How much does each feed matter?")
        st.caption(
            "Change in holdout ROC AUC when a feed disappears. Bars show paired 95% bootstrap intervals."
        )
        fig = go.Figure(
            go.Scatter(
                x=df.delta_auc,
                y=df.index,
                mode="markers",
                marker={
                    "size": 13,
                    "color": [orange if k == selected else teal for k in df.index],
                },
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "color": ink,
                    "thickness": 1.6,
                    "width": 5,
                    "array": [v[1] - x for v, x in zip(df.delta_auc_ci, df.delta_auc)],
                    "arrayminus": [
                        x - v[0] for v, x in zip(df.delta_auc_ci, df.delta_auc)
                    ],
                },
                hovertemplate="%{y}<br>Change in AUC %{x:.4f}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(
            title="Change from baseline",
            tickformat=".3f",
            range=[
                min(x[0] for x in df.delta_auc_ci) - 0.005,
                max(0.002, max(x[1] for x in df.delta_auc_ci) + 0.002),
            ],
        )
        fig.add_vline(x=0, line_color=ink, line_dash="dot")
        chart(fig, 355)
    st.caption(
        "Each scenario sets the selected inputs and their derived features to missing for every holdout row. The model, calibration and threshold stay fixed."
    )
    st.download_button(
        "Download outage results",
        df.to_csv(index_label="feed"),
        "outage-results.csv",
        "text/csv",
    )

with cost:
    st.subheader("Explore a hypothetical threshold")
    a, b = st.columns(2)
    pct = a.slider("Flag threshold (%)", 0.0, 100.0, frozen, 0.5)
    weight = b.slider("Cost of a missed event relative to a false flag", 1, 20, 5)
    row = d["grid"][round(pct * 2)]
    counts(row)
    curve = pd.DataFrame(d["grid"])
    curve["cost"] = curve.false_flags + weight * curve.missed
    total = int(curve.cost.iloc[round(pct * 2)])
    precision = "undefined" if row["precision"] is None else f"{row['precision']:.1%}"
    st.write(
        f"**{total:,} cost units**　 ·　 Precision {precision}　 ·　 Recall {row['recall']:.1%}"
    )
    fig = px.line(
        curve,
        x="threshold",
        y="cost",
        labels={"threshold": "Threshold", "cost": "Simulated cost"},
        color_discrete_sequence=[teal],
    )
    fig.add_vline(x=pct / 100, line_color=orange, line_dash="dash")
    fig.update_xaxes(tickformat=".0%")
    chart(fig, 290)
    st.caption(
        f"Validation selected {frozen:g}% at a 5-to-1 cost ratio. These controls only explore the holdout. Costs are illustrative."
    )
with groups:
    st.subheader("Who experiences errors?")
    st.caption(
        f"At the frozen {frozen:g}% threshold. Groups with fewer than 100 observations or one outcome are omitted."
    )
    for key, labels in r["groups"].items():
        records = []
        for label, stats in labels.items():
            bounds = d["groups"][key][label]
            name = (
                label
                if key == "CODE_GENDER"
                else f"{int(float(label))}–{int(float(label)) + 9}"
            )
            rec = {
                "Reported gender" if key == "CODE_GENDER" else "Age": name,
                "Events": bounds["events"],
                "Non-events": bounds["non_events"],
            }
            for code, title in [("fnr", "Miss rate"), ("fpr", "False positive rate")]:
                l, h = bounds[code + "_ci"]
                rec[title] = f"{stats[code]:.1%}  ({l:.1%}–{h:.1%})"
            records.append(rec)
        st.dataframe(records, hide_index=True)
    st.caption(
        "Parentheses show 95% Wilson intervals. The miss rate uses events as its denominator. The false positive rate uses non-events."
    )
with compare:
    df = pd.DataFrame(r["validation"]).T.sort_values("auc")
    chart(
        px.bar(
            df,
            x="auc",
            orientation="h",
            range_x=[0.5, 0.85],
            text_auto=".4f",
            labels={"index": "Model", "auc": "Validation ROC AUC"},
            color_discrete_sequence=[teal],
        )
    )
    st.dataframe(
        df.rename(
            columns={"ap": "Average precision", "brier": "Brier loss", "auc": "ROC AUC"}
        )
    )
with calibration:
    st.subheader("Predicted versus observed difficulty")
    df = pd.DataFrame(
        r["calibration"], columns=["Mean score", "Event rate", "Applicants"]
    )
    fig = px.scatter(
        df,
        x="Mean score",
        y="Event rate",
        size="Applicants",
        color_discrete_sequence=[teal],
    )
    fig.add_shape(
        type="line", x0=0, y0=0, x1=0.65, y1=0.65, line={"color": ink, "dash": "dot"}
    )
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    chart(fig)
    st.caption(
        "Each point is a probability bin. Larger points contain more applicants. The dotted line indicates perfect agreement."
    )
    st.dataframe(df, hide_index=True)
with explain:
    st.subheader("What drives the raw model score?")
    st.caption(
        "Mean absolute TreeSHAP contribution in log odds across 1,000 holdout examples. These values measure association."
    )
    drivers = pd.Series(r["shap"], name="Magnitude").sort_values()
    chart(
        px.bar(
            drivers.to_frame(),
            x="Magnitude",
            orientation="h",
            labels={"index": "Feature"},
            color_discrete_sequence=[teal],
        ),
        600,
    )
