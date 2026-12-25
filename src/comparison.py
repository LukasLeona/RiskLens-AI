"""Head-to-head comparison from aggregate metrics only."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def comparison(report):
    v = report["validation"]
    names = {
        "expanded": "New features",
        "regularized": "Regularized",
        "shallow": "Shallow",
        "control": "More training rows",
    }

    def label(s):
        return " + ".join(names[k] for k in s.split("+"))

    selected = report["selected"]
    cohort = st.radio(
        "Evaluation cohort",
        ["Independent holdout", "Original holdout"],
        horizontal=True,
    )
    key = "independent" if cohort == "Independent holdout" else "original"
    d = report["cohorts"][key]
    old, new = d["baseline"], d["challenger"]
    a, b, c, e = st.columns(4)
    for col, title, value, detail in [
        (a, "Applicants", f"{d['rows']:,}", f"{d['events']:,} repayment difficulties"),
        (b, "ROC AUC", f"{new['auc']:.4f}", f"Baseline  ·  {old['auc']:.4f}"),
        (
            c,
            "AUC change",
            f"{d['delta_auc']:+.4f}",
            "95% interval  ·  "
            + " to ".join(f"{x:+.4f}" for x in d["auc_intervals"]["difference"]),
        ),
        (e, "Average precision", f"{new['ap']:.4f}", f"Baseline  ·  {old['ap']:.4f}"),
    ]:
        with col.container(border=True):
            st.metric(title, value)
            st.caption(detail)
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.subheader("Where did ranking improve?")
        st.caption(
            "Validation ROC AUC with the original settings, then the selected model."
        )
        labels = [
            "Original model",
            "More training rows",
            "New features",
            "Selected model",
        ]
        auc = [
            report["baseline_validation"]["auc"],
            v["control"]["auc"],
            v["expanded"]["auc"],
            v[selected]["auc"],
        ]
        fig = go.Figure()
        for i, (k, value) in enumerate(zip(labels, auc)):
            color = "#00776F" if i == 3 else "#264E6B"
            fig.add_trace(
                go.Scatter(
                    x=[auc[0], value],
                    y=[k, k],
                    mode="lines",
                    line={"color": "#BCD1DA", "width": 4},
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[value],
                    y=[k],
                    mode="markers+text",
                    marker={"color": color, "size": 14},
                    text=[f"{value:.4f}"],
                    textposition="middle right",
                    textfont={"size": 15, "color": color},
                    hoverinfo="skip",
                )
            )
        fig.update_layout(
            showlegend=False,
            height=275,
            margin={"l": 10, "r": 10, "b": 20, "t": 10},
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font={"size": 14, "color": "#173955"},
        )
        fig.update_xaxes(
            range=[min(auc) - 0.002, max(auc) + 0.007],
            tickformat=".3f",
            automargin=True,
            gridcolor="#DFE6ED",
        )
        fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False)
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False})
    with right.container(border=True):
        st.caption("SELECTED ON VALIDATION")
        st.subheader(label(selected))
        st.write(
            f"**{report['fit_rows']:,}** training applicants　 ·　 **{report['features']}** features"
        )
        st.write(f"**{report['validation_rows']:,}** validation applicants")
        st.divider()
        st.markdown(f"**Brier loss**　 {old['brier']:.5f} → {new['brier']:.5f}")
        st.caption(
            "Lower Brier loss means a smaller squared error in the predicted probabilities."
        )
    st.caption(
        f"The selected pipeline was frozen before scoring either cohort. Intervals use {report['bootstrap_draws']:,} paired bootstrap samples. Both cohorts come from the same dataset."
    )
    with st.expander("All validation results"):
        st.dataframe(
            pd.DataFrame(v)
            .T.sort_values("auc", ascending=False)
            .rename(
                columns={
                    "auc": "ROC AUC",
                    "ap": "Average precision",
                    "brier": "Brier loss",
                }
            )
        )
    with st.expander("Threshold comparison and subgroup errors"):
        st.caption(
            "Each pipeline uses its own validation threshold and a 5-to-1 cost ratio. Group errors below refer to the selected model."
        )
        st.dataframe(
            pd.DataFrame(
                {"Baseline": d["baseline_policy"], "Selected": d["challenger_policy"]}
            ).T
        )
        for field, rows in d["groups"].items():
            st.write("Reported gender" if field == "gender" else "Age by decade")
            st.dataframe(pd.DataFrame(rows).T)
