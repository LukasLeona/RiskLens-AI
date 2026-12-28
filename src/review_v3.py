"""Interactive v2/v3 comparisons using committed aggregates only."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

TEAL = "#00776F"
NAVY = "#344F6D"


def display_v3(r, chart):
    a, b = st.columns([2, 1])
    with a:
        choice = st.radio(
            "Test cohort", ["Second holdout", "Original holdout"], horizontal=True
        )
    with b:
        selected = st.select_slider(
            "Review capacity (%)",
            options=[1, 2, 5, 10, 15, 20, 25, 30, 40, 50],
            value=10,
        )
    cohort = r["cohorts"]["independent" if choice == "Second holdout" else "original"]
    before = cohort["baseline"]
    after = cohort["challenger"]
    low, high = cohort["auc_intervals"]["difference"]
    for col, (title, value, detail) in zip(
        st.columns(4),
        [
            (
                "Applicants",
                f"{cohort['rows']:,}",
                f"{cohort['events']:,} repayment difficulties",
            ),
            ("ROC AUC", f"{after['auc']:.4f}", f"v2  ·  {before['auc']:.4f}"),
            (
                "Change in ROC AUC",
                f"{cohort['delta_auc']:+.4f}",
                f"95% CI  ·  {low:+.4f} to {high:+.4f}",
            ),
            ("Average precision", f"{after['ap']:.4f}", f"v2  ·  {before['ap']:.4f}"),
        ],
    ):
        with col.container(border=True):
            st.metric(title, value)
            st.caption(detail)

    capacity = cohort["capacity"]
    left, right = st.columns([1.8, 1], gap="large")
    with left:
        st.subheader("How many more cases does v3 detect?")
        st.caption(
            "Additional repayment difficulties found when both models flag the same share of applicants."
        )
        keys = [k for k in capacity["v2"] if int(k) <= 50]
        delta = [
            capacity["v3"][k]["caught"] - capacity["v2"][k]["caught"] for k in keys
        ]
        fig = go.Figure(
            go.Bar(
                x=[k + "%" for k in keys],
                y=delta,
                marker_color=[TEAL if int(k) == selected else "#B1CBDA" for k in keys],
                text=[f"{v:+,}" for v in delta],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x} reviewed · %{y:+,} cases<extra></extra>",
            )
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="#E0E6EA",
            automargin=True,
            range=[min(0, min(delta) * 1.3), max(1, max(delta) * 1.24)],
        )
        fig.update_xaxes(showgrid=False, type="category", title="Share reviewed")
        chart(fig, 308)
    with right.container(border=True):
        v2 = capacity["v2"][str(selected)]
        v3 = capacity["v3"][str(selected)]
        st.caption(f"HIGHEST {selected}% OF SCORES")
        st.metric("Applications reviewed", f"{v3['reviewed']:,}")
        st.markdown("**Cases detected**")
        st.markdown(f"v2　{v2['caught']:,}　 →　 v3　**{v3['caught']:,}**")
        st.markdown("**Recall**")
        st.markdown(f"v2　{v2['recall']:.1%}　 →　 v3　**{v3['recall']:.1%}**")
        st.caption(f"v3 precision is {v3['precision']:.1%} at this capacity.")
    st.caption(
        "Both test sets were previously reported for v2. The 95% interval uses 1,000 paired bootstrap samples. These comparisons do not measure future performance."
    )
    with st.expander("Validation and model weights"):
        st.write(
            f"Fit on {r['fit']:,} applicants with {r['features']} features. Selected by validation ROC AUC on {r['validation']:,} applicants."
        )
        table = pd.DataFrame(
            [
                {**t["weights"], "ROC AUC": t["auc"], "Average precision": t["ap"]}
                for t in r["trials"]
            ]
        ).fillna(0)
        st.dataframe(
            table[["history", "compact", "v2", "ROC AUC", "Average precision"]],
            hide_index=True,
        )
        fig = go.Figure()
        for (label, model), color in zip(r["models"].items(), [TEAL, NAVY]):
            curve = pd.DataFrame(model["curve"])
            fig.add_scatter(
                x=curve.trees,
                y=curve.auc,
                mode="lines+markers",
                name=label,
                line_color=color,
            )
        fig.update_xaxes(title="Trees")
        fig.update_yaxes(title="Validation ROC AUC")
        chart(fig, 320)
    with st.expander("Threshold outcomes and group errors"):
        st.caption(
            "Validation set the cutoffs separately for each version. The capacity slider above has no effect on this table."
        )
        st.dataframe(
            pd.DataFrame({"v2": cohort["replay_policy"], "v3": cohort["policy"]}).T
        )
        for key, table in cohort["groups"].items():
            st.write("v3 by age decade" if key == "age" else "v3 by reported gender")
            st.dataframe(pd.DataFrame(table).T)
    with st.expander("Which inputs shape the score?"):
        st.caption(
            "Mean absolute TreeSHAP contribution in raw margin units across 512 randomly selected second-holdout applicants. These are associations."
        )
        st.dataframe(pd.Series(r["shap"], name="Magnitude").to_frame())
