from __future__ import annotations

import pandas as pd
import streamlit as st

from src.pipeline import run_statistical_pipeline

st.set_page_config(page_title="Stat Reliability Assistant", layout="wide")
st.title("Stat Reliability Assistant (MSDS26057)")
st.caption("Reliability-aware statistical checks, assumption diagnostics, code verification, and causal guardrails.")

uploaded_file = st.file_uploader("Upload a CSV dataset", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("sample_data/sample_tabular_data.csv")
    st.info("Using default dataset: `sample_data/sample_tabular_data.csv`")

st.subheader("Data Preview")
st.dataframe(df.head(10), use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    query = st.text_input("Analysis Question", value="Compare score between Control and Treatment groups")
    analysis_type = st.selectbox("Statistical Test", ["independent_ttest", "paired", "chi_square"])
with col2:
    study_design = st.selectbox("Study Design", ["observational", "experimental", "unspecified"])
    is_paired_choice = st.selectbox("Paired / Repeated Measures?", ["unspecified", "false", "true"])

summary_text = st.text_area(
    "Proposed Conclusion / Summary",
    value="Treatment group causes a higher average score than Control.",
)

cols = list(df.columns)
params: dict[str, str] = {}

if analysis_type == "independent_ttest":
    c1, c2 = st.columns(2)
    with c1:
        params["value_col"] = st.selectbox("Numeric Outcome Column", cols, index=cols.index("score") if "score" in cols else 0)
    with c2:
        params["group_col"] = st.selectbox("Group Column", cols, index=cols.index("group") if "group" in cols else 0)
elif analysis_type == "paired":
    c1, c2 = st.columns(2)
    with c1:
        params["col_before"] = st.selectbox("Before / Baseline Column", cols, index=cols.index("pre_score") if "pre_score" in cols else 0)
    with c2:
        params["col_after"] = st.selectbox("After / Follow-up Column", cols, index=cols.index("post_score") if "post_score" in cols else 0)
elif analysis_type == "chi_square":
    c1, c2 = st.columns(2)
    with c1:
        params["col_a"] = st.selectbox("Categorical Column A", cols, index=cols.index("segment") if "segment" in cols else 0)
    with c2:
        params["col_b"] = st.selectbox("Categorical Column B", cols, index=cols.index("outcome") if "outcome" in cols else 0)

is_paired = None if is_paired_choice == "unspecified" else (is_paired_choice == "true")
design_arg = None if study_design == "unspecified" else study_design

if st.button("Run Reliability Check", type="primary"):
    report = run_statistical_pipeline(
        df=df,
        query=query,
        analysis_type=analysis_type,
        params=params,
        is_paired=is_paired,
        study_design=design_arg,
        summary_text=summary_text,
    )
    st.markdown(f"### Status: `{report['status']}`")

    if report["all_warnings"]:
        st.warning("\n".join(f"- {w}" for w in report["all_warnings"]))
    else:
        st.success("No reliability warnings or causal language flags triggered.")

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.subheader("Statistical Output")
        st.json(report["analysis"])
    with res_col2:
        st.subheader("Assumptions & Diagnostics")
        st.json(report["assumptions"])

    st.subheader("Reproducible Python Code")
    st.code(report["reproducible_code"], language="python")
