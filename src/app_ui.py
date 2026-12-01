from __future__ import annotations

import os
import requests
import streamlit as st

API_URL = os.getenv("KWB_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Knowledge Without Barriers — MLOps Demo", layout="wide")
st.title("Knowledge Without Barriers — Bilingual Retrieval & Abstention")
st.caption("Local FastAPI + Streamlit inference interface for NCERT English–Hindi support")

with st.sidebar:
    st.subheader("Inference Settings")
    threshold = st.slider("Abstention Threshold", min_value=0.0, max_value=1.0, value=0.55, step=0.05)
    top_k = st.slider("Top-K Candidates", min_value=1, max_value=10, value=3, step=1)
    if st.button("Check API Health"):
        try:
            r = requests.get(f"{API_URL}/health", timeout=5)
            st.success(r.json())
        except Exception as exc:
            st.error(f"Health check failed: {exc}")

preset_queries = [
    "water cycle and evaporation",
    "photosynthesis in green plants",
    "newton laws of motion",
    "custom query...",
]
selected = st.selectbox("Sample Query", preset_queries)
query = st.text_input(
    "Enter English Query",
    value="" if selected == "custom query..." else selected,
)

if st.button("Run Retrieval", type="primary"):
    if not query.strip():
        st.warning("Please enter a non-empty query.")
    else:
        try:
            resp = requests.post(
                f"{API_URL}/predict",
                json={
                    "query": query.strip(),
                    "top_k": top_k,
                    "abstention_threshold": threshold,
                },
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()

            col1, col2, col3 = st.columns(3)
            col1.metric("Top Similarity", f"{data['top_similarity']:.4f}")
            col2.metric("Threshold", f"{data['threshold']:.2f}")
            col3.metric("Decision", "ABSTAIN" if data["abstain"] else "ANSWER")

            if data["abstain"]:
                st.info("Query similarity is below the abstention threshold; abstaining to avoid low-confidence output.")
            else:
                st.subheader("Top Candidates")
                st.dataframe(data["candidates"], use_container_width=True)
        except Exception as exc:
            st.error(f"Request error: {exc}")
