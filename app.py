import os
import re

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
DEPTH = {"Quick": 2, "Balanced": 4, "Detailed": 6}

st.set_page_config(page_title="Medical Assistant", page_icon="🩺")
st.title("🩺 Medical Assistant")
st.caption("Educational information only. Always consult a doctor.")

question = st.text_input("Ask a medical question (in English)",
                         placeholder="What causes glaucoma?")

SOURCES = ["All", "GHR", "GARD", "NIDDK", "NINDS", "MPlusHealthTopics",
           "NIHSeniorHealth", "CancerGov", "NHLBI", "CDC"]

with st.expander("Search options"):
    depth = st.select_slider("How much should I search?", list(DEPTH), value="Balanced")
    source = st.selectbox("Source", SOURCES)

if st.button("Ask", type="primary", use_container_width=True):
    if len(question.strip()) < 3:
        st.warning("Please write a question first.")
        st.stop()
    try:
        with st.spinner("Looking for an answer..."):
            r = requests.post(f"{API}/ask",
                              json={"question": question, "top_k": DEPTH[depth],
                                    "source": None if source == "All" else source},
                              timeout=900)
            r.raise_for_status()
    except requests.RequestException:
        st.error("The service is not available right now. Please try again.")
        st.stop()

    data = r.json()
    answer = re.sub(r"\s*\[\d+\]", "", data["answer"])  # hide [1][2] markers
    with st.container(border=True):
        st.markdown(answer)

    if data["chunks"]:
        with st.expander("View sources"):
            for c in data["chunks"]:
                st.markdown(f"**{c['focus_area']}** · {c['source']}")
                st.write(c["text"].split("Answer: ", 1)[-1])
                st.divider()
