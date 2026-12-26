import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Medical information assistant")
st.title("Medical information assistant")
st.caption("Educational use only. This is not medical advice.")

with st.sidebar:
    source = st.selectbox("Source", ["All", "GHR", "GARD", "NIDDK", "NINDS", "MPlusHealthTopics",
                                     "NIHSeniorHealth", "CancerGov", "NHLBI", "CDC"])
    top_k = st.slider("Passages to search", 1, 8, 4)

question = st.text_input("Your question (in English)", placeholder="What causes glaucoma?")

if st.button("Ask", type="primary") and len(question.strip()) >= 3:
    payload = {"question": question, "top_k": top_k, "source": None if source == "All" else source}
    try:
        with st.spinner("Searching..."):
            r = requests.post(f"{API}/ask", json=payload, timeout=300)
            r.raise_for_status()
    except requests.RequestException as e:
        st.error(f"Could not reach the API. Check that it is running. ({e})")
    else:
        data = r.json()
        st.write(data["answer"])
        for i, c in enumerate(data["chunks"], 1):
            with st.expander(f"[{i}] {c['focus_area']} ({c['source']}), distance {c['distance']:.2f}"):
                st.text(c["text"])
