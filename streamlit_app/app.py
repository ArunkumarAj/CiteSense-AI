import streamlit as st
import requests
import json

st.set_page_config(page_title="RAG Assistant", layout="wide")
st.title("RAG Assistant")
api_url = st.session_state.get("api_url", "http://localhost:8000/api")
st.sidebar.text_input("API URL", value=api_url, key="api_url")

with st.sidebar:
    st.header("Upload PDF")
    uploaded_files = st.file_uploader("Select PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Index Documents"):
        files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_files] if uploaded_files else []
        data = {"metadata": json.dumps({"source": "streamlit"})}
        if files:
            r = requests.post(f"{st.session_state['api_url']}/load-document", files=files, data=data)
            if r.ok:
                st.success("Indexed documents")
            else:
                st.error("Indexing failed")

st.header("Chat")
query = st.text_input("Your question")
session_id = st.text_input("Session ID", value="default")
if st.button("Ask"):
    r = requests.post(f"{st.session_state['api_url']}/chat", params={"query": query, "session_id": session_id})
    if r.ok:
        resp = r.json()
        st.subheader("Answer")
        st.write(resp["reply"])
        st.subheader("Citations")
        for c in resp["citations"]:
            st.write(f"Index: {c['index']}, Doc ID: {c['doc_id']}, Span: {c.get('span',{})}")
        st.subheader("Metrics")
        with st.expander("RAG Metrics"):
            st.json(resp["metrics"])
        st.write(f"Latency: {resp['latency_ms']} ms")
    else:
        st.error("Chat failed")

