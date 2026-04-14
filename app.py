import uuid

import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="DocMind", page_icon="📄", layout="wide")
st.title("📄 DocMind — Document Q&A")
st.caption("Upload a document and ask questions about its content.")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF or text file",
        type=["pdf", "txt", "md"],
    )

    if uploaded_file and st.button("Process Document", type="primary"):
        with st.spinner("Processing document..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            try:
                resp = requests.post(f"{API_URL}/upload", files=files, timeout=120)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(data["message"])
                else:
                    st.error(f"Error: {resp.json().get('detail', 'Upload failed')}")
            except requests.ConnectionError:
                st.error("Cannot connect to API. Is the backend running?")

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Sources"):
                for src in msg["sources"]:
                    page_info = f" (Page {src['page'] + 1})" if src.get("page") is not None else ""
                    st.markdown(f"**{src['source']}{page_info}**")
                    st.text(src["content"])
                    st.divider()

if question := st.chat_input("Ask a question about your document..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "session_id": st.session_state.session_id,
                    },
                    timeout=60,
                )

                if resp.status_code == 200:
                    data = resp.json()
                    st.markdown(data["answer"])

                    sources = data.get("sources", [])
                    if sources:
                        with st.expander("View Sources"):
                            for src in sources:
                                page_info = f" (Page {src['page'] + 1})" if src.get("page") is not None else ""
                                st.markdown(f"**{src['source']}{page_info}**")
                                st.text(src["content"])
                                st.divider()

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": data["answer"],
                        "sources": sources,
                    })
                else:
                    try:
                        error = resp.json().get("detail", "Something went wrong")
                    except Exception:
                        error = f"Server error ({resp.status_code}). Check that your API key is valid and has quota."
                    st.error(error)
            except requests.ConnectionError:
                st.error("Cannot connect to API. Is the backend running?")
