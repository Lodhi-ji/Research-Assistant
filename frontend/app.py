import streamlit as st
import requests
import os

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Research Assistant", page_icon="🔍", layout="wide")

st.title("Multi-Agent Research Assistant 🔍")
st.markdown("Powered by LangGraph, Llama-3, Tavily, and ChromaDB")

# Initialize session state for memory
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for settings & tools
with st.sidebar:
    st.header("Tools & Settings")
    
    # Document Upload
    st.subheader("Upload Document for RAG")
    uploaded_file = st.file_uploader("Choose a file (PDF, TXT, DOCX, MD)", type=["pdf", "txt", "docx", "md"])
    if uploaded_file is not None:
        if st.button("Ingest Document"):
            with st.spinner("Uploading and indexing..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                try:
                    res = requests.post(f"{API_BASE_URL}/api/v1/documents/upload", files=files)
                    if res.status_code == 200:
                        st.success(f"Successfully ingested {uploaded_file.name}!")
                    else:
                        st.error(f"Failed to ingest: {res.json().get('detail', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Connection error: {e}")
                    
    st.divider()
    
    # Session Management
    st.subheader("Session Memory")
    if st.session_state.session_id:
        st.info(f"Active Session:\n`{st.session_state.session_id[:8]}...`")
        if st.button("Clear Conversation"):
            try:
                requests.delete(f"{API_BASE_URL}/api/v1/sessions/{st.session_state.session_id}")
            except:
                pass
            st.session_state.session_id = None
            st.session_state.messages = []
            st.rerun()
    else:
        st.info("No active session. A new one will be created on your first query.")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display sources if available and it's an assistant message
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("View Sources"):
                web = message["sources"].get("web", [])
                docs = message["sources"].get("documents", [])
                
                if web:
                    st.markdown("**Web Sources:**")
                    for s in web:
                        st.markdown(f"- [{s['title']}]({s['url']})")
                if docs:
                    st.markdown("**Document Sources:**")
                    for s in docs:
                        st.markdown(f"- {s['title']} (File: {s.get('source_type', 'Unknown')})")

# Chat input
if prompt := st.chat_input("Ask a research question..."):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # Call backend API
    with st.chat_message("assistant"):
        with st.spinner("Researching..."):
            payload = {"query": prompt}
            if st.session_state.session_id:
                payload["session_id"] = st.session_state.session_id
                
            try:
                response = requests.post(f"{API_BASE_URL}/api/v1/research", json=payload)
                if response.status_code == 200:
                    data = response.json()
                    
                    # Update session ID if it was newly created
                    if not st.session_state.session_id:
                        st.session_state.session_id = data["session_id"]
                        
                    answer = data["answer"]
                    sources = data["sources"]
                    
                    # Display answer
                    st.markdown(answer)
                    
                    # Display metrics summary
                    meta = data.get("metadata", {})
                    st.caption(f"⏱️ Latency: {meta.get('total_latency', 0)}s | 🔄 Iterations: {data.get('research_iterations', 0)} | 🌐 Web Sources: {len(sources.get('web', []))} | 📄 Doc Sources: {len(sources.get('documents', []))}")
                    
                    # Store in message history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "sources": sources
                    })
                else:
                    err_text = f"Error: {response.json().get('detail', 'Unknown API Error')}"
                    st.error(err_text)
                    st.session_state.messages.append({"role": "assistant", "content": err_text})
            except Exception as e:
                err_text = f"Failed to connect to backend: {str(e)}"
                st.error(err_text)
                st.session_state.messages.append({"role": "assistant", "content": err_text})
