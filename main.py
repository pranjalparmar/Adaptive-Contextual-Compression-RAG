import streamlit as st
import os
import shutil
from src.config import DOCS_DIR
from src.rag_engine import ACCRAGEngine
from src.compressor import OfflineProcessor 
from src.storage import StorageManager

# Set page config for a professional look
st.set_page_config(page_title="ACC-RAG Explorer", layout="wide", page_icon="🤖")

# CLEANER CSS: Removed the 'position: fixed' which caused the small input box issue
st.markdown("""
<style>
    .block-container {padding-top: 2rem;}
    /* Standard Streamlit chat input handles its own positioning better */
</style>
""", unsafe_allow_html=True)

if "engine" not in st.session_state:
    st.session_state.engine = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_doc" not in st.session_state:
    st.session_state.current_doc = None

with st.sidebar:
    st.header("🗄️ Library Manager")
    
    with st.expander("Upload New Documents", expanded=False):
        uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        if uploaded_files:
            if not os.path.exists(DOCS_DIR): os.makedirs(DOCS_DIR)
            for uploaded_file in uploaded_files:
                with open(os.path.join(DOCS_DIR, uploaded_file.name), "wb") as f:
                    f.write(uploaded_file.getbuffer())
            st.success(f"Saved {len(uploaded_files)} files.")

    st.divider()

    # --- Smart File Status ---
    if not os.path.exists(DOCS_DIR): os.makedirs(DOCS_DIR)
    
    folder_files = [f for f in os.listdir(DOCS_DIR) if f.endswith('.pdf')]
    storage = StorageManager()
    
    indexed_docs = storage.get_available_documents()
    pending_files = [f for f in folder_files if f not in indexed_docs]
    
    if pending_files:
        st.warning(f"⚠️ {len(pending_files)} document(s) need processing.")
        
        for pf in pending_files:
            count = storage.get_chunk_count(pf)
            if count > 0:
                st.info(f"📄 {pf}: {count} chunks already done. Ready to Resume.")

        if st.button("Process / Resume Pending Documents"):
            status_text = st.empty()
            
            def update_ui(msg):
                status_text.text(msg)
                print(msg)

            # Using V2 Processor for better text healing and regex chunking
            processor = OfflineProcessor(progress_callback=update_ui)
            processor.process_documents()
            
            st.success("Processing Complete!")
            st.rerun()
    else:
        if folder_files:
            st.success("✅ All documents indexed & ready.")
        else:
            st.info("Data folder is empty.")

    st.divider()

    # --- Document Selection ---
    if not indexed_docs:
        st.warning("Library is empty.")
    else:
        st.subheader("📖 Active Document")
        
        if st.session_state.engine is None:
            with st.spinner("Initializing Engine..."):
                st.session_state.engine = ACCRAGEngine()
        
        default_index = 0
        if st.session_state.current_doc in indexed_docs:
            if st.session_state.current_doc in indexed_docs:
                default_index = indexed_docs.index(st.session_state.current_doc)
            
        selected_doc = st.selectbox(
            "Select a document:", 
            indexed_docs,
            index=default_index
        )
        
        if selected_doc != st.session_state.current_doc:
            with st.spinner(f"Loading knowledge base for {selected_doc}..."):
                success = st.session_state.engine.load_document(selected_doc)
                if success:
                    st.session_state.current_doc = selected_doc
                    st.session_state.messages = [] 
                    st.success(f"Loaded: {selected_doc}")
                else:
                    st.error("Failed to load index.")

        st.divider()
        if st.button(f"🗑️ Delete {selected_doc}", type="primary"):
            storage.delete_document(selected_doc)
            pdf_path = os.path.join(DOCS_DIR, selected_doc)
            if os.path.exists(pdf_path):
                os.remove(pdf_path)
            
            st.session_state.current_doc = None
            st.session_state.messages = []
            st.success("Deleted.")
            st.rerun()

# --- Main Chat UI ---
st.title("🤖 ACC-RAG Explorer")
if st.session_state.current_doc:
    st.caption(f"Chatting with: **{st.session_state.current_doc}**")
else:
    st.caption("Please select a document from the sidebar to begin.")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "details" in message:
            with st.expander("🔍 Logic Trace"):
                for log in message["details"]["logs"]: st.text(log)
                st.info(f"Context: {message['details']['context'][:300]}...")

# Chat Input - Now centered and full-width
if prompt := st.chat_input("Ask a question about the regulations..."):
    if not st.session_state.current_doc:
        st.error("Select a document first!")
    else:
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response, logs, level, context = st.session_state.engine.query(prompt)
                st.markdown(response)
                with st.expander("🔍 Logic Trace"):
                    for log in logs: st.text(log)
                    st.info(f"Context: {context}")

        # Add assistant response to history
        st.session_state.messages.append({
            "role": "assistant", 
            "content": response,
            "details": {"logs": logs, "level": level, "context": context}
        })