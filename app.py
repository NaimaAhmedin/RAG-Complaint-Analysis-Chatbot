import streamlit as st
from src.rag_pipeline import CrediTrustRAG

# 1. Page Configuration
st.set_page_config(
    page_title="CrediTrust AI Analyst",
    page_icon="📊",
    layout="centered"
)

# 2. Initialize RAG Pipeline (Cached so it doesn't reload every click)
@st.cache_resource
def load_rag():
    return CrediTrustRAG()

try:
    rag_system = load_rag()
except Exception as e:
    st.error(f"Error loading Vector Store: {e}")
    st.stop()

# 3. UI Layout
st.title("📊 CrediTrust Complaint Analyst")
st.markdown("Ask natural language questions about customer feedback to identify trends instantly.")

# 4. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("e.g., Why are customers unhappy with Credit Cards?"):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing complaints..."):
            # Task 3/4: Call the RAG logic
            output = rag_system.get_response(prompt)
            response = output["result"]
            sources = output["source_documents"]
            
            st.markdown(response)
            
            # Task 4 Requirement: Display Sources for transparency
            with st.expander("🔍 View Evidence (Source Chunks)"):
                for i, doc in enumerate(sources):
                    complaint_id = doc.metadata.get('complaint_id', 'Unknown ID')
                    product = doc.metadata.get('product_category', 'General')
                    st.info(f"**Source {i+1} [ID: {complaint_id} | {product}]**\n\n{doc.page_content}")

    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": response})

# 5. Sidebar/Clear Button (Requirement)
with st.sidebar:
    st.header("Settings")
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()