import streamlit as st
import os
import hashlib
import json
from datetime import datetime
from typing import List, Dict, Any
import shutil

# Import our modular components
from config.settings import Config
from database.vector_db import VectorDBManager
from ai.gemini_client import GeminiClient
from utils.file_processor import FileProcessor
from utils.version_manager import VersionManager
from auth.admin_auth import AdminAuth

class RAGSystem:
    def __init__(self):
        self.config = Config()
        self.vector_db = VectorDBManager(self.config.DATABASE_URL)
        self.gemini_client = GeminiClient(self.config.GEMINI_API_KEY)
        self.file_processor = FileProcessor()
        self.version_manager = VersionManager(self.config.VERSIONS_DIR)
        self.admin_auth = AdminAuth()
        
    def initialize_system(self):
        """Initialize the RAG system"""
        try:
            # Initialize database
            self.vector_db.initialize_db()
            
            # Create necessary directories
            os.makedirs(self.config.VERSIONS_DIR, exist_ok=True)
            os.makedirs(self.config.TEMP_DIR, exist_ok=True)
            
            return True
        except Exception as e:
            st.error(f"Failed to initialize system: {str(e)}")
            return False

def main():
    st.set_page_config(
        page_title="RAG System",
        page_icon="🤖",
        layout="wide"
    )
    
    # Initialize the system
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = RAGSystem()
        if not st.session_state.rag_system.initialize_system():
            st.error("Failed to initialize RAG system")
            return
    
    rag_system = st.session_state.rag_system
    
    st.title("🤖 RAG System with Gemini AI")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Chat", "Admin Panel", "System Info"]
    )
    
    if page == "Chat":
        render_chat_page(rag_system)
    elif page == "Admin Panel":
        render_admin_page(rag_system)
    elif page == "System Info":
        render_system_info_page(rag_system)

def render_chat_page(rag_system: RAGSystem):
    st.header("💬 Chat with your documents")
    
    # Check if there are any documents in the system
    current_version = rag_system.version_manager.get_current_version()
    if not current_version:
        st.warning("No documents found in the system. Please ask an admin to upload documents first.")
        return
    
    st.info(f"Current RAG Version: {current_version}")
    
    # Add debug expander at the top
    with st.expander("Debug Information"):
        try:
            doc_count = rag_system.vector_db.get_document_count()
            st.write(f"Total documents in database: {doc_count}")
            
            # Test vector search
            if st.button("Test Vector Search"):
                try:
                    test_results = rag_system.vector_db.similarity_search("test query", k=2)
                    st.write(f"Found {len(test_results)} results")
                    for i, doc in enumerate(test_results):
                        st.write(f"Result {i+1}: {doc.get('content', '')[:100]}...")
                except Exception as e:
                    st.error(f"Vector search test failed: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        except Exception as e:
            st.error(f"Debug information error: {str(e)}")
    
    # Chat interface
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents"):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Search for relevant documents
                    relevant_docs = rag_system.vector_db.similarity_search(prompt, k=5)
                    
                    # Show the relevant documents in a collapsible section
                    with st.expander("Relevant document chunks"):
                        if relevant_docs:
                            for i, doc in enumerate(relevant_docs):
                                st.write(f"**Chunk {i+1}** (Source: {doc.get('source_file', 'Unknown')})")
                                st.write(doc.get('content', '')[:200] + "...")
                        else:
                            st.write("No relevant documents found.")
                    
                    # Generate response using Gemini
                    response = rag_system.gemini_client.generate_response(prompt, relevant_docs)
                    
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"Error generating response: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
                    import traceback
                    st.code(traceback.format_exc())

        
        

def render_admin_page(rag_system: RAGSystem):
    st.header("🔧 Admin Panel")
    
    # Admin authentication
    if not st.session_state.get('admin_authenticated', False):
        st.subheader("Admin Login")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            
            if st.button("Login"):
                if rag_system.admin_auth.authenticate(username, password):
                    st.session_state.admin_authenticated = True
                    st.success("Logged in successfully!")
                    st.rerun()
                else:
                    st.error("Invalid credentials")
        
        with col2:
            st.info("""
            **Default Admin Credentials:**
            - Username: admin
            - Password: admin123
            
            (Change these in production!)
            """)
        return
    
    # Admin panel content
    st.success("✅ Admin authenticated")
    
    if st.button("Logout"):
        st.session_state.admin_authenticated = False
        st.rerun()
    
    # RAG operation selection
    st.subheader("RAG Operations")
    operation = st.radio(
        "Choose operation:",
        ["Update existing RAG", "Create new RAG"]
    )
    
    # File upload
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files",
        accept_multiple_files=True,
        type=['pdf', 'txt', 'docx', 'md', 'csv']
    )
    
    if uploaded_files and st.button("Process Files"):
        process_uploaded_files(rag_system, uploaded_files, operation)

def process_uploaded_files(rag_system: RAGSystem, uploaded_files, operation: str):
    """Process uploaded files based on the selected operation"""
    try:
        with st.spinner("Processing files..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            if operation == "Create new RAG":
                status_text.text("Clearing existing vector database...")
                rag_system.vector_db.clear_database()
                
                # Create new version
                new_version = rag_system.version_manager.create_new_version()
                status_text.text(f"Created new version: {new_version}")
            else:
                # Update existing RAG
                new_version = rag_system.version_manager.get_current_version()
                if not new_version:
                    new_version = rag_system.version_manager.create_new_version()
                status_text.text(f"Updating version: {new_version}")
            
            progress_bar.progress(0.2)
            
            # Process and save files
            total_files = len(uploaded_files)
            processed_chunks = []
            
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing file {i+1}/{total_files}: {uploaded_file.name}")
                
                # Save file to version directory
                file_path = rag_system.version_manager.save_file_to_version(
                    new_version, uploaded_file
                )
                
                # Process file and extract text
                chunks = rag_system.file_processor.process_file(file_path, uploaded_file.name)
                processed_chunks.extend(chunks)
                
                progress_bar.progress(0.2 + (0.6 * (i + 1) / total_files))
            
            # Generate embeddings and store in vector database
            status_text.text("Generating embeddings and storing in database...")
            rag_system.vector_db.add_documents(processed_chunks)
            
            progress_bar.progress(1.0)
            status_text.text("✅ Processing completed successfully!")
            
            st.success(f"""
            Successfully processed {total_files} files!
            - Operation: {operation}
            - Version: {new_version}
            - Total chunks: {len(processed_chunks)}
            """)
            
    except Exception as e:
        st.error(f"Error processing files: {str(e)}")

def render_system_info_page(rag_system: RAGSystem):
    st.header("📊 System Information")
    
    # Version information
    st.subheader("Version Information")
    current_version = rag_system.version_manager.get_current_version()
    all_versions = rag_system.version_manager.get_all_versions()
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Current Version", current_version or "None")
    with col2:
        st.metric("Total Versions", len(all_versions))
    
    # Version details
    if all_versions:
        st.subheader("All Versions")
        for version in sorted(all_versions, reverse=True):
            version_info = rag_system.version_manager.get_version_info(version)
            with st.expander(f"Version {version}"):
                st.write(f"**Created:** {version_info.get('created_at', 'Unknown')}")
                st.write(f"**Files:** {len(version_info.get('files', []))}")
                if version_info.get('files'):
                    st.write("**File list:**")
                    for file in version_info['files']:
                        st.write(f"- {file}")
    
    # Database information
    st.subheader("Database Information")
    try:
        doc_count = rag_system.vector_db.get_document_count()
        st.metric("Total Documents", doc_count)
    except Exception as e:
        st.error(f"Error getting database info: {str(e)}")
    
    # System health check
    st.subheader("System Health")
    health_checks = {
        "Database Connection": check_database_connection(rag_system),
        "Gemini API": check_gemini_api(rag_system),
        "Version Directory": os.path.exists(rag_system.config.VERSIONS_DIR),
        "Temp Directory": os.path.exists(rag_system.config.TEMP_DIR)
    }
    
    for check_name, status in health_checks.items():
        if status:
            st.success(f"✅ {check_name}: OK")
        else:
            st.error(f"❌ {check_name}: Failed")

def check_database_connection(rag_system: RAGSystem) -> bool:
    try:
        rag_system.vector_db.get_document_count()
        return True
    except:
        return False

def check_gemini_api(rag_system: RAGSystem) -> bool:
    try:
        # Simple test query
        response = rag_system.gemini_client.generate_response("Test", [])
        return len(response) > 0
    except:
        return False

if __name__ == "__main__":
    main()