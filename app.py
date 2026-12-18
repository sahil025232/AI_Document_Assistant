
import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader

from src.chunking import DocumentChunker
from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager
from src.generation import (
    GenerationPipeline,
    UNAVAILABLE_MESSAGE
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Document Assistant")

st.caption(
    "Upload PDFs and ask questions using Retrieval Augmented Generation."
)


# ==========================================
# 2. INITIALIZE GENERATION PIPELINE
# ==========================================

@st.cache_resource
def load_generator():
    return GenerationPipeline()


try:
    generator = load_generator()

except Exception as e:
    st.error(f"Gemini initialization failed: {e}")
    st.stop()


# ==========================================
# 3. SESSION STATE
# ==========================================

if "vector_manager" not in st.session_state:
    st.session_state.vector_manager = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pending_general_query" not in st.session_state:
    st.session_state.pending_general_query = None


# ==========================================
# 4. SIDEBAR - PDF UPLOAD
# ==========================================

with st.sidebar:

    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process Documents",
        use_container_width=True
    )

    if process_button:

        if not uploaded_files:

            st.warning("Please upload at least one PDF.")

        else:

            all_documents = []
            successful_files = 0

            # ----------------------------------
            # PDF INGESTION
            # ----------------------------------

            with st.spinner("Loading PDF documents..."):

                for uploaded_file in uploaded_files:

                    temp_path = None

                    try:

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=".pdf"
                        ) as temp_file:

                            temp_file.write(
                                uploaded_file.getvalue()
                            )

                            temp_path = temp_file.name

                        loader = PyPDFLoader(temp_path)

                        documents = loader.load()

                        if not documents:

                            st.warning(
                                f"No readable pages: {uploaded_file.name}"
                            )

                            continue

                        for doc in documents:

                            doc.metadata["source"] = uploaded_file.name

                        all_documents.extend(documents)

                        successful_files += 1

                        st.write(
                            f"Loaded: {uploaded_file.name}"
                        )

                    except Exception as e:

                        st.warning(
                            f"Could not load {uploaded_file.name}: {e}"
                        )

                    finally:

                        if (
                            temp_path
                            and os.path.exists(temp_path)
                        ):

                            os.remove(temp_path)

            # ----------------------------------
            # CHUNKING
            # ----------------------------------

            if not all_documents:

                st.error("No readable PDF documents found.")

            else:

                try:

                    with st.spinner("Creating document chunks..."):

                        chunker = DocumentChunker(
                            chunk_size=500,
                            chunk_overlap=100
                        )

                        chunks = chunker.create_chunks(
                            all_documents
                        )

                    if not chunks:
                        raise ValueError(
                            "No text chunks were generated."
                        )

                    # ----------------------------------
                    # EMBEDDING GENERATION
                    # ----------------------------------

                    with st.spinner("Generating embeddings..."):

                        embedding_manager = EmbeddingManager()

                        embeddings = (
                            embedding_manager.generate_embeddings(
                                chunks
                            )
                        )

                    # ----------------------------------
                    # FAISS VECTOR DATABASE
                    # ----------------------------------

                    with st.spinner(
                        "Creating FAISS vector database..."
                    ):

                        vector_manager = VectorStoreManager(
                            embedding_manager
                        )

                        vector_manager.create_vector_store(
                            chunks,
                            embeddings
                        )

                    # Store vector database in session
                    st.session_state.vector_manager = vector_manager

                    # Reset chat after new document upload
                    st.session_state.chat_history = []

                    st.session_state.pending_general_query = None

                    st.success(
                        "Documents processed successfully!"
                    )

                    st.write("**PDF files:**", successful_files)

                    st.write(
                        "**Total pages:**",
                        len(all_documents)
                    )

                    st.write(
                        "**Total chunks:**",
                        len(chunks)
                    )

                    st.write(
                        "**Total embeddings:**",
                        len(embeddings)
                    )

                    st.write(
                        "**Embedding dimensions:**",
                        embeddings.shape[1]
                    )

                except Exception as e:

                    st.error(
                        f"Document processing failed: {e}"
                    )


# ==========================================
# 5. CHAT INTERFACE
# ==========================================

st.divider()

st.subheader("💬 Chat with Your Documents")


if st.session_state.vector_manager is None:

    st.info(
        "Upload and process your PDFs from the sidebar "
        "to start chatting."
    )

else:

    # --------------------------------------
    # DISPLAY CHAT HISTORY
    # --------------------------------------

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # --------------------------------------
    # GENERAL KNOWLEDGE CONFIRMATION
    # --------------------------------------

    if st.session_state.pending_general_query:

        st.warning(
            "I could not find sufficient information "
            "to answer this question in your uploaded PDFs."
        )

        st.write(
            "**Would you like me to answer using general knowledge?**"
        )

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "🌐 Use General Knowledge",
                use_container_width=True
            ):

                query = st.session_state.pending_general_query

                with st.spinner(
                    "Generating general-knowledge answer..."
                ):

                    try:

                        general_answer = (
                            generator.generate_general_answer(query)
                        )

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": (
                                "**🌐 General Knowledge Answer**\n\n"
                                + general_answer
                            )
                        })

                        st.session_state.pending_general_query = None

                    except Exception as e:

                        st.error(
                            f"General answer generation failed: {e}"
                        )

                st.rerun()

        with col2:

            if st.button(
                "No, Thanks",
                use_container_width=True
            ):

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": (
                        "Okay! I will only answer using "
                        "your uploaded PDF documents."
                    )
                })

                st.session_state.pending_general_query = None

                st.rerun()

    # --------------------------------------
    # USER QUESTION INPUT
    # --------------------------------------

    query = st.chat_input(
        "Ask something about your documents...",
        disabled=bool(
            st.session_state.pending_general_query
        )
    )

    if query:

        # Save user question
        st.session_state.chat_history.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            try:

                # ----------------------------------
                # STEP 1: RETRIEVAL
                # ----------------------------------

                with st.spinner(
                    "Searching your uploaded PDFs..."
                ):

                    retrieved_docs = (
                        st.session_state.vector_manager.search(
                            query,
                            k=5
                        )
                    )

                # ----------------------------------
                # STEP 2: GENERATION
                # ----------------------------------

                with st.spinner(
                    "Generating your answer..."
                ):

                    answer = generator.generate_answer(
                        query,
                        retrieved_docs
                    )

                # ----------------------------------
                # STEP 3: CHECK ANSWER AVAILABILITY
                # ----------------------------------

                if answer.strip() == UNAVAILABLE_MESSAGE:

                    st.info(UNAVAILABLE_MESSAGE)

                    # Ask permission for general knowledge
                    st.session_state.pending_general_query = query

                    display_answer = UNAVAILABLE_MESSAGE

                else:

                    st.markdown(answer)

                    st.caption(
                        "📄 Answer based on uploaded documents"
                    )

                    display_answer = answer

                # Save assistant response
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": display_answer
                })

            except Exception as e:

                error_message = (
                    f"Unable to generate an answer: {str(e)}"
                )

                st.error(error_message)

                print("RAG ERROR:", repr(e))

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message
                })

        st.rerun()
