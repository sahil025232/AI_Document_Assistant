
from src.ingestion import load_all_pdfs
from src.chunking import DocumentChunker
from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager


# Step 1: Load PDFs
documents = load_all_pdfs()


# Step 2: Create chunks
chunker = DocumentChunker(
    chunk_size=500,
    chunk_overlap=100
)

chunks = chunker.create_chunks(documents)


# Step 3: Generate embeddings
embedding_manager = EmbeddingManager()

embeddings = embedding_manager.generate_embeddings(chunks)


# Step 4: Initialize vector store
vector_manager = VectorStoreManager(
    embedding_manager
)


# Step 5: Store embeddings in FAISS
vector_manager.create_vector_store(
    chunks,
    embeddings
)


# Step 6: Save vector database
vector_manager.save_vector_store(
    "vector_db/faiss_index"
)


# Step 7: Perform similarity search
query = "What is the main topic of this document?"

results = vector_manager.search(
    query,
    k=3
)


# Step 8: Display retrieved chunks
print("\nRetrieved Documents:")

for i, doc in enumerate(results):

    print(f"\nResult {i+1}")
    print("Content:", doc.page_content[:500])
    print("Metadata:", doc.metadata)
