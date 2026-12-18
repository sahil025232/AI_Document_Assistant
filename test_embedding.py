
from src.ingestion import load_all_pdfs
from src.chunking import DocumentChunker
from src.embeddings import EmbeddingManager

# Step 1: Load documents
documents = load_all_pdfs()

# Step 2: Create chunks
chunker = DocumentChunker(
    chunk_size=500,
    chunk_overlap=100
)

chunks = chunker.create_chunks(documents)

# Step 3: Initialize embedding manager
embedding_manager = EmbeddingManager()

# Step 4: Generate embeddings
embeddings = embedding_manager.generate_embeddings(chunks)

# Step 5: Inspect embeddings
print("\nEmbedding shape:", embeddings.shape)

print("\nFirst embedding:")
print(embeddings[0])

print("\nFirst embedding length:")
print(len(embeddings[0]))
