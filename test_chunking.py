
from src.ingestion import load_all_pdfs
from src.chunking import DocumentChunker

# Step 1: Load PDFs
documents = load_all_pdfs()

# Step 2: Initialize chunker
chunker = DocumentChunker(
    chunk_size=500,
    chunk_overlap=100
)

# Step 3: Generate chunks
chunks = chunker.create_chunks(documents)

# Step 4: Display first chunk
print("\nFirst chunk:")
print(chunks[0].page_content)

# Step 5: Display metadata
print("\nMetadata:")
print(chunks[0].metadata)

# Step 6: Check chunk length
print("\nChunk length:", len(chunks[0].page_content))
