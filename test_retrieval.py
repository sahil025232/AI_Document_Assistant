
from src.retrieval import RetrievalPipeline

# Initialize retrieval pipeline
retriever = RetrievalPipeline()

# Ask a question
query = "What is the role of embeddings in RAG?"

# Retrieve relevant chunks
results = retriever.retrieve(query, k=3)

print("\nUser Question:", query)
print("\nRetrieved Context:")

for i, doc in enumerate(results):

    print(f"\n--- Result {i+1} ---")
    print("Content:", doc.page_content)
    print("Source:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page"))
