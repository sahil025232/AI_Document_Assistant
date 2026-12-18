
from src.retrieval import RetrievalPipeline

retriever = RetrievalPipeline()

query = "What is Machine Learning?"

retrieved_docs = retriever.retrieve(query, k=5)

print("\n========== RETRIEVED CHUNKS ==========")

for i, doc in enumerate(retrieved_docs, start=1):

    print(f"\n--- CHUNK {i} ---")
    print("Source:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page"))
    print("Content:")
    print(doc.page_content)
    print("-" * 60)
