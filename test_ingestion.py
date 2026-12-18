
from src.ingestion import load_all_pdfs

documents = load_all_pdfs()

print("\nFirst document content:")
print(documents[0].page_content[:1000])

print("\nMetadata:")
print(documents[0].metadata)
