
import os
from langchain_community.document_loaders import PyPDFLoader


def load_all_pdfs():

    folder_path = "data/uploaded_pdfs"

    all_documents = []
    num_pdfs = 0

    for filename in os.listdir(folder_path):

        if filename.lower().endswith(".pdf"):

            pdf_path = os.path.join(folder_path, filename)

            loader = PyPDFLoader(pdf_path)

            documents = loader.load()

            all_documents.extend(documents)

            num_pdfs += 1

            print(f"Loaded: {filename}")
            print(f"Pages: {len(documents)}")

    print("\nTotal PDFs:", num_pdfs)
    print("Total pages:", len(all_documents))

    return all_documents
