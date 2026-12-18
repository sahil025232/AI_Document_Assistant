
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:

    def __init__(self, chunk_size=500, chunk_overlap=100):

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

    def create_chunks(self, documents):

        chunks = self.text_splitter.split_documents(documents)

        print("Total documents:", len(documents))
        print("Total chunks:", len(chunks))

        return chunks
