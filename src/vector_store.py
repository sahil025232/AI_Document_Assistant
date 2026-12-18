
import os
from langchain_community.vectorstores import FAISS


class VectorStoreManager:

    def __init__(self, embedding_manager):
        self.embedding_manager = embedding_manager
        self.vector_store = None

    def create_vector_store(self, chunks, embeddings):

        texts = [chunk.page_content for chunk in chunks]

        # Pair each text with its already-generated embedding
        text_embeddings = list(zip(
            texts,
            embeddings.tolist()
        ))

        # Preserve document metadata
        metadatas = [chunk.metadata for chunk in chunks]

        self.vector_store = FAISS.from_embeddings(
            text_embeddings=text_embeddings,
            embedding=self.embedding_manager,
            metadatas=metadatas
        )

        print("FAISS vector database created!")
        print("Total vectors stored:", len(chunks))

        return self.vector_store

    def save_vector_store(self, folder_path="vector_db"):

        if self.vector_store is None:
            raise ValueError("Vector store is not initialized!")

        os.makedirs(folder_path, exist_ok=True)

        self.vector_store.save_local(folder_path)

        print("Vector database saved successfully!")

    def load_vector_store(self, folder_path="vector_db"):

        self.vector_store = FAISS.load_local(
            folder_path,
            self.embedding_manager,
            allow_dangerous_deserialization=True
        )

        print("Vector database loaded successfully!")

        return self.vector_store

    def search(self, query, k=3):

        if self.vector_store is None:
            raise ValueError("Vector store is not initialized!")

        results = self.vector_store.similarity_search(
            query,
            k=k
        )

        return results

    # Search with similarity scores
    def search_with_scores(self, query, k=5):

        if self.vector_store is None:
            raise ValueError("Vector store is not initialized!")

        results = self.vector_store.similarity_search_with_score(
            query,
            k=k
        )

        return results
