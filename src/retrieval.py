
from src.embeddings import EmbeddingManager
from src.vector_store import VectorStoreManager


class RetrievalPipeline:

    def __init__(self, db_path="vector_db/faiss_index"):

        self.embedding_manager = EmbeddingManager()

        self.vector_manager = VectorStoreManager(
            self.embedding_manager
        )

        self.vector_manager.load_vector_store(db_path)

        print("Retrieval pipeline initialized!")

    def retrieve(self, query, k=5):

        results = self.vector_manager.search_with_scores(
            query,
            k=k
        )

        retrieved_docs = []

        print("\nRetrieval Scores:")

        for doc, score in results:

            print("Distance:", round(float(score), 4))

            retrieved_docs.append(doc)

        return retrieved_docs
