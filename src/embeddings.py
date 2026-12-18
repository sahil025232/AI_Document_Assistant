
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings


class EmbeddingManager(Embeddings):

    def __init__(self, model_name="all-MiniLM-L6-v2"):

        self.model_name = model_name

        print("Loading embedding model:", self.model_name)

        self.model = SentenceTransformer(self.model_name)

        print("Embedding model loaded successfully!")

    # Generate embeddings for document chunks
    def generate_embeddings(self, chunks):

        texts = [chunk.page_content for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        print("\nEmbedding generation completed!")
        print("Total embeddings:", len(embeddings))
        print("Embedding dimensions:", embeddings.shape[1])
        print("Embedding shape:", embeddings.shape)

        return embeddings

    # LangChain method: Embed multiple documents
    def embed_documents(self, texts):

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True
        )

        return embeddings.tolist()

    # LangChain method: Embed a user query
    def embed_query(self, text):

        embedding = self.model.encode(
            [text],
            convert_to_numpy=True
        )[0]

        return embedding.tolist()
