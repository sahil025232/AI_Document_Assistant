
from src.retrieval import RetrievalPipeline
from src.generation import GenerationPipeline


# Initialize pipelines
retriever = RetrievalPipeline()
generator = GenerationPipeline()


# Test questions
test_questions = [
    "What is Machine Learning?",
    "What is supervised learning?",
    "What is unsupervised learning?",
    "What is reinforcement learning?",
    "What is the difference between classification and regression?",
    "What is the purpose of training, validation, and test datasets?"
]


# Evaluate each question
for i, query in enumerate(test_questions, start=1):

    print("\n" + "=" * 60)
    print(f"TEST QUESTION {i}: {query}")

    retrieved_docs = retriever.retrieve(query, k=5)

    answer = generator.generate_answer(
        query,
        retrieved_docs
    )

    print("\nFINAL ANSWER:")
    print(answer)

    print("=" * 60)
