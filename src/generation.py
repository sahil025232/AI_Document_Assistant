
import os
from dotenv import load_dotenv
from google import genai


UNAVAILABLE_MESSAGE = (
    "The information is not available in the uploaded documents."
)


class GenerationPipeline:

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "Gemini API key not found! Check your .env file."
            )

        self.client = genai.Client(api_key=api_key)

        self.model_name = "gemini-3.5-flash-lite"

        print("Gemini generation pipeline initialized!")

    # ==========================================
    # PDF-BASED ANSWER GENERATION
    # ==========================================

    def generate_answer(self, query, retrieved_documents):

        if not retrieved_documents:
            return UNAVAILABLE_MESSAGE

        # Prepare document context
        context_parts = []

        for i, doc in enumerate(retrieved_documents):

            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "Unknown")

            context_parts.append(
                f"""
DOCUMENT CHUNK {i + 1}

Source: {source}
Page: {page}

Content:
{doc.page_content}
"""
            )

        context = "\n\n".join(context_parts)

        # Prompt for document-based answering
        prompt = f"""
You are an accurate AI Document Assistant.

Your task is to answer the user's question using ONLY
the provided document context.

STRICT RULES:

1. Use only information available in the document context.
2. Do not use outside knowledge.
3. Do not make assumptions or invent facts.
4. Answer the complete question when the context supports it.
5. Use simple and clear language.
6. Use bullet points when appropriate.
7. For comparisons, use a structured comparison.
8. Mention the source PDF and page number for factual information.
9. If the context is irrelevant or does not contain
   enough information to answer the question, respond
   with exactly this sentence:

{UNAVAILABLE_MESSAGE}

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}

Provide a clear, accurate answer.
"""

        # Call Gemini
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )

        # Check response
        if response is None:
            raise RuntimeError(
                "Gemini returned an empty response object."
            )

        # Extract response text
        try:
            answer = response.text
        except Exception:
            answer = None

        # Check if response text is missing
        if not answer:

            print("\n========== GEMINI DEBUG ==========")

            print("Response:", response)

            print(
                "Prompt feedback:",
                getattr(response, "prompt_feedback", None)
            )

            candidates = getattr(response, "candidates", None)

            if candidates:
                for candidate in candidates:
                    print(
                        "Finish reason:",
                        getattr(candidate, "finish_reason", None)
                    )

            print("==================================\n")

            raise RuntimeError(
                "Gemini did not return answer text. "
                "Check the terminal for response details."
            )

        answer = answer.strip()

        if not answer:
            raise RuntimeError(
                "Gemini returned an empty answer."
            )

        return answer

    # ==========================================
    # GENERAL KNOWLEDGE ANSWER GENERATION
    # ==========================================

    def generate_general_answer(self, query):

        prompt = f"""
You are a helpful AI assistant.

The user has given permission to answer using
general knowledge instead of their uploaded PDFs.

Instructions:

1. Answer accurately using your general knowledge.
2. Use simple and clear language.
3. Explain important points.
4. Use bullet points where useful.
5. Do not claim that the answer came from uploaded PDFs.
6. Mention uncertainty when necessary.

USER QUESTION:
{query}

Provide a clear answer.
"""

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )

        if response is None or not response.text:
            raise RuntimeError(
                "Gemini did not return a general-knowledge answer."
            )

        return response.text.strip()
