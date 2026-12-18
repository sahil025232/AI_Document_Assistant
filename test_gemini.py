
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Get API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

# Send a test question
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain RAG in simple words."
)

print("\nGemini Response:")
print(response.text)
