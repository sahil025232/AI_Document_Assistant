
# 📚 AI Document Assistant

An AI-powered document question-answering application built using **Retrieval-Augmented Generation (RAG)**. Users can upload PDF documents, ask questions, and receive answers based on their documents using Gemini AI.

If the requested information is not available in the uploaded documents, the application asks permission before generating an answer using general knowledge.

## 🚀 Features

- 📄 Upload multiple PDF documents.
- 🔍 Extract text from PDF files.
- ✂️ Split documents into smaller chunks.
- 🧠 Generate embeddings using Sentence Transformers.
- 🗄️ Store and search embeddings using FAISS.
- 💬 Ask questions about uploaded documents.
- 🤖 Generate contextual answers using Google Gemini.
- 🌐 Optional general-knowledge answers with user confirmation.
- 🖥️ Interactive Streamlit user interface.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | User interface |
| LangChain | RAG pipeline |
| PyPDF | PDF text extraction |
| Sentence Transformers | Embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector database |
| Google Gemini API | Answer generation |

## 🏗️ Project Architecture

```text
              PDF Upload
                   |
                   v
             PDF Ingestion
                   |
                   v
               Chunking
                   |
                   v
          Embedding Generation
                   |
                   v
             FAISS Database
                   |
                   |
User Question ----+
       |
       v
     Retrieval
       |
       v
 Relevant Document Chunks
       |
       v
   Gemini LLM
       |
       v
   Answer Check
       |
       +--------------------+
       |                    |
   Answer Found        Answer Missing
       |                    |
       v                    v
   PDF Answer       Ask User Permission
                            |
                            v
                   General Knowledge
                            |
                            v
                       Final Answer
```

## 📂 Project Structure

```text
AI_Document_Assistant/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   └── generation.py
│
├── data/
│   └── uploaded_pdfs/
│
└── vector_db/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sahil025232/AI_Document_Assistant.git
```

### 2. Navigate to the project

```bash
cd AI_Document_Assistant
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Gemini API Key

Create a `.env` file in the project root.

Add:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get your API key from Google AI Studio:

https://aistudio.google.com/apikey

**Important:** Never upload your actual `.env` file or API key to GitHub.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open at:

```text
http://localhost:8501
```

## 🧠 RAG Implementation

The project implements the following RAG stages:

1. **Ingestion:** Extract text and metadata from uploaded PDF documents.
2. **Chunking:** Divide extracted text into smaller overlapping chunks.
3. **Embedding:** Convert text chunks into numerical vector representations.
4. **Vector Storage:** Store embeddings in the FAISS vector database.
5. **Retrieval:** Retrieve relevant document chunks based on user queries.
6. **Generation:** Use Gemini to generate answers based on retrieved context.

## 🔮 Future Improvements

- Improve retrieval accuracy using similarity thresholds.
- Add reranking for better document retrieval.
- Display PDF source references and page numbers.
- Support additional document formats.
- Add conversation memory.
- Deploy the application online.

## 👨‍💻 Author

**Sahil Bhapkar**

GitHub: https://github.com/sahil025232

---
