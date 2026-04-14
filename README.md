# DocMind - RAG Document Q&A System

A production-ready Retrieval-Augmented Generation (RAG) system that lets users upload documents and ask questions about their content. Built with LangChain, FastAPI, and Streamlit.

## Architecture

```
User (Browser) --> Streamlit (Frontend) --> FastAPI (Backend) --> LangChain RAG Pipeline
                                                                      |
                                                          +-----------+-----------+
                                                          |           |           |
                                                     Embeddings   ChromaDB    LLM API
                                                  (HuggingFace)  (Vector DB) (Gemini/Groq)
```

### How It Works

1. **Upload** - User uploads a PDF or text file
2. **Chunk** - Document is split into overlapping 1000-character segments
3. **Embed** - Each chunk is converted to a vector using sentence-transformers
4. **Store** - Vectors are stored in ChromaDB for fast similarity search
5. **Query** - User asks a question, the 4 most relevant chunks are retrieved
6. **Generate** - LLM generates an answer using the retrieved context
7. **Cite** - Sources are shown alongside the answer

## Features

- PDF, TXT, and Markdown file support
- Conversational Q&A with chat history
- Source citations with page numbers
- Provider-agnostic LLM (Google Gemini or Groq - switchable via config)
- Session management for multiple users
- Dockerized deployment with CI/CD

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | LangChain |
| Backend | FastAPI |
| Frontend | Streamlit |
| Vector DB | ChromaDB |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| LLM | Google Gemini (primary) / Groq (fallback) |
| Deployment | Docker, Docker Compose, GitHub Actions |

## Quick Start

### Prerequisites

- Python 3.12+
- A Google Gemini API key (free at [ai.google.dev](https://ai.google.dev)) or Groq API key (free at [groq.com](https://groq.com))

### Local Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/docmind.git
cd docmind

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API key

# Start the backend
uvicorn api.main:app --reload --port 8000

# In a new terminal, start the frontend
streamlit run app.py
```

Open http://localhost:8501 in your browser.

### Docker Setup

```bash
cp .env.example .env
# Edit .env with your API key

docker-compose up --build
```

- Frontend: http://localhost:8501
- API docs: http://localhost:8000/docs

## Project Structure

```
docmind/
├── app.py                  # Streamlit frontend
├── api/
│   ├── main.py             # FastAPI endpoints
│   ├── rag.py              # LangChain RAG pipeline
│   ├── llm_provider.py     # Provider-agnostic LLM factory
│   └── models.py           # Pydantic request/response schemas
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── .github/workflows/ci.yml
```

## Switching LLM Providers

Edit your `.env` file:

```bash
# Use Google Gemini (default)
LLM_PROVIDER=gemini

# Or use Groq
LLM_PROVIDER=groq
```

No code changes needed - just update the config and restart.

## License

MIT
