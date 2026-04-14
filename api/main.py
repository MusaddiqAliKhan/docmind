from fastapi import FastAPI, UploadFile, File, HTTPException
from dotenv import load_dotenv

from api.models import QuestionRequest, AnswerResponse, UploadResponse
from api.rag import ingest_document, ask_question

load_dotenv()

app = FastAPI(
    title="DocMind API",
    description="RAG Document Q&A System",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    allowed = {".pdf", ".txt", ".md"}
    suffix = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""

    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Allowed: {', '.join(allowed)}",
        )

    filename, num_chunks = await ingest_document(file)

    return UploadResponse(
        filename=filename,
        num_chunks=num_chunks,
        message=f"Successfully processed '{filename}' into {num_chunks} chunks.",
    )


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer, sources = ask_question(request.question, request.session_id)

    return AnswerResponse(
        answer=answer,
        sources=sources,
        session_id=request.session_id,
    )
