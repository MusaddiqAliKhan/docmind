from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str
    session_id: str = "default"


class SourceChunk(BaseModel):
    content: str
    page: int | None = None
    source: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    session_id: str


class UploadResponse(BaseModel):
    filename: str
    num_chunks: int
    message: str
