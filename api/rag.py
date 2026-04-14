import os
import tempfile
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.memory import ConversationBufferWindowMemory
from fastapi import UploadFile

from api.llm_provider import get_llm
from api.models import SourceChunk

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_data")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

_embeddings = None
_vectorstore = None
_memories: dict[str, ConversationBufferWindowMemory] = {}


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=get_embeddings(),
            collection_name="docmind",
        )
    return _vectorstore


def get_memory(session_id: str) -> ConversationBufferWindowMemory:
    if session_id not in _memories:
        _memories[session_id] = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            k=10,
        )
    return _memories[session_id]


async def ingest_document(file: UploadFile) -> tuple[str, int]:
    suffix = Path(file.filename).suffix.lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif suffix in (".txt", ".md"):
            loader = TextLoader(tmp_path, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = file.filename

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=300,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)

        vectorstore = get_vectorstore()
        vectorstore.add_documents(chunks)

        return file.filename, len(chunks)
    finally:
        os.unlink(tmp_path)


QA_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful document assistant. Answer the user's question based on the provided context from the document.
Use ALL the context provided to give a thorough answer. If the context contains relevant information, use it — do not say there is not enough context unless the context truly has no relevant information at all.

If the answer spans multiple sections, synthesize the information into a complete response.

Chat History:
{chat_history}

Context from document:
{context}

Question: {question}

Answer:"""
)


def ask_question(question: str, session_id: str) -> tuple[str, list[SourceChunk]]:
    vectorstore = get_vectorstore()
    memory = get_memory(session_id)
    llm = get_llm()

    retrieved_docs = vectorstore.as_retriever(
        search_kwargs={"k": 15}
    ).invoke(question)

    context = "\n\n---\n\n".join(
        f"[Page {doc.metadata.get('page', '?')+1}, Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in retrieved_docs
    )

    chat_history = memory.load_memory_variables({}).get("chat_history", [])
    history_str = "\n".join(
        f"{msg.type}: {msg.content}" for msg in chat_history
    ) if chat_history else "No previous conversation."

    chain = QA_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({
        "context": context,
        "question": question,
        "chat_history": history_str,
    })

    memory.chat_memory.add_user_message(question)
    memory.chat_memory.add_ai_message(answer)

    sources = []
    seen = set()
    for doc in retrieved_docs:
        content = doc.page_content[:300]
        if content in seen:
            continue
        seen.add(content)
        sources.append(
            SourceChunk(
                content=content,
                page=doc.metadata.get("page"),
                source=doc.metadata.get("source", "unknown"),
            )
        )

    return answer, sources
