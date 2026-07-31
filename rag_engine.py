"""
rag_engine.py
--------------
RAG pipeline built on LangChain, following the standard stack:

    Loader (PyPDFLoader / Docx2txtLoader / TextLoader)
        -> RecursiveCharacterTextSplitter (chunking)
        -> HuggingFaceEmbeddings (BAAI/bge-small-en-v1.5, local, free)
        -> FAISS (local vector database, persisted to disk)
        -> Retriever
        -> ChatGroq (Llama 3.1) + ConversationBufferMemory
        -> ConversationalRetrievalChain
"""

import os
import time
import tempfile
from typing import List, Dict, Optional

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from sentence_transformers import CrossEncoder
from groq import Groq
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

FAISS_DIR = os.path.join(os.path.dirname(__file__), "faiss_index")
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 384-dim, free, local, strong retrieval
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # free, local, ~80MB
GEN_MODEL_NAME = "llama-3.1-8b-instant"
STT_MODEL_NAME = "whisper-large-v3"  # Groq's free speech-to-text model

SYSTEM_PROMPT = """You are a precise assistant that answers questions strictly using the
provided document context. If the answer isn't in the context, say
"I couldn't find that in the uploaded documents." Be concise and mention the source
document when useful. Do not use outside knowledge."""


# --------------------------------------------------------------------------
# LOAD — pick the right LangChain loader for the file type
# --------------------------------------------------------------------------
def load_documents(file_path: str, original_name: str):
    ext = os.path.splitext(original_name)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    elif ext in (".txt", ".md"):
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()


# --------------------------------------------------------------------------
# Speech-to-text — Groq's Whisper endpoint, free tier
# --------------------------------------------------------------------------
def transcribe_audio(audio_bytes: bytes, api_key: str) -> str:
    client = Groq(api_key=api_key)
    result = client.audio.transcriptions.create(
        model=STT_MODEL_NAME,
        file=("query.wav", audio_bytes),
        response_format="text",
    )
    # response_format="text" returns a plain string in recent SDK versions;
    # older versions return an object with a .text attribute — handle both.
    return result if isinstance(result, str) else getattr(result, "text", str(result))


# --------------------------------------------------------------------------
# Embeddings — loaded once and cached across the app's lifetime
# --------------------------------------------------------------------------
_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL_NAME,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def embedding_dims() -> int:
    return len(get_embeddings().embed_query("dimension probe"))


# --------------------------------------------------------------------------
# Reranker — cross-encoder that scores (query, chunk) pairs jointly, far more
# precise than cosine similarity alone. Loaded once, reused across queries.
# --------------------------------------------------------------------------
_reranker = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL_NAME)
    return _reranker


# --------------------------------------------------------------------------
# RAGEngine — ties loading, chunking, FAISS, and the conversational chain together
# --------------------------------------------------------------------------
class RAGEngine:
    def __init__(self, groq_api_key: Optional[str] = None,
                 chunk_size: int = 800, chunk_overlap: int = 150, top_k: int = 4,
                 use_reranker: bool = True):
        self.groq_api_key = groq_api_key
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.use_reranker = use_reranker

        self.vectorstore: Optional[FAISS] = None
        self._load_existing_index()

    # ---- persistence ----
    def _load_existing_index(self):
        if os.path.exists(FAISS_DIR):
            try:
                self.vectorstore = FAISS.load_local(
                    FAISS_DIR, get_embeddings(), allow_dangerous_deserialization=True
                )
            except Exception:
                self.vectorstore = None

    def _save_index(self):
        if self.vectorstore is not None:
            self.vectorstore.save_local(FAISS_DIR)

    # ---- ingestion ----
    def ingest(self, uploaded_file_bytes: bytes, filename: str) -> int:
        suffix = os.path.splitext(filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file_bytes)
            tmp_path = tmp.name

        try:
            docs = load_documents(tmp_path, filename)
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
            )
            chunks = splitter.split_documents(docs)
            for c in chunks:
                c.metadata["source"] = filename

            if not chunks:
                return 0

            if self.vectorstore is None:
                self.vectorstore = FAISS.from_documents(chunks, get_embeddings())
            else:
                self.vectorstore.add_documents(chunks)
            self._save_index()
            return len(chunks)
        finally:
            os.unlink(tmp_path)

    # ---- retrieval + generation ----
    def ask(self, query: str, history: Optional[List[Dict]] = None) -> Dict:
        """
        history: list of {"role": "user"|"assistant", "content": str}, most-recent-last.

        Two-stage retrieval:
          1. FAISS cosine similarity pulls a broad candidate pool (top_k * 4).
             Fast, but embeddings compress meaning into a fixed vector, so the
             ranking can be approximate.
          2. A cross-encoder reranker scores each (query, chunk) pair jointly
             — much more precise — and we keep only the best top_k after that.

        This is the standard two-stage pattern used in production RAG systems.

        Retrieval + generation done manually here (LangChain's old
        ConversationalRetrievalChain/ConversationBufferMemory were removed in
        LangChain 1.x) — this keeps full control and is easy to explain in an
        interview: retrieve -> rerank -> build context -> pass to the LLM.
        """
        if not self.groq_api_key:
            raise ValueError("Groq API key not configured.")
        if self.vectorstore is None:
            raise ValueError("No documents indexed yet.")

        candidate_k = self.top_k * 4 if self.use_reranker else self.top_k
        candidates = self.vectorstore.similarity_search_with_score(query, k=candidate_k)

        if self.use_reranker and candidates:
            pairs = [[query, d.page_content] for d, _ in candidates]
            rerank_scores = get_reranker().predict(pairs)
            ranked = sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True)
            top = ranked[: self.top_k]
            sources = [
                {
                    "source": d.metadata.get("source", "unknown"),
                    "text": d.page_content,
                    "score": float(1 / (1 + vec_score)),
                    "rerank_score": float(r_score),
                }
                for (d, vec_score), r_score in top
            ]
        else:
            top = candidates[: self.top_k]
            sources = [
                {"source": d.metadata.get("source", "unknown"), "text": d.page_content,
                 "score": float(1 / (1 + score)), "rerank_score": None}
                for d, score in top
            ]

        context = "\n\n".join(f"[Source: {s['source']}]\n{s['text']}" for s in sources) or "No relevant context found."

        llm = ChatGroq(model=GEN_MODEL_NAME, api_key=self.groq_api_key, temperature=0.2)

        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in (history or [])[-6:]:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))
        messages.append(HumanMessage(content=f"CONTEXT:\n{context}\n\nQUESTION: {query}"))

        t0 = time.time()
        response = llm.invoke(messages)
        latency_ms = int((time.time() - t0) * 1000)

        return {"answer": response.content, "sources": sources, "latency_ms": latency_ms}

    def reset(self):
        self.vectorstore = None
        import shutil
        if os.path.exists(FAISS_DIR):
            shutil.rmtree(FAISS_DIR)
