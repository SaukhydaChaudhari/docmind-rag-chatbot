# 🤖 DocMind — RAG Chatbot (LangChain + FAISS + Groq)

A single-process Streamlit app implementing the standard free RAG stack:
LangChain for orchestration, FAISS as the vector database, HuggingFace
embeddings, a cross-encoder reranker, and Groq's Llama 3.1 for generation —
with a live dashboard, question history, voice input, and settings tab, all
in an animated black/orange UI.

## Tech stack

| Layer | Choice |
|---|---|
| Frontend | Streamlit |
| RAG Framework | LangChain (`langchain-community`, `langchain-huggingface`, `langchain-groq`) |
| Document Loaders | `PyPDFLoader`, `Docx2txtLoader`, `TextLoader` |
| Chunking | `RecursiveCharacterTextSplitter` |
| Embedding Model | `BAAI/bge-small-en-v1.5` (local, free, 384-dim) |
| Vector Database | **FAISS**, persisted to disk (`faiss_index/`) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` — two-stage retrieval precision boost |
| LLM Provider | **Groq API** (free tier) — `llama-3.1-8b-instant` |
| Speech-to-Text | Groq Whisper (`whisper-large-v3`) — powers voice input |
| Conversation Memory | Manual chat-history-aware prompting, persisted in SQLite |
| Database | SQLite (`docmind.db`) — documents, full chat history, stats |

> **Why manual memory instead of `ConversationBufferMemory`/`ConversationalRetrievalChain`?**
> Those classes were removed in LangChain 1.x. This project retrieves context
> and builds the message list by hand instead — same effect, but works on the
> current library, and it's arguably a better interview talking point since
> you can explain exactly how history + retrieved context get combined.

## Setup — one terminal

```bash
python -m venv venv

# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Get a free Groq key at **https://console.groq.com/keys**, then create a file
named `.env` in this folder with:
```
GROQ_API_KEY=gsk_your_real_key_here
```

Run:
```bash
streamlit run app.py
```

First upload/question triggers a one-time download of the embedding model
(~130MB) and reranker model (~80MB) from HuggingFace — needs internet, only
happens once.

## Using it

1. Open the URL Streamlit prints (usually `http://localhost:8501`)
2. If `.env` has your key, the sidebar shows "✅ Groq connected" immediately
3. Upload `sample_docs/company_handbook.txt` (or your own PDF/DOCX/TXT) and click **Process document** — watch the animated status steps (load → chunk → embed → index), then confetti on success
4. Ask a question by typing, or expand **🎤 Ask by voice instead** to record one — it's transcribed via Groq Whisper and answered the same way as typed text
5. Use the sidebar nav buttons to switch views:
   - **💬 Chat** — ask questions, see cited sources with relevance bars per answer
   - **📊 Dashboard** — live document/chunk/question counts, chunks-per-document chart, pipeline diagram
   - **🕘 History** — every question you've asked this session, with export to `.txt`
   - **⚙️ Settings** — chunk size / overlap / top-k sliders, reranker on/off toggle, model info, reset button

## Project structure

```
rag-langchain/
├── app.py              # Streamlit UI — nav, chat, dashboard, history, settings
├── rag_engine.py         # LangChain pipeline: load, chunk, embed, FAISS, rerank, Groq
├── db.py                 # SQLite persistence — documents, messages, stats
├── requirements.txt
├── .env                   # you create this — holds GROQ_API_KEY
├── sample_docs/
└── docmind.db, faiss_index/   # created automatically on first run
```

## Talking points for interviews

- **Why FAISS over ChromaDB/Pinecone?** Completely free, runs entirely
  locally with no server process, and is what most "free RAG stack"
  references recommend for a learning/demo project.
- **Why `bge-small-en-v1.5`?** Strong retrieval performance for its size
  (~130MB) relative to `all-MiniLM-L6-v2`, still fast enough to run on CPU.
- **Why add a reranker?** Vector similarity compresses meaning into a fixed
  embedding, so the top-k by cosine similarity is only approximate. The
  cross-encoder reads the query and each candidate chunk together and scores
  relevance far more precisely — a standard two-stage pattern in production
  RAG systems (retrieve broad, rerank precise).
- **Why SQLite instead of just `st.session_state`?** Chat history and
  document metadata survive an app restart, not just a page refresh — closer
  to how a real product would persist data.
- **How does multi-turn context work?** Each turn, the last 6 messages from
  SQLite are converted to LangChain message objects (`HumanMessage`/`AIMessage`)
  and prepended to the prompt alongside the newly retrieved context chunks.
- **How does voice input work?** Audio is recorded in the browser via
  `st.audio_input`, sent to Groq's Whisper endpoint for transcription, and the
  resulting text is fed through the exact same retrieval-and-rerank pipeline
  as typed questions — voice is just an alternate entry point, not a separate
  code path.
- **How would you scale this?** Swap FAISS for a managed vector DB if you
  need multi-user concurrent writes, move SQLite to Postgres, and put the
  embedding step behind a queue/worker if ingesting many large documents.

## Troubleshooting

- **Slow first upload/question**: that's the one-time embedding + reranker
  model download — subsequent uploads and questions are fast.
- **`ModuleNotFoundError`**: your venv isn't activated — check for `(venv)`
  in your terminal prompt.
- **Groq errors**: double-check the key in `.env` starts with `gsk_` and has
  no extra spaces or quotes, and that you restarted Streamlit after adding it.
- **"No documents indexed yet"**: click **Process document** after selecting
  a file — selecting alone doesn't index it.
- **Voice input not transcribing**: check your browser granted microphone
  permission, and that your Groq key is set (voice uses the same key as chat).
