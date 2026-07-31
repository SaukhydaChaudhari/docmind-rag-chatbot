"""
app.py — DocMind: LangChain + FAISS + Groq RAG chatbot, single Streamlit app.
Animated black/orange UI: typing effect, live pipeline progress, floating
background orbs, glowing hover states.

Run:
    streamlit run app.py
"""

import os
import time
import uuid
import hashlib

import streamlit as st
from dotenv import load_dotenv

import db
from rag_engine import RAGEngine, embedding_dims, EMBED_MODEL_NAME, GEN_MODEL_NAME, RERANK_MODEL_NAME, transcribe_audio

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

st.set_page_config(page_title="DocMind — RAG Chatbot", page_icon="🤖", layout="wide")

# ============================================================================
# THEME — black / orange, animated everything
# ============================================================================
st.markdown("""
<style>
    .stApp { background-color: #0a0a0a; overflow-x: hidden; }
    section[data-testid="stSidebar"] {
        background-color: #141210; border-right: 1px solid #2e2620;
    }
    #MainMenu, footer, header { visibility: hidden; }

    /* ---------- floating background orbs ---------- */
    @keyframes float1 {
        0%, 100% { transform: translate(0, 0) scale(1); }
        50% { transform: translate(40px, -50px) scale(1.15); }
    }
    @keyframes float2 {
        0%, 100% { transform: translate(0, 0) scale(1); }
        50% { transform: translate(-60px, 40px) scale(1.1); }
    }
    .orb {
        position: fixed; border-radius: 50%; filter: blur(90px);
        opacity: 0.16; pointer-events: none; z-index: 0;
    }
    .orb1 {
        width: 420px; height: 420px; top: -120px; left: -100px;
        background: #f97316; animation: float1 12s ease-in-out infinite;
    }
    .orb2 {
        width: 380px; height: 380px; bottom: -140px; right: -80px;
        background: #fbbf24; animation: float2 14s ease-in-out infinite;
    }

    /* ---------- glow / pulse ---------- */
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 0px rgba(249,115,22,0.0); }
        50% { box-shadow: 0 0 28px rgba(249,115,22,0.6); }
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pop {
        0% { transform: scale(0.6); opacity: 0; }
        60% { transform: scale(1.15); }
        100% { transform: scale(1); opacity: 1; }
    }
    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }

    .logo-badge {
        width: 54px; height: 54px; border-radius: 16px;
        background: linear-gradient(135deg, #f97316, #fbbf24);
        display: flex; align-items: center; justify-content: center;
        font-size: 26px; animation: glow 2.4s ease-in-out infinite;
    }
    .brand-title {
        font-size: 2.6rem; font-weight: 800; line-height: 1;
        background: linear-gradient(90deg, #f97316, #fbbf24, #f97316);
        background-size: 200% auto;
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        animation: shimmer 4s linear infinite;
    }
    .brand-sub { color: #9a938a; font-size: 0.85rem; margin-top: 4px; }

    /* ---------- glass stat cards ---------- */
    .stat-card {
        background: rgba(20, 18, 16, 0.75);
        border: 1px solid #2e2620; border-radius: 14px;
        padding: 16px 18px; backdrop-filter: blur(6px);
        animation: fadeInUp 0.5s ease both;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-3px);
        border-color: #f97316;
        box-shadow: 0 8px 24px -8px rgba(249,115,22,0.35);
    }
    .stat-num {
        font-size: 1.8rem; font-weight: 800; color: #f5f0ea;
    }
    .stat-label { font-size: 0.72rem; color: #9a938a; text-transform: uppercase; letter-spacing: 0.05em; }

    /* ---------- chat ---------- */
    div[data-testid="stChatMessage"] {
        border-radius: 14px; animation: fadeInUp 0.35s ease both;
    }
    .source-chip {
        display: inline-block; background: #1c1814; color: #fb923c;
        border: 1px solid #2e2620; border-radius: 999px; padding: 2px 10px;
        font-size: 0.72rem; margin-right: 6px;
    }
    .rerank-badge {
        display: inline-block; background: rgba(34,197,94,0.12); color: #22c55e;
        border: 1px solid rgba(34,197,94,0.3); border-radius: 999px; padding: 2px 10px;
        font-size: 0.68rem; margin-left: 6px;
    }
    .rel-track { height: 5px; background: #2e2620; border-radius: 999px; overflow: hidden; margin: 4px 0 8px; }
    .rel-fill { height: 100%; background: linear-gradient(90deg, #f97316, #22c55e); border-radius: 999px; }

    /* ---------- nav buttons ---------- */
    .navbtn button {
        border-radius: 10px !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    .navbtn button:hover {
        transform: translateX(3px);
    }
    div[data-testid="stSidebar"] button[kind="primary"] {
        animation: glow 2.4s ease-in-out infinite;
    }

    /* ---------- live pipeline widget ---------- */
    .pipe-wrap {
        background: #141210; border: 1px solid #2e2620; border-radius: 12px;
        padding: 14px 16px; margin-top: 8px; animation: fadeInUp 0.3s ease both;
    }
    .pipe-file { font-size: 0.75rem; color: #9a938a; margin-bottom: 10px; font-family: monospace; }
    .pipe-track { height: 6px; background: #2e2620; border-radius: 999px; overflow: hidden; margin-bottom: 12px; }
    .pipe-fill {
        height: 100%; border-radius: 999px;
        background: linear-gradient(90deg, #f97316, #fbbf24);
        transition: width 0.4s ease;
    }
    .pipe-step { display: flex; align-items: center; gap: 8px; font-size: 0.8rem; margin-bottom: 6px; }
    .pipe-icon { width: 16px; text-align: center; }
    .pipe-done { color: #22c55e; animation: pop 0.35s ease; }
    .pipe-active { color: #fb923c; }
    .pipe-pending { color: #5a534b; }

    /* ---------- typing cursor ---------- */
    .cursor { animation: blink 0.9s step-end infinite; color: #fb923c; }
    @keyframes blink { 50% { opacity: 0; } }
</style>

<div class="orb orb1"></div>
<div class="orb orb2"></div>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE bootstrap
# ============================================================================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "view" not in st.session_state:
    st.session_state.view = "chat"
if "chunk_size" not in st.session_state:
    st.session_state.chunk_size = 800
if "overlap" not in st.session_state:
    st.session_state.overlap = 150
if "top_k" not in st.session_state:
    st.session_state.top_k = 4
if "use_reranker" not in st.session_state:
    st.session_state.use_reranker = True
if "groq_key" not in st.session_state:
    st.session_state.groq_key = os.getenv("GROQ_API_KEY", "")

if "engine" not in st.session_state:
    st.session_state.engine = RAGEngine(
        groq_api_key=st.session_state.groq_key or None,
        chunk_size=st.session_state.chunk_size,
        chunk_overlap=st.session_state.overlap,
        top_k=st.session_state.top_k,
        use_reranker=st.session_state.use_reranker,
    )

engine: RAGEngine = st.session_state.engine
engine.groq_api_key = st.session_state.groq_key or None
engine.chunk_size = st.session_state.chunk_size
engine.chunk_overlap = st.session_state.overlap
engine.top_k = st.session_state.top_k
engine.use_reranker = st.session_state.use_reranker

sid = st.session_state.session_id


# ============================================================================
# Animated pipeline widget — renders into a placeholder, called repeatedly
# to fake live progress as each stage happens.
# ============================================================================
PIPE_STEPS = [
    ("load", "📄", "Loading document"),
    ("chunk", "✂️", "Splitting into chunks"),
    ("embed", "🧬", f"Generating embeddings ({EMBED_MODEL_NAME})"),
    ("index", "📦", "Indexing in FAISS"),
]


def render_pipeline(placeholder, filename: str, active_key: str):
    keys = [k for k, _, _ in PIPE_STEPS]
    active_idx = keys.index(active_key) if active_key in keys else len(keys)
    pct = int(((active_idx) / len(keys)) * 100) if active_key != "done" else 100
    if active_key == "done":
        active_idx = len(keys)

    rows = ""
    for i, (key, icon, label) in enumerate(PIPE_STEPS):
        if i < active_idx or active_key == "done":
            cls, mark = "pipe-done", "✓"
        elif i == active_idx:
            cls, mark = "pipe-active", icon
        else:
            cls, mark = "pipe-pending", "○"
        rows += f'<div class="pipe-step {cls}"><span class="pipe-icon">{mark}</span>{label}</div>'

    html = f"""
    <div class="pipe-wrap">
        <div class="pipe-file">{filename}</div>
        <div class="pipe-track"><div class="pipe-fill" style="width:{pct}%;"></div></div>
        {rows}
    </div>
    """
    placeholder.markdown(html, unsafe_allow_html=True)


def type_out(placeholder, text: str, chunk_words: int = 3, delay: float = 0.02):
    """Word-by-word streaming reveal, ChatGPT-style, with a blinking cursor."""
    words = text.split(" ")
    shown = ""
    for i in range(0, len(words), chunk_words):
        shown += " ".join(words[i:i + chunk_words]) + " "
        placeholder.markdown(shown + '<span class="cursor">▌</span>', unsafe_allow_html=True)
        time.sleep(delay)
    placeholder.markdown(shown.strip())


def render_sources(sources):
    for s in sources:
        badge = ""
        if s.get("rerank_score") is not None:
            # normalize the raw cross-encoder logit into a rough 0-100% bar
            pct = max(0, min(100, int((s["rerank_score"] + 5) / 10 * 100)))
            badge = '<span class="rerank-badge">↻ reranked</span>'
        else:
            pct = int(s.get("score", 0) * 100)
        st.markdown(
            f'<span class="source-chip">{s["source"]}</span>{badge}',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="rel-track"><div class="rel-fill" style="width:{pct}%;"></div></div>',
            unsafe_allow_html=True,
        )
        st.caption(s["text"][:280] + ("..." if len(s["text"]) > 280 else ""))


# ============================================================================
# SIDEBAR — logo, upload, connection status
# ============================================================================
with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">'
        '<div class="logo-badge">🤖</div>'
        '<span style="font-size:1.6rem;font-weight:800;'
        'background:linear-gradient(90deg,#f97316,#fbbf24);-webkit-background-clip:text;'
        '-webkit-text-fill-color:transparent;">DocMind</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("AI-powered document intelligence")
    st.markdown("---")

    if not st.session_state.groq_key:
        st.warning("No Groq key found in `.env`.")
        key_input = st.text_input("Groq API key (session only)", type="password")
        if key_input:
            st.session_state.groq_key = key_input
            st.rerun()
    else:
        st.success("✅ Groq connected")

    st.markdown("---")
    st.markdown("**📤 Upload document**")
    uploaded = st.file_uploader(
        "PDF, DOCX, or TXT", type=["pdf", "docx", "txt", "md"], label_visibility="collapsed"
    )

    if uploaded and st.button("Process document", use_container_width=True, type="primary"):
        pipe_placeholder = st.empty()

        render_pipeline(pipe_placeholder, uploaded.name, "load")
        time.sleep(0.45)
        render_pipeline(pipe_placeholder, uploaded.name, "chunk")
        time.sleep(0.45)
        render_pipeline(pipe_placeholder, uploaded.name, "embed")

        num_chunks = engine.ingest(uploaded.getvalue(), uploaded.name)

        render_pipeline(pipe_placeholder, uploaded.name, "index")
        time.sleep(0.35)
        render_pipeline(pipe_placeholder, uploaded.name, "done")

        db.add_document(uploaded.name, num_chunks)
        st.toast(f"Indexed {uploaded.name} — {num_chunks} chunks", icon="✅")
        st.balloons()
        time.sleep(1.0)
        st.rerun()

    st.markdown("---")
    st.markdown("**Navigate**")
    nav_items = [("chat", "💬 Chat"), ("dashboard", "📊 Dashboard"), ("history", "🕘 History"), ("settings", "⚙️ Settings")]
    for key, label in nav_items:
        st.markdown('<div class="navbtn">', unsafe_allow_html=True)
        if st.button(label, use_container_width=True,
                     type="primary" if st.session_state.view == key else "secondary"):
            st.session_state.view = key
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================================
# HEADER
# ============================================================================
h1, h2 = st.columns([1, 8])
with h1:
    st.markdown('<div class="logo-badge">🤖</div>', unsafe_allow_html=True)
with h2:
    st.markdown('<div class="brand-title">DocMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Retrieval-augmented document intelligence · LangChain + FAISS + Groq</div>', unsafe_allow_html=True)

st.write("")

stats = db.get_stats(sid)


# ============================================================================
# VIEW: CHAT
# ============================================================================
def render_chat():
    if stats["num_chunks"] == 0:
        st.info("👋 Upload a document in the sidebar and click **Process document** to get started.")

    for m in db.get_messages(sid):
        with st.chat_message("user" if m["role"] == "user" else "assistant", avatar="🧑" if m["role"] == "user" else "🤖"):
            st.markdown(m["content"])
            if m["sources"]:
                with st.expander(f"📚 {len(m['sources'])} source(s)"):
                    render_sources(m["sources"])

    voice_query = None
    with st.expander("🎤 Ask by voice instead", expanded=False):
        audio_value = st.audio_input("Record your question", label_visibility="collapsed")
        if audio_value is not None:
            audio_bytes = audio_value.getvalue()
            audio_hash = hashlib.md5(audio_bytes).hexdigest()
            if st.session_state.get("last_audio_hash") != audio_hash:
                st.session_state.last_audio_hash = audio_hash
                if not st.session_state.groq_key:
                    st.error("Add your Groq API key first to use voice input.")
                else:
                    with st.spinner("🎙️ Transcribing (Groq Whisper)..."):
                        try:
                            transcript = transcribe_audio(audio_bytes, st.session_state.groq_key).strip()
                        except Exception as e:
                            st.error(f"Transcription failed: {e}")
                            transcript = None
                    if transcript:
                        st.session_state.pending_voice_query = transcript
                        st.success(f'Heard: "{transcript}"')

    typed_query = st.chat_input(
        "Ask a question about your documents..."
        if stats["num_chunks"] > 0 and st.session_state.groq_key
        else "Set up your Groq key + upload a document first..."
    )

    query = typed_query
    if not query and st.session_state.get("pending_voice_query"):
        query = st.session_state.pop("pending_voice_query")

    if query:
        if not st.session_state.groq_key:
            st.error("Add your Groq API key in the sidebar first.")
            return
        if stats["num_chunks"] == 0:
            st.error("Upload and process a document first.")
            return

        db.add_message(sid, "user", query)
        with st.chat_message("user", avatar="🧑"):
            st.markdown(query)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Retrieving relevant chunks..."):
                try:
                    prior_history = db.get_messages(sid)[:-1]  # exclude the message we just added
                    result = engine.ask(query, history=prior_history)
                except Exception as e:
                    st.error(str(e))
                    return

            answer_placeholder = st.empty()
            type_out(answer_placeholder, result["answer"])

            if result["sources"]:
                with st.expander(f"📚 {len(result['sources'])} source(s)"):
                    render_sources(result["sources"])
            st.caption(f"⏱ {result['latency_ms']}ms")

        db.add_message(sid, "assistant", result["answer"], sources=result["sources"], latency_ms=result["latency_ms"])
        st.rerun()


# ============================================================================
# VIEW: DASHBOARD
# ============================================================================
def render_dashboard():
    st.markdown("### 📊 Live Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    for col, num, label, icon in [
        (c1, stats["num_documents"], "Documents", "📁"),
        (c2, stats["num_chunks"], "Chunks Indexed", "🧩"),
        (c3, stats["questions_asked"], "Questions Asked", "💬"),
        (c4, embedding_dims() if stats["num_chunks"] else 384, "Embedding Dims", "🧬"),
    ]:
        with col:
            st.markdown(
                f'<div class="stat-card"><div style="font-size:1.1rem;margin-bottom:4px;">{icon}</div>'
                f'<div class="stat-num">{num}</div>'
                f'<div class="stat-label">{label}</div></div>', unsafe_allow_html=True
            )

    st.write("")
    st.markdown("#### Chunks per document")
    if stats["documents"]:
        chart_data = {d["name"]: d["chunks"] for d in stats["documents"]}
        st.bar_chart(chart_data)
    else:
        st.caption("No documents indexed yet.")

    st.write("")
    st.markdown("#### Pipeline")
    rerank_stage = f"→ `Rerank ({RERANK_MODEL_NAME})` " if st.session_state.use_reranker else ""
    st.markdown(
        "`Load` → `Chunk (RecursiveCharacterTextSplitter)` → "
        f"`Embed ({EMBED_MODEL_NAME})` → `Store (FAISS)` → `Retrieve` "
        f"{rerank_stage}→ `Generate ({GEN_MODEL_NAME})`"
    )


# ============================================================================
# VIEW: HISTORY
# ============================================================================
def render_history():
    st.markdown("### 🕘 Question History")
    questions = db.get_question_history(sid)
    if not questions:
        st.caption("No questions asked yet.")
    else:
        for q in reversed(questions):
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(q["timestamp"]))
            st.markdown(
                f'<div class="stat-card" style="margin-bottom:10px;">'
                f'<strong>{q["content"]}</strong><br>'
                f'<span class="stat-label">{ts}</span></div>',
                unsafe_allow_html=True,
            )

    if questions:
        transcript = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in db.get_messages(sid)
        )
        st.download_button(
            "⬇️ Export full conversation (.txt)",
            data=transcript,
            file_name="docmind-chat.txt",
            use_container_width=True,
        )


# ============================================================================
# VIEW: SETTINGS
# ============================================================================
def render_settings():
    st.markdown("### ⚙️ Settings")

    st.markdown("**Pipeline parameters** (apply to the next document you upload / next question)")
    st.session_state.chunk_size = st.slider("Chunk size", 200, 2000, st.session_state.chunk_size, 100)
    st.session_state.overlap = st.slider("Chunk overlap", 0, 500, st.session_state.overlap, 50)
    st.session_state.top_k = st.slider("Top-K retrieval", 1, 10, st.session_state.top_k, 1)
    st.session_state.use_reranker = st.toggle(
        "Enable cross-encoder reranking",
        value=st.session_state.use_reranker,
        help="Retrieves a wider candidate pool via FAISS, then re-scores each "
             "candidate with a cross-encoder for much more precise ranking.",
    )

    st.write("")
    st.markdown("**Model configuration**")
    st.text_input("Embedding model", value=EMBED_MODEL_NAME, disabled=True)
    st.text_input("Reranker model", value=RERANK_MODEL_NAME if st.session_state.use_reranker else "disabled", disabled=True)
    st.text_input("LLM (Groq)", value=GEN_MODEL_NAME, disabled=True)

    st.write("")
    st.markdown("**Danger zone**")
    if st.button("🗑️ Reset everything (documents + chat)", type="secondary"):
        engine.reset()
        db.reset_all()
        st.session_state.session_id = str(uuid.uuid4())
        st.success("Everything reset.")
        time.sleep(0.6)
        st.rerun()


# ============================================================================
# ROUTER
# ============================================================================
{
    "chat": render_chat,
    "dashboard": render_dashboard,
    "history": render_history,
    "settings": render_settings,
}[st.session_state.view]()
