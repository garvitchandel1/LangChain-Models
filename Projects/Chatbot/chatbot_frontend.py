import uuid
from typing import Optional

import streamlit as st

# ============================================================
# 🔑 SECRETS → ENV (must run before backend import)
# On Streamlit Community Cloud, secrets live in st.secrets and are NOT
# automatically exposed as environment variables. This copies them into
# os.environ so the backend can read them with os.environ[].
# Locally st.secrets is empty, so the try/except makes this a no-op.
# ============================================================
import os
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

from chatbot_backend import (
    chatbot,
    retrieve_all_threads,
    ingest_pdf,
    thread_document_metadata,
)
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# ============================================================
# 🎨 PAGE CONFIG + CUSTOM CSS
# ============================================================

st.set_page_config(
    page_title="Sage — AI Assistant",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=Lora:ital,wght@0,400;0,500;1,400&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Lora', Georgia, serif;
}

/* ── App background ── */
.stApp {
    background-color: #0e1117;
    background-image:
        radial-gradient(ellipse at 20% 0%, rgba(180,140,60,0.07) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 100%, rgba(30,60,100,0.15) 0%, transparent 60%);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #080c12 !important;
    border-right: 1px solid rgba(180,140,60,0.2);
}
[data-testid="stSidebar"] * {
    font-family: 'Lora', Georgia, serif !important;
}

/* Sidebar title */
[data-testid="stSidebar"] h1 {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 1.5rem !important;
    color: #c9a84c !important;
    letter-spacing: 0.04em;
    margin-bottom: 0.2rem;
}

/* Sidebar headers */
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: 'Playfair Display', Georgia, serif !important;
    color: #c9a84c !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(180,140,60,0.25);
    padding-bottom: 0.4rem;
    margin-top: 1.2rem !important;
}

/* Thread ID badge */
[data-testid="stSidebar"] code {
    background: rgba(180,140,60,0.1) !important;
    color: #c9a84c !important;
    border: 1px solid rgba(180,140,60,0.25) !important;
    border-radius: 4px;
    font-size: 0.65rem !important;
    padding: 1px 5px;
}

/* Sidebar buttons — thread list */
[data-testid="stSidebar"] .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(180,140,60,0.2) !important;
    color: #c8c0a8 !important;
    font-family: 'Lora', Georgia, serif !important;
    font-size: 0.82rem !important;
    border-radius: 4px !important;
    text-align: left !important;
    transition: all 0.2s ease;
    padding: 0.35rem 0.75rem !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(180,140,60,0.1) !important;
    border-color: #c9a84c !important;
    color: #c9a84c !important;
}

/* New Chat button — make it stand out */
[data-testid="stSidebar"] .stButton:first-of-type > button {
    background: rgba(180,140,60,0.12) !important;
    border: 1px solid rgba(180,140,60,0.5) !important;
    color: #c9a84c !important;
    font-family: 'Playfair Display', Georgia, serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em;
}
[data-testid="stSidebar"] .stButton:first-of-type > button:hover {
    background: rgba(180,140,60,0.22) !important;
    border-color: #c9a84c !important;
}

/* Sidebar info/success boxes */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(180,140,60,0.07) !important;
    border: 1px solid rgba(180,140,60,0.25) !important;
    border-radius: 6px;
    color: #c8c0a8 !important;
    font-size: 0.78rem !important;
}

/* File uploader */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px dashed rgba(180,140,60,0.3) !important;
    border-radius: 6px;
}

/* ── Main chat area ── */
[data-testid="stChatMessage"] {
    border-radius: 8px;
    margin-bottom: 0.5rem;
    padding: 0.75rem 1rem;
}

/* User message */
[data-testid="stChatMessage"][data-testid*="user"],
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: rgba(180,140,60,0.07) !important;
    border: 1px solid rgba(180,140,60,0.15) !important;
}

/* Assistant message */
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
}

/* Message text */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] td {
    font-family: 'Lora', Georgia, serif !important;
    color: #ddd5c0 !important;
    font-size: 0.95rem !important;
    line-height: 1.75 !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] textarea {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(180,140,60,0.3) !important;
    border-radius: 8px !important;
    color: #ddd5c0 !important;
    font-family: 'Lora', Georgia, serif !important;
    font-size: 0.92rem !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #c9a84c !important;
    box-shadow: 0 0 0 2px rgba(180,140,60,0.15) !important;
}

/* ── Page title / header ── */
.sage-header {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2rem;
    font-weight: 700;
    color: #c9a84c;
    letter-spacing: 0.03em;
    margin-bottom: 0;
}
.sage-subtitle {
    font-family: 'Lora', Georgia, serif;
    font-style: italic;
    color: #7a7060;
    font-size: 0.88rem;
    margin-top: 0.1rem;
    margin-bottom: 1.5rem;
    letter-spacing: 0.04em;
}
.sage-divider {
    border: none;
    border-top: 1px solid rgba(180,140,60,0.2);
    margin: 1rem 0 1.5rem 0;
}

/* ── Caption / footer ── */
[data-testid="stCaptionContainer"] {
    color: #5a5448 !important;
    font-style: italic;
    font-size: 0.75rem !important;
}

/* ── Status boxes (tool calls) ── */
[data-testid="stStatusWidget"] {
    background: rgba(180,140,60,0.05) !important;
    border: 1px solid rgba(180,140,60,0.2) !important;
    border-radius: 6px !important;
    font-family: 'Lora', Georgia, serif !important;
    color: #c9a84c !important;
    font-size: 0.82rem !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: rgba(180,140,60,0.25);
    border-radius: 10px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(180,140,60,0.5); }

/* ── Divider ── */
hr {
    border-color: rgba(180,140,60,0.15) !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 🛠 UTILITIES
# ============================================================

def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id: str):
    state = chatbot.get_state(
        config={"configurable": {"thread_id": thread_id}}
    )
    if not state:
        return [], None
    messages = state.values.get("messages", [])
    title = normalize_title(state.values.get("title"))
    return messages, title


def normalize_title(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="ignore").strip() or None
        except Exception:
            return None
    if isinstance(value, list):
        parts = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or item.get("title")
                if text is not None:
                    parts.append(str(text))
                    continue
            parts.append(str(item))
        return " ".join(p.strip() for p in parts if str(p).strip()) or None
    if isinstance(value, dict):
        text = value.get("text") or value.get("content") or value.get("title")
        if text is not None:
            return str(text).strip() or None
    return str(value).strip() or None


def render_message_content(content) -> str:
    """Flatten LLM content blocks (list or str) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or "")
        return "".join(parts)
    return str(content) if content is not None else ""


# ============================================================
# 💾 SESSION INIT
# ============================================================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}
    for _tid in st.session_state["chat_threads"]:
        _state = chatbot.get_state(config={"configurable": {"thread_id": _tid}})
        if _state:
            _title = normalize_title(_state.values.get("title"))
            if _title:
                st.session_state["thread_titles"][_tid] = _title

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})


# ============================================================
# 🗂 SIDEBAR
# ============================================================

with st.sidebar:
    # Portrait image — classical mosaic style consistent with Alexander project
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/8/84/"
        "Alexander_the_Great_mosaic_%28cropped%29.jpg",
        width=200,
    )

    st.markdown("# Sage")
    st.markdown(
        "<div style='font-family:Lora,serif;font-style:italic;"
        "color:#5a5448;font-size:0.78rem;margin-top:-0.5rem;"
        "margin-bottom:1rem;'>Your AI research companion</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div style='font-size:0.7rem;color:#5a5448;font-family:Lora,serif;"
        f"margin-bottom:0.75rem;'>Thread: <code>{thread_key[:8]}…</code></div>",
        unsafe_allow_html=True,
    )

    if st.button("＋  New Conversation", use_container_width=True):
        reset_chat()
        st.rerun()

    st.markdown("### Document")

    if thread_docs:
        latest_doc = list(thread_docs.values())[-1]
        st.success(
            f"📄 **{latest_doc.get('filename')}**  \n"
            f"{latest_doc.get('chunks')} chunks · {latest_doc.get('documents')} pages"
        )
    else:
        st.info("No document attached yet.")

    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
    if uploaded_pdf:
        if uploaded_pdf.name in thread_docs:
            st.info(f"`{uploaded_pdf.name}` already indexed.")
        else:
            with st.status("Indexing document…", expanded=True) as status_box:
                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_key,
                    filename=uploaded_pdf.name,
                )
                thread_docs[uploaded_pdf.name] = summary
                status_box.update(label="✅ Document ready", state="complete", expanded=False)

    st.markdown("### Conversations")

    if not st.session_state["chat_threads"]:
        st.markdown(
            "<div style='color:#3a3428;font-size:0.78rem;font-style:italic;"
            "padding:0.5rem 0;'>No conversations yet.</div>",
            unsafe_allow_html=True,
        )

    for tid in st.session_state["chat_threads"][::-1]:
        title = normalize_title(st.session_state["thread_titles"].get(tid))
        label = title if title else f"Chat {str(tid)[:6]}…"
        is_active = tid == thread_key
        btn_label = f"▸  {label}" if is_active else f"   {label}"
        if st.button(btn_label, key=f"thread-{tid}", use_container_width=True):
            st.session_state["thread_id"] = tid
            messages, saved_title = load_conversation(tid)
            if saved_title:
                st.session_state["thread_titles"][tid] = saved_title
            temp_messages = []
            for msg in messages:
                if isinstance(msg, HumanMessage):
                    role = "user"
                elif isinstance(msg, AIMessage):
                    role = "assistant"
                else:
                    continue
                temp_messages.append(
                    {"role": role, "content": render_message_content(msg.content)}
                )
            st.session_state["message_history"] = temp_messages
            st.session_state["ingested_docs"].setdefault(str(tid), {})
            st.rerun()


# ============================================================
# 💬 MAIN CHAT AREA
# ============================================================

st.markdown('<div class="sage-header">🏛️ Sage</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sage-subtitle">'
    'Ask anything — search the web, query your documents, look up stocks.'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown('<hr class="sage-divider">', unsafe_allow_html=True)

# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask Sage something…")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chatbot_run",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}
        collected_tokens = []

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
                stream_mode="messages",
            ):
                # Only stream tokens from chat_node — prevents generate_title
                # output from leaking into the chat UI.
                if metadata.get("langgraph_node") != "chat_node":
                    continue

                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                if isinstance(message_chunk, AIMessage):
                    text = render_message_content(message_chunk.content)
                    if text:
                        collected_tokens.append(text)
                        yield text

        st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(label="✅ Done", state="complete", expanded=False)

    ai_response = "".join(collected_tokens)

    st.session_state["message_history"].append({"role": "assistant", "content": ai_response})

    # Update title if just generated
    state = chatbot.get_state(config)
    title = normalize_title(state.values.get("title"))
    if title:
        st.session_state["thread_titles"][thread_key] = title

    # Document footer
    doc_meta = thread_document_metadata(thread_key)
    if doc_meta:
        st.caption(
            f"📄 {doc_meta.get('filename')}  ·  "
            f"{doc_meta.get('chunks')} chunks  ·  "
            f"{doc_meta.get('documents')} pages"
        )

    st.rerun()