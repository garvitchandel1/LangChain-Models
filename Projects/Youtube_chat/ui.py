# ui.py (patched)
import streamlit as st
import importlib
import traceback
import re
from urllib.parse import urlparse, parse_qs
from typing import List, Tuple
import math
import os

st.set_page_config(page_title="YouTube Video Chat", layout="wide")
st.title("YouTube Video Chat")

with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/8/84/"
        "Alexander_the_Great_mosaic_%28cropped%29.jpg",
        width=200
    )
    st.header("Ingestion Settings")
    chunk_size = st.slider("Chunk size", 200, 2000, 500, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 1000, 200, 25)
    embedding_model = st.selectbox(
        "Embedding model",
        ["google/embeddinggemma-300m", "sentence-transformers/all-MiniLM-L6-v2"],
        index=0,
    )
    generation_model = st.text_input("Generation model (HF id)", "google/flan-t5-small")
    top_k = st.slider("Top-k for retrieval", 1, 50, 8)
    show_context = st.checkbox("Show retrieved context & transcript", False)

    st.markdown("---")
    if st.button("Reload module"):
        st.session_state["_reload_module"] = True

# Extract a YouTube video ID from a URL or bare ID
YOUTUBE_ID_RE = re.compile(r"(?:v=|/embed/|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})")

def extract_id(text: str):
    if not text:
        return None
    t = text.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", t):
        return t
    try:
        parsed = urlparse(t)
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            cid = qs["v"][0]
            if re.fullmatch(r"[A-Za-z0-9_-]{11}", cid):
                return cid
    except:
        pass
    m = YOUTUBE_ID_RE.search(t)
    return m.group(1) if m else None

# Try importing the main module
youtube_chat=None
try:
    import app as yc
    youtube_chat = yc
    if st.session_state.get("_reload_module"):
        youtube_chat = importlib.reload(yc)
        st.session_state["_reload_module"] = False
except:
    st.warning("Could not import youtube_chat.py. UI will fall back to its own ingestion.")
    st.code(traceback.format_exc())

# ------------------------------
# Fallback ingestion (no FAISS)
# ------------------------------
def fallback_ingest(vid, chunk_size, chunk_overlap, embed_model, gen_model):
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except Exception as e:
        st.error("Missing dependencies for fallback ingestion (youtube_transcript_api).")
        st.code(e)
        return False

    # Try to import the canonical LangChain splitter, fallback to shim name
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except Exception:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except Exception:
            RecursiveCharacterTextSplitter = None

    try:
        st.info("Fetching transcript...")
        transcript = None

        # 1) classmethod get_transcript
        try:
            if hasattr(YouTubeTranscriptApi, "get_transcript"):
                tl = YouTubeTranscriptApi.get_transcript(vid, languages=["en"])
                transcript = " ".join(item.get("text", "") for item in tl)
        except Exception:
            transcript = None

        # 2) instance get_transcript
        if transcript is None:
            try:
                inst = YouTubeTranscriptApi()
                if hasattr(inst, "get_transcript"):
                    tl = inst.get_transcript(vid, languages=["en"])
                    transcript = " ".join(item.get("text", "") for item in tl)
            except Exception:
                transcript = None

        # 3) instance.fetch (older)
        if transcript is None:
            try:
                inst = YouTubeTranscriptApi()
                if hasattr(inst, "fetch"):
                    tl = inst.fetch(vid, languages=["en"])
                    parts = []
                    for ch in tl:
                        if hasattr(ch, "text"):
                            parts.append(ch.text)
                        elif isinstance(ch, dict) and "text" in ch:
                            parts.append(ch["text"])
                        else:
                            parts.append(str(ch))
                    transcript = " ".join(parts)
            except Exception:
                transcript = None

        # 4) list_transcripts -> find_transcript -> fetch
        if transcript is None and hasattr(YouTubeTranscriptApi, "list_transcripts"):
            try:
                trans_list_obj = YouTubeTranscriptApi.list_transcripts(vid)
                try:
                    t = trans_list_obj.find_transcript(["en"])
                except Exception:
                    try:
                        t = next(iter(trans_list_obj), None)
                    except Exception:
                        t = None
                if t is not None:
                    fetched = t.fetch()
                    parts = []
                    for ch in fetched:
                        if hasattr(ch, "text"):
                            parts.append(ch.text)
                        elif isinstance(ch, dict) and "text" in ch:
                            parts.append(ch["text"])
                        else:
                            parts.append(str(ch))
                    transcript = " ".join(parts)
            except Exception:
                transcript = None

        if not transcript:
            st.error("Transcript fetch failed — unsupported youtube_transcript_api version or no transcript available.")
            return False

    except Exception as e:
        st.error(f"Transcript error: {e}")
        return False

    # prepare splitter / docs
    if RecursiveCharacterTextSplitter:
        try:
            splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            raw_docs = splitter.create_documents([transcript])
        except Exception:
            # fallback to naive splitting
            raw_docs = []
            step = max(1, chunk_size - chunk_overlap)
            i = 0
            while i < len(transcript):
                raw_docs.append(type("D", (), {"page_content": transcript[i:i+chunk_size]}))
                i += step
    else:
        # naive split
        raw_docs = []
        step = max(1, chunk_size - chunk_overlap)
        i = 0
        while i < len(transcript):
            raw_docs.append(type("D", (), {"page_content": transcript[i:i+chunk_size]}))
            i += step

    docs = []
    for d in raw_docs:
        if hasattr(d, "page_content"):
            docs.append(d)
        elif isinstance(d, dict) and "page_content" in d:
            docs.append(d)
        else:
            docs.append(type("D", (), {"page_content": str(d)}))

    st.session_state["vector_chunks"] = docs
    st.session_state["last_transcript"] = transcript
    st.session_state["video_id"] = vid
    return True

# -----------------------------------
# Simple cosine similarity + HF embeddings
# -----------------------------------
def cosine_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0

def hf_embed_texts(texts: List[str], model: str, token: str, batch=16):
    from huggingface_hub import InferenceClient
    client = InferenceClient(token=token)
    out = []
    for i in range(0, len(texts), batch):
        batch_txt = texts[i:i+batch]
        resp = client.embeddings(model=model, inputs=batch_txt)
        for r in resp:
            out.append(list(r))
    return out

def in_memory_retrieve(query, docs, top_k, embedding_model):
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        from dotenv import load_dotenv
        load_dotenv()
        token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not token:
        raise RuntimeError("HUGGINGFACEHUB_API_TOKEN is required for in-memory retrieval.")

    texts = [d.page_content for d in docs]
    cache_key = f"_emb_cache_{embedding_model}"

    if cache_key in st.session_state and len(st.session_state[cache_key]) == len(texts):
        text_embs = st.session_state[cache_key]
    else:
        with st.spinner("Computing embeddings..."):
            text_embs = hf_embed_texts(texts, embedding_model, token)
        st.session_state[cache_key] = text_embs

    q_emb = hf_embed_texts([query], embedding_model, token)[0]

    scored = [(d, cosine_sim(q_emb, emb)) for d, emb in zip(docs, text_embs)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# --------------------
# Load video section
# --------------------
st.subheader("Load Video")
c1, c2 = st.columns([4, 1])
with c1:
    video_input = st.text_input("YouTube URL or ID")
with c2:
    load_clicked = st.button("Load & Build")

current_vid = (
    getattr(youtube_chat, "video_id", None)
    if youtube_chat else None
) or st.session_state.get("video_id")

if current_vid:
    st.caption(f"Current video: {current_vid}")

if load_clicked:
    vid = extract_id(video_input or current_vid or "")
    if not vid:
        st.warning("Invalid YouTube link or ID.")
    else:
        with st.spinner("Ingesting..."):
            used_module = False

            if youtube_chat and hasattr(youtube_chat, "ingest_video"):
                try:
                    youtube_chat.ingest_video(
                        vid,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        embedding_model=embedding_model,
                        generation_model=generation_model,
                    )
                    if getattr(youtube_chat, "retriever", None) is not None:
                        st.session_state["retriever"] = youtube_chat.retriever
                    st.session_state["video_id"] = vid
                    # prefer ingest_video.last_transcript then vector_store.last_transcript
                    last_trans = getattr(youtube_chat, "last_transcript", None)
                    if not last_trans and hasattr(youtube_chat, "vector_store") and hasattr(youtube_chat.vector_store, "last_transcript"):
                        last_trans = getattr(youtube_chat.vector_store, "last_transcript", None)
                    st.session_state["last_transcript"] = last_trans
                    used_module = True
                except Exception as e:
                    st.info("Module ingest failed, using fallback.")
                    st.code(traceback.format_exc())

            if not used_module:
                if fallback_ingest(vid, chunk_size, chunk_overlap, embedding_model, generation_model):
                    used_module = True

            if used_module:
                st.image(f"https://img.youtube.com/vi/{vid}/hqdefault.jpg", width=360)
            else:
                st.error("Failed to ingest video.")

# --------------------
# Ask section
# --------------------
st.subheader("Ask a Question")
qcol, abtn = st.columns([4,1])
with qcol:
    question = st.text_input("Your question", "Summarize the video")
with abtn:
    ask_clicked = st.button("Ask")

if ask_clicked:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        retr = st.session_state.get("retriever")
        vector_chunks = st.session_state.get("vector_chunks")

        with st.spinner("Retrieving and generating..."):
            try:
                if youtube_chat and hasattr(youtube_chat, "ask"):
                    answer = youtube_chat.ask(question, top_k=top_k)
                    st.markdown("### Answer")
                    st.write(answer)
                    raise StopIteration
            except StopIteration:
                pass
            except:
                st.info("Module ask() failed — falling back.")
                st.code(traceback.format_exc())

            docs = None
            if retr:
                try:
                    if hasattr(retr, "get_relevant_documents"):
                        docs = retr.get_relevant_documents(question)
                    elif hasattr(retr, "invoke"):
                        docs = retr.invoke(question)
                except:
                    docs = None

            if not docs and vector_chunks:
                scored = in_memory_retrieve(question, vector_chunks, top_k, embedding_model)
                docs = [d for d, score in scored]

            if not docs:
                st.error("No retriever or chunks found. Load a video first.")
            else:
                try:
                    from huggingface_hub import InferenceClient
                    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
                    if not token:
                        from dotenv import load_dotenv
                        load_dotenv()
                        token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

                    client = InferenceClient(token=token)
                    context_text = "\n\n".join(d.page_content for d in docs[:top_k])
                    prompt = (
                        "You are a helpful assistant. Answer only from the context.\n\n"
                        f"{context_text}\n\nQuestion: {question}"
                    )
                    resp = client.text_generation(
                        model=generation_model,
                        inputs=prompt,
                        parameters={"max_new_tokens": 256},
                    )

                    if isinstance(resp, list) and resp and isinstance(resp[0], dict):
                        answer = resp[0].get("generated_text", str(resp[0]))
                    elif isinstance(resp, dict):
                        answer = resp.get("generated_text", str(resp))
                    else:
                        answer = str(resp)

                    st.markdown("### Answer")
                    st.write(answer)

                    if show_context:
                        st.markdown("### Retrieved Chunks")
                        for i, d in enumerate(docs[:top_k]):
                            st.markdown(f"**Chunk {i+1}**")
                            st.code(d.page_content[:2000])

                except Exception as e:
                    st.error("HF generation failed.")
                    st.code(traceback.format_exc())


# --------------------
# Show transcript
# --------------------
if show_context:
    transcript = st.session_state.get("last_transcript")
    if transcript:
        st.markdown("### Transcript (full)")
        st.code(transcript[:200000])
        st.download_button(
            "Download transcript",
            transcript,
            file_name=f"{st.session_state.get('video_id','video')}_transcript.txt"
        )

st.markdown("---")
st.caption("Paste link → Load & Build → Ask.")
