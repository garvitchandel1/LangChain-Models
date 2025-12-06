import streamlit as st
import importlib
import traceback
import re
from urllib.parse import urlparse, parse_qs
from typing import List

st.set_page_config(page_title="YouTube Video Chat", layout="wide")
st.title("YouTube Video Chat")
st.write("Paste a YouTube link or ID, tweak ingestion settings in the sidebar, click Load & Build, then ask questions.")

# --- Sidebar: controls and tips
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/8/84/Alexander_the_Great_mosaic_%28cropped%29.jpg", width=200)
    st.caption("Alexander the Great")
    st.header("Ingestion parameters")
    chunk_size = st.slider("Chunk size", min_value=200, max_value=2000, value=500, step=50)
    chunk_overlap = st.slider("Chunk overlap", min_value=0, max_value=1000, value=200, step=25)
    embedding_model = st.selectbox("Embedding model", options=["sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"], index=0)
    top_k = st.slider("Top-k (retrieval)", min_value=1, max_value=50, value=8)
    show_context = st.checkbox("Show retrieved context and transcript", value=False)
    st.markdown("---")
    st.header("App Tips")
    
    st.markdown("""
    - Paste a full YouTube URL or the 11-char id.
    - Use the sliders above to change how text is chunked and how many chunks are retrieved.
    - If `ingest_video` in your module supports parameters, the UI will pass them; otherwise the UI uses its fallback ingestion.
    """)
    if st.button("Reload module"):
        st.session_state['_reload_module'] = True

# --- Helpers
YOUTUBE_ID_RE = re.compile(r'(?:v=|/embed/|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})')
def extract_id(text: str):
    if not text:
        return None
    t = text.strip()
    if re.fullmatch(r'[A-Za-z0-9_-]{11}', t):
        return t
    try:
        parsed = urlparse(t)
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            candidate = qs["v"][0]
            if re.fullmatch(r'[A-Za-z0-9_-]{11}', candidate):
                return candidate
    except Exception:
        pass
    m = YOUTUBE_ID_RE.search(t)
    return m.group(1) if m else None

# import youtube_chat module
try:
    import youtube_chat
    if st.session_state.get('_reload_module'):
        youtube_chat = importlib.reload(youtube_chat)
        st.session_state['_reload_module'] = False
except Exception:
    st.error("Unable to import youtube_chat.py — fix import first.")
    st.code(traceback.format_exc())
    st.stop()

# --- Fallback ingestion (uses sidebar params)
def fallback_ingest(video_id: str, chunk_size:int, chunk_overlap:int, embedding_model_name:str):
    try:
        from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from sentence_transformers import SentenceTransformer
        from langchain_community.vectorstores import FAISS
    except Exception as e:
        st.error("Fallback ingestion missing dependencies. Install youtube-transcript-api, sentence-transformers, langchain_text_splitters, langchain_community.")
        st.code(str(e))
        return None

    st.info("Fetching transcript...")
    try:
        transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
        transcript = " ".join(chunk.text for chunk in transcript_list)
    except TranscriptsDisabled:
        st.error("Transcripts disabled for this video.")
        return None
    except Exception as e:
        st.error(f"Error fetching transcript: {e}")
        return None

    st.info("Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.create_documents([transcript])

    st.info("Creating embeddings (this may take time)...")
    class SentenceTransformerWrapper:
        def __init__(self, model_name: str):
            self.model = SentenceTransformer(model_name)

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return [emb.tolist() for emb in embeddings]

        def embed_query(self, text: str) -> List[float]:
            emb = self.model.encode(text, convert_to_numpy=True)
            return emb.tolist()

        def __call__(self, text: str):
            return self.embed_query(text)

    emb_model = SentenceTransformerWrapper(embedding_model_name)
    vs = FAISS.from_documents(chunks, emb_model)

    st.success("Ingestion complete — vector store built.")
    st.session_state['vector_store'] = vs
    st.session_state['retriever'] = vs.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
    st.session_state['video_id'] = video_id
    st.session_state['last_transcript'] = transcript
    return True

# --- Main UI inputs
st.subheader("Load video")
col1, col2 = st.columns([4,1])
with col1:
    video_input = st.text_input("YouTube URL or ID (paste link or bare id)")
with col2:
    load_clicked = st.button("Load & Build")

current_vid = getattr(youtube_chat, 'video_id', None) or st.session_state.get('video_id')
if current_vid:
    st.caption(f"Current video: {current_vid}")

if load_clicked:
    raw = video_input or current_vid or ""
    vid = extract_id(raw)
    if not vid:
        st.warning("Couldn't extract a valid YouTube video id.")
    else:
        with st.spinner("Loading + building vector store..."):
            success = False
            # try calling module ingest with params (if it supports them)
            if hasattr(youtube_chat, 'ingest_video'):
                try:
                    try:
                        # attempt with params
                        res = youtube_chat.ingest_video(vid, chunk_size=chunk_size, chunk_overlap=chunk_overlap, embedding_model=embedding_model)
                    except TypeError:
                        # original function may accept only vid
                        res = youtube_chat.ingest_video(vid)
                    # if module sets retriever/vector_store, prefer those
                    if getattr(youtube_chat, 'retriever', None) is not None:
                        st.session_state['retriever'] = youtube_chat.retriever
                    elif getattr(youtube_chat, 'vector_store', None) is not None:
                        st.session_state['retriever'] = youtube_chat.vector_store.as_retriever(search_type="similarity", search_kwargs={"k": top_k})

                    # try to store transcript if module provides it
                    if getattr(youtube_chat, 'last_transcript', None):
                        st.session_state['last_transcript'] = youtube_chat.last_transcript

                    st.session_state['video_id'] = vid
                    st.success(f"Called ingest on module for {vid}.")
                    success = True
                except Exception as e:
                    st.warning("Module ingest failed or does not accept params; running fallback ingestion...")
            if not success:
                fallback_result = fallback_ingest(vid, chunk_size=chunk_size, chunk_overlap=chunk_overlap, embedding_model_name=embedding_model)
                if fallback_result:
                    st.session_state['video_id'] = vid
                    success = True
            if success:
                # show thumbnail
                st.image(f"https://img.youtube.com/vi/{vid}/hqdefault.jpg", width=360)
            else:
                st.error("Failed to build index for the provided video id.")

# --- Ask
st.subheader("Ask questions")
qcol, acol = st.columns([4,1])
with qcol:
    question = st.text_input("Your question", value="Summarize the video")
with acol:
    ask_clicked = st.button("Ask")

if ask_clicked:
    retriever = st.session_state.get('retriever') or getattr(youtube_chat, 'retriever', None)
    if retriever is None:
        st.error("No retriever available. Load & Build a video first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving and generating..."):
            try:
                docs = retriever.invoke(question)
                context_text = "".join(d.page_content for d in docs[:top_k])
                # prefer youtube_chat.ask if available and accepts top_k
                if hasattr(youtube_chat, 'ask'):
                    try:
                        answer = youtube_chat.ask(question, top_k=top_k)
                    except TypeError:
                        answer = youtube_chat.ask(question)
                    st.markdown("### Answer")
                    st.write(answer)
                else:
                    if hasattr(youtube_chat, 'prompt') and hasattr(youtube_chat, 'model'):
                        prompt = youtube_chat.prompt
                        model = youtube_chat.model
                        final_prompt = prompt.invoke({"context": context_text, "question": question})
                        result = model.invoke(final_prompt)
                        st.markdown("### Answer")
                        st.write(getattr(result, 'content', result))
                    else:
                        st.warning("No model found in youtube_chat. Showing retrieved context instead.")
                        for i, d in enumerate(docs[:top_k]):
                            st.markdown(f"**Doc {i+1}**")
                            st.code(d.page_content[:2000])
            except Exception:
                st.error("Error during retrieval/generation")
                st.code(traceback.format_exc())

# Optional: show transcript and download
if show_context:
    transcript = st.session_state.get('last_transcript') or getattr(youtube_chat, 'last_transcript', None)
    if transcript:
        st.markdown("### Transcript (full)")
        st.code(transcript[:200000])
        st.download_button("Download transcript", transcript, file_name=f"{st.session_state.get('video_id','video')}_transcript.txt")
    else:
        retriever = st.session_state.get('retriever') or getattr(youtube_chat, 'retriever', None)
        if retriever:
            docs = retriever.invoke("*")
            for i, d in enumerate(docs[:20]):
                st.markdown(f"**Chunk {i+1}**")
                st.code(d.page_content[:2000])

st.markdown("---")
st.caption("UI: paste link → adjust params in sidebar → Load & Build → Ask. Replace sidebar image with your logo if desired.")
